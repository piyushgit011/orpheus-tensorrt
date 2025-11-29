#!/usr/bin/env python3
"""
SNAC Audio Decoder for Orpheus TTS

This module handles the conversion of Orpheus audio tokens to waveform
using the SNAC (Scalable Neural Audio Codec) decoder.

The decoder runs as a separate process to:
1. Not block the LLM inference
2. Allow parallel audio decoding
3. Enable streaming audio output

SNAC decodes 7 tokens at a time to produce audio frames.
Keep decoder in FP16 to avoid audio artifacts.
"""

import os
import sys
import time
import asyncio
import logging
import numpy as np
from pathlib import Path
from typing import List, Optional, AsyncGenerator, Tuple
from dataclasses import dataclass
import queue
import threading

import torch
import torch.nn.functional as F

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Orpheus audio token configuration
# Based on Orpheus TTS token structure
AUDIO_TOKEN_OFFSET = 128266  # Start of audio tokens in vocabulary
AUDIO_TOKENS_PER_FRAME = 7   # SNAC uses 7 tokens per audio frame
SAMPLE_RATE = 24000          # 24kHz output


@dataclass
class AudioFrame:
    """A decoded audio frame."""
    samples: np.ndarray
    timestamp_ms: float
    frame_index: int


class SNACDecoder:
    """
    SNAC Audio Decoder for Orpheus TTS.
    
    Decodes audio tokens from Orpheus LLM to waveform.
    Keeps model in FP16 to preserve audio quality.
    """
    
    def __init__(
        self,
        model_path: str = "./models/snac_24khz",
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        self.model_path = Path(model_path)
        self.device = device
        self.dtype = dtype
        self.model = None
        self._loaded = False
        
    def load(self):
        """Load SNAC model."""
        if self._loaded:
            return
            
        logger.info(f"Loading SNAC decoder from {self.model_path}")
        
        try:
            # Try loading from snac package
            from snac import SNAC
            self.model = SNAC.from_pretrained(str(self.model_path))
            self.model = self.model.to(self.device).to(self.dtype)
            self.model.eval()
            logger.info("SNAC loaded from snac package")
            
        except ImportError:
            logger.warning("snac package not found, using manual loading")
            self._load_manual()
        
        self._loaded = True
        logger.info(f"SNAC decoder loaded (dtype={self.dtype}, device={self.device})")
    
    def _load_manual(self):
        """Manual SNAC loading without snac package."""
        # This is a fallback if the snac package isn't installed
        # The actual implementation would load the model weights directly
        logger.warning("Manual SNAC loading not implemented - install snac package")
        logger.warning("pip install snac")
        raise ImportError("Please install snac: pip install snac")
    
    def tokens_to_codes(self, tokens: List[int]) -> Tuple[List[int], List[int], List[int]]:
        """
        Convert Orpheus audio tokens to SNAC codes.
        
        Orpheus uses a specific token layout:
        - Tokens are offset by AUDIO_TOKEN_OFFSET
        - Every 7 tokens form one audio frame
        - The 7 tokens represent different codec layers
        
        Returns:
            Tuple of (codes_0, codes_1, codes_2) for SNAC's 3 codebooks
        """
        # Remove offset
        codes = [t - AUDIO_TOKEN_OFFSET for t in tokens if t >= AUDIO_TOKEN_OFFSET]
        
        if len(codes) < AUDIO_TOKENS_PER_FRAME:
            return [], [], []
        
        # Truncate to complete frames
        num_frames = len(codes) // AUDIO_TOKENS_PER_FRAME
        codes = codes[:num_frames * AUDIO_TOKENS_PER_FRAME]
        
        # Reshape to frames
        # SNAC has 3 codebooks with different rates
        # Layer 0: 1 code per frame
        # Layer 1: 2 codes per frame  
        # Layer 2: 4 codes per frame
        # Total: 7 codes per frame
        
        codes_0 = []
        codes_1 = []
        codes_2 = []
        
        for i in range(0, len(codes), AUDIO_TOKENS_PER_FRAME):
            frame = codes[i:i + AUDIO_TOKENS_PER_FRAME]
            if len(frame) == AUDIO_TOKENS_PER_FRAME:
                codes_0.append(frame[0])
                codes_1.extend(frame[1:3])
                codes_2.extend(frame[3:7])
        
        return codes_0, codes_1, codes_2
    
    @torch.no_grad()
    def decode(self, tokens: List[int]) -> np.ndarray:
        """
        Decode audio tokens to waveform.
        
        Args:
            tokens: List of Orpheus audio token IDs
            
        Returns:
            Audio waveform as numpy array (float32, range [-1, 1])
        """
        if not self._loaded:
            self.load()
        
        if len(tokens) < AUDIO_TOKENS_PER_FRAME:
            return np.array([], dtype=np.float32)
        
        # Convert tokens to SNAC codes
        codes_0, codes_1, codes_2 = self.tokens_to_codes(tokens)
        
        if not codes_0:
            return np.array([], dtype=np.float32)
        
        # Prepare tensors for SNAC
        codes = [
            torch.tensor(codes_0, dtype=torch.long, device=self.device).unsqueeze(0),
            torch.tensor(codes_1, dtype=torch.long, device=self.device).unsqueeze(0),
            torch.tensor(codes_2, dtype=torch.long, device=self.device).unsqueeze(0),
        ]
        
        # Decode with SNAC
        with torch.cuda.amp.autocast(dtype=self.dtype):
            audio = self.model.decode(codes)
        
        # Convert to numpy
        audio = audio.squeeze().cpu().numpy().astype(np.float32)
        
        return audio
    
    @torch.no_grad()
    def decode_streaming(
        self,
        tokens: List[int],
        min_frames: int = 1,
    ) -> Optional[np.ndarray]:
        """
        Decode tokens in streaming mode.
        
        Only decodes when we have enough complete frames.
        
        Args:
            tokens: Accumulated audio tokens
            min_frames: Minimum frames to decode at once
            
        Returns:
            Audio samples if enough tokens, None otherwise
        """
        num_complete_frames = len(tokens) // AUDIO_TOKENS_PER_FRAME
        
        if num_complete_frames < min_frames:
            return None
        
        # Decode complete frames only
        tokens_to_decode = tokens[:num_complete_frames * AUDIO_TOKENS_PER_FRAME]
        return self.decode(tokens_to_decode)
    
    def tokens_to_wav_bytes(self, tokens: List[int]) -> bytes:
        """Convert tokens to WAV file bytes."""
        import wave
        import io
        
        audio = self.decode(tokens)
        
        if len(audio) == 0:
            return b''
        
        # Normalize and convert to 16-bit
        audio = np.clip(audio, -1.0, 1.0)
        audio_int16 = (audio * 32767).astype(np.int16)
        
        # Create WAV in memory
        buffer = io.BytesIO()
        with wave.open(buffer, 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)  # 16-bit
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes(audio_int16.tobytes())
        
        buffer.seek(0)
        return buffer.read()


class StreamingAudioDecoder:
    """
    Streaming audio decoder that processes tokens as they arrive.
    
    Uses a separate thread for decoding to not block token generation.
    """
    
    def __init__(
        self,
        snac_path: str = "./models/snac_24khz",
        buffer_frames: int = 2,  # Decode every N frames
        device: str = "cuda",
    ):
        self.decoder = SNACDecoder(snac_path, device=device)
        self.buffer_frames = buffer_frames
        
        self._token_buffer: List[int] = []
        self._audio_queue: queue.Queue = queue.Queue()
        self._decode_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._tokens_processed = 0
        
    def start(self):
        """Start the decoder."""
        self.decoder.load()
        self._stop_event.clear()
        self._token_buffer = []
        self._tokens_processed = 0
        
    def stop(self):
        """Stop the decoder and flush remaining tokens."""
        self._stop_event.set()
        
        # Decode any remaining tokens
        if self._token_buffer:
            remaining = len(self._token_buffer)
            if remaining >= AUDIO_TOKENS_PER_FRAME:
                audio = self.decoder.decode(self._token_buffer)
                if len(audio) > 0:
                    self._audio_queue.put(audio)
        
        self._audio_queue.put(None)  # Signal end
        
    def add_tokens(self, tokens: List[int]) -> Optional[np.ndarray]:
        """
        Add tokens to buffer and decode if ready.
        
        Returns decoded audio if available.
        """
        # Filter to audio tokens only
        audio_tokens = [t for t in tokens if t >= AUDIO_TOKEN_OFFSET]
        self._token_buffer.extend(audio_tokens)
        
        # Check if we have enough for decoding
        num_frames = len(self._token_buffer) // AUDIO_TOKENS_PER_FRAME
        
        if num_frames >= self.buffer_frames:
            # Decode complete frames
            tokens_to_decode = num_frames * AUDIO_TOKENS_PER_FRAME
            decode_tokens = self._token_buffer[:tokens_to_decode]
            self._token_buffer = self._token_buffer[tokens_to_decode:]
            
            audio = self.decoder.decode(decode_tokens)
            self._tokens_processed += tokens_to_decode
            
            return audio if len(audio) > 0 else None
        
        return None
    
    async def decode_stream(
        self,
        token_generator: AsyncGenerator[List[int], None],
    ) -> AsyncGenerator[bytes, None]:
        """
        Decode a stream of tokens to audio bytes.
        
        Args:
            token_generator: Async generator yielding token chunks
            
        Yields:
            Audio WAV bytes
        """
        import io
        import wave
        
        self.start()
        
        try:
            async for token_chunk in token_generator:
                audio = self.add_tokens(token_chunk)
                
                if audio is not None and len(audio) > 0:
                    # Convert to WAV bytes
                    audio_int16 = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
                    
                    buffer = io.BytesIO()
                    with wave.open(buffer, 'wb') as wav:
                        wav.setnchannels(1)
                        wav.setsampwidth(2)
                        wav.setframerate(SAMPLE_RATE)
                        wav.writeframes(audio_int16.tobytes())
                    
                    buffer.seek(0)
                    yield buffer.read()
                    
        finally:
            # Flush remaining
            self.stop()
            
            # Get final audio if any
            try:
                final_audio = self._audio_queue.get_nowait()
                if final_audio is not None and len(final_audio) > 0:
                    audio_int16 = (np.clip(final_audio, -1, 1) * 32767).astype(np.int16)
                    
                    buffer = io.BytesIO()
                    with wave.open(buffer, 'wb') as wav:
                        wav.setnchannels(1)
                        wav.setsampwidth(2)
                        wav.setframerate(SAMPLE_RATE)
                        wav.writeframes(audio_int16.tobytes())
                    
                    buffer.seek(0)
                    yield buffer.read()
            except queue.Empty:
                pass


# Multiprocessing-based decoder for true parallel processing
class SNACDecoderProcess:
    """
    SNAC decoder running in a separate process.
    
    Communicates via queues for maximum parallelism with LLM.
    """
    
    def __init__(
        self,
        snac_path: str = "./models/snac_24khz",
        device: str = "cuda:0",
    ):
        import multiprocessing as mp
        
        self.snac_path = snac_path
        self.device = device
        
        self._input_queue = mp.Queue()
        self._output_queue = mp.Queue()
        self._process: Optional[mp.Process] = None
        
    def start(self):
        """Start decoder process."""
        import multiprocessing as mp
        
        self._process = mp.Process(
            target=self._decoder_worker,
            args=(self.snac_path, self.device, self._input_queue, self._output_queue),
            daemon=True,
        )
        self._process.start()
        logger.info(f"SNAC decoder process started (PID: {self._process.pid})")
        
    def stop(self):
        """Stop decoder process."""
        if self._process:
            self._input_queue.put(None)  # Poison pill
            self._process.join(timeout=5)
            if self._process.is_alive():
                self._process.terminate()
            logger.info("SNAC decoder process stopped")
    
    @staticmethod
    def _decoder_worker(
        snac_path: str,
        device: str,
        input_queue: 'mp.Queue',
        output_queue: 'mp.Queue',
    ):
        """Worker function running in separate process."""
        # Set CUDA device for this process
        import torch
        torch.cuda.set_device(device)
        
        decoder = SNACDecoder(snac_path, device=device)
        decoder.load()
        
        logger.info(f"SNAC decoder worker ready on {device}")
        
        while True:
            try:
                item = input_queue.get()
                
                if item is None:
                    break
                
                request_id, tokens = item
                
                try:
                    audio = decoder.decode(tokens)
                    output_queue.put((request_id, audio, None))
                except Exception as e:
                    output_queue.put((request_id, None, str(e)))
                    
            except Exception as e:
                logger.error(f"Decoder worker error: {e}")
                
        logger.info("SNAC decoder worker exiting")
    
    def decode_async(self, request_id: str, tokens: List[int]):
        """Submit tokens for async decoding."""
        self._input_queue.put((request_id, tokens))
    
    def get_result(self, timeout: float = None) -> Tuple[str, Optional[np.ndarray], Optional[str]]:
        """Get decoded result."""
        return self._output_queue.get(timeout=timeout)


if __name__ == "__main__":
    # Test the decoder
    import argparse
    
    parser = argparse.ArgumentParser(description="Test SNAC decoder")
    parser.add_argument("--model", default="./models/snac_24khz", help="SNAC model path")
    parser.add_argument("--test", action="store_true", help="Run test")
    
    args = parser.parse_args()
    
    if args.test:
        logger.info("Testing SNAC decoder...")
        
        decoder = SNACDecoder(args.model)
        decoder.load()
        
        # Generate some fake audio tokens for testing
        # In practice, these come from the Orpheus LLM
        fake_tokens = list(range(AUDIO_TOKEN_OFFSET, AUDIO_TOKEN_OFFSET + 70))
        
        logger.info(f"Decoding {len(fake_tokens)} tokens...")
        audio = decoder.decode(fake_tokens)
        
        logger.info(f"Decoded {len(audio)} samples ({len(audio)/SAMPLE_RATE:.2f}s)")
        
        # Save test output
        wav_bytes = decoder.tokens_to_wav_bytes(fake_tokens)
        with open("test_snac_output.wav", "wb") as f:
            f.write(wav_bytes)
        logger.info("Saved test output to test_snac_output.wav")
