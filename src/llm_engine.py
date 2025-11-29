#!/usr/bin/env python3
"""
Orpheus TTS LLM Process with TensorRT-LLM

This module handles the LLM inference for generating audio tokens.
Runs as a separate process from the SNAC decoder for maximum parallelism.

The LLM generates audio tokens which are streamed to the SNAC decoder.
Using TensorRT-LLM with FP8 quantization for optimal RTX 4090 performance.
"""

import os
import sys
import time
import asyncio
import logging
import queue
from pathlib import Path
from typing import List, Optional, AsyncGenerator, Dict, Any, Tuple
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import threading

import torch
from transformers import AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Orpheus special tokens
AUDIO_TOKEN_START = 128266  # First audio token
AUDIO_TOKEN_END = 128266 + 4096  # Approximate range
STOP_TOKEN_IDS = [128258, 128009]  # Orpheus stop tokens

# Voice prompts
VOICE_PROMPTS = {
    "tara": "<|audio|>tara<|/audio|>",
    "leah": "<|audio|>leah<|/audio|>",
    "jess": "<|audio|>jess<|/audio|>",
    "leo": "<|audio|>leo<|/audio|>",
    "dan": "<|audio|>dan<|/audio|>",
    "mia": "<|audio|>mia<|/audio|>",
    "zac": "<|audio|>zac<|/audio|>",
    "zoe": "<|audio|>zoe<|/audio|>",
}


@dataclass
class GenerationConfig:
    """Configuration for token generation."""
    max_tokens: int = 4096
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 50
    repetition_penalty: float = 1.1
    stop_token_ids: List[int] = None
    stream_chunk_size: int = 50  # Tokens per chunk
    
    def __post_init__(self):
        if self.stop_token_ids is None:
            self.stop_token_ids = STOP_TOKEN_IDS.copy()


class OrpheusLLMEngine:
    """
    TensorRT-LLM based LLM engine for Orpheus TTS.
    
    Generates audio tokens from text input using FP8 quantized model.
    """
    
    def __init__(
        self,
        engine_dir: str,
        tokenizer_path: str,
        max_batch_size: int = 16,
    ):
        self.engine_dir = Path(engine_dir)
        self.tokenizer_path = tokenizer_path
        self.max_batch_size = max_batch_size
        
        self.tokenizer = None
        self.runner = None
        self._executor = ThreadPoolExecutor(max_workers=4)
        self._lock = asyncio.Lock()
        
        # Statistics
        self._request_count = 0
        self._total_tokens = 0
        self._total_time = 0.0
        
    async def load(self):
        """Load the TensorRT-LLM engine and tokenizer."""
        logger.info(f"Loading Orpheus LLM engine from {self.engine_dir}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_path,
            trust_remote_code=True
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load TensorRT-LLM runner
        await self._load_runner()
        
        logger.info("LLM engine loaded successfully")
        
    async def _load_runner(self):
        """Load TensorRT-LLM model runner."""
        try:
            from tensorrt_llm.runtime import ModelRunner, ModelRunnerCpp
            
            # Try C++ runner first for better performance
            try:
                self.runner = ModelRunnerCpp.from_dir(
                    engine_dir=str(self.engine_dir),
                    rank=0,
                    max_batch_size=self.max_batch_size,
                )
                logger.info("Using ModelRunnerCpp (C++ runtime)")
            except Exception as e:
                logger.warning(f"C++ runner failed, using Python runner: {e}")
                self.runner = ModelRunner.from_dir(
                    engine_dir=str(self.engine_dir),
                    rank=0,
                )
                logger.info("Using ModelRunner (Python runtime)")
                
        except ImportError as e:
            logger.error(f"TensorRT-LLM not available: {e}")
            raise
    
    def format_prompt(self, text: str, voice: str = "tara") -> str:
        """Format text with voice prompt for Orpheus."""
        voice_prompt = VOICE_PROMPTS.get(voice.lower(), VOICE_PROMPTS["tara"])
        return f"{voice_prompt}{text}"
    
    async def generate_tokens(
        self,
        text: str,
        voice: str = "tara",
        config: Optional[GenerationConfig] = None,
    ) -> List[int]:
        """
        Generate all audio tokens at once (non-streaming).
        
        Args:
            text: Input text to synthesize
            voice: Voice to use
            config: Generation configuration
            
        Returns:
            List of generated token IDs
        """
        config = config or GenerationConfig()
        
        # Format prompt
        prompt = self.format_prompt(text, voice)
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").cuda()
        
        logger.debug(f"Input: {input_ids.shape[1]} tokens")
        
        start_time = time.perf_counter()
        
        async with self._lock:
            # Run generation
            loop = asyncio.get_event_loop()
            outputs = await loop.run_in_executor(
                self._executor,
                lambda: self._generate_sync(input_ids, config)
            )
        
        # Extract generated tokens (skip input)
        generated = outputs[0][input_ids.shape[1]:].tolist()
        
        # Filter to audio tokens and stop at stop token
        audio_tokens = []
        for token in generated:
            if token in config.stop_token_ids:
                break
            audio_tokens.append(token)
        
        elapsed = time.perf_counter() - start_time
        
        # Update stats
        self._request_count += 1
        self._total_tokens += len(audio_tokens)
        self._total_time += elapsed
        
        tokens_per_sec = len(audio_tokens) / elapsed if elapsed > 0 else 0
        logger.info(f"Generated {len(audio_tokens)} tokens in {elapsed:.2f}s ({tokens_per_sec:.0f} tok/s)")
        
        return audio_tokens
    
    def _generate_sync(
        self,
        input_ids: torch.Tensor,
        config: GenerationConfig,
    ) -> torch.Tensor:
        """Synchronous generation (runs in executor)."""
        with torch.no_grad():
            outputs = self.runner.generate(
                batch_input_ids=input_ids,
                max_new_tokens=config.max_tokens,
                end_id=self.tokenizer.eos_token_id,
                pad_id=self.tokenizer.pad_token_id,
                temperature=config.temperature,
                top_p=config.top_p,
                top_k=config.top_k,
                repetition_penalty=config.repetition_penalty,
            )
        return outputs[0]
    
    async def generate_tokens_stream(
        self,
        text: str,
        voice: str = "tara",
        config: Optional[GenerationConfig] = None,
    ) -> AsyncGenerator[List[int], None]:
        """
        Generate audio tokens in streaming mode.
        
        Yields chunks of tokens as they're generated for low-latency streaming.
        
        Args:
            text: Input text to synthesize
            voice: Voice to use
            config: Generation configuration
            
        Yields:
            Chunks of audio token IDs
        """
        config = config or GenerationConfig()
        
        # Format prompt
        prompt = self.format_prompt(text, voice)
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").cuda()
        
        logger.debug(f"Streaming generation: {input_ids.shape[1]} input tokens")
        
        start_time = time.perf_counter()
        first_token_time = None
        
        async with self._lock:
            try:
                # For streaming, we use a different approach
                # Generate in chunks and yield
                generated_tokens = []
                chunk_buffer = []
                
                # Run generation
                loop = asyncio.get_event_loop()
                outputs = await loop.run_in_executor(
                    self._executor,
                    lambda: self._generate_sync(input_ids, config)
                )
                
                # Process output tokens
                all_tokens = outputs[0][input_ids.shape[1]:].tolist()
                
                for i, token in enumerate(all_tokens):
                    if token in config.stop_token_ids:
                        break
                    
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                        ttfb = (first_token_time - start_time) * 1000
                        logger.info(f"TTFB: {ttfb:.1f}ms")
                    
                    chunk_buffer.append(token)
                    generated_tokens.append(token)
                    
                    # Yield chunk when buffer is full
                    if len(chunk_buffer) >= config.stream_chunk_size:
                        yield chunk_buffer
                        chunk_buffer = []
                        await asyncio.sleep(0)  # Allow other tasks
                
                # Yield remaining tokens
                if chunk_buffer:
                    yield chunk_buffer
                
                elapsed = time.perf_counter() - start_time
                tokens_per_sec = len(generated_tokens) / elapsed if elapsed > 0 else 0
                logger.info(f"Stream complete: {len(generated_tokens)} tokens in {elapsed:.2f}s ({tokens_per_sec:.0f} tok/s)")
                
                # Update stats
                self._request_count += 1
                self._total_tokens += len(generated_tokens)
                self._total_time += elapsed
                
            except Exception as e:
                logger.error(f"Generation error: {e}")
                raise
    
    def get_stats(self) -> Dict[str, Any]:
        """Get engine statistics."""
        avg_time = self._total_time / self._request_count if self._request_count > 0 else 0
        avg_tokens = self._total_tokens / self._request_count if self._request_count > 0 else 0
        
        return {
            "request_count": self._request_count,
            "total_tokens": self._total_tokens,
            "total_time_s": self._total_time,
            "avg_request_time_s": avg_time,
            "avg_tokens_per_request": avg_tokens,
            "avg_tokens_per_second": self._total_tokens / self._total_time if self._total_time > 0 else 0,
        }
    
    async def cleanup(self):
        """Clean up resources."""
        self._executor.shutdown(wait=False)
        if self.runner:
            del self.runner
        torch.cuda.empty_cache()


class LLMProcessManager:
    """
    Manages the LLM process for concurrent request handling.
    
    Provides request queuing and concurrent stream management.
    """
    
    def __init__(
        self,
        engine_dir: str,
        tokenizer_path: str,
        max_concurrent: int = 12,  # Target for 4090
    ):
        self.engine = OrpheusLLMEngine(engine_dir, tokenizer_path)
        self.max_concurrent = max_concurrent
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._active_requests = 0
        
    async def initialize(self):
        """Initialize the LLM engine."""
        await self.engine.load()
        logger.info(f"LLM process ready (max concurrent: {self.max_concurrent})")
        
    async def generate(
        self,
        text: str,
        voice: str = "tara",
        config: Optional[GenerationConfig] = None,
        streaming: bool = True,
    ) -> AsyncGenerator[List[int], None]:
        """
        Generate audio tokens with concurrency control.
        
        Args:
            text: Text to synthesize
            voice: Voice to use
            config: Generation config
            streaming: Enable streaming output
            
        Yields:
            Token chunks
        """
        async with self._semaphore:
            self._active_requests += 1
            try:
                if streaming:
                    async for chunk in self.engine.generate_tokens_stream(text, voice, config):
                        yield chunk
                else:
                    tokens = await self.engine.generate_tokens(text, voice, config)
                    yield tokens
            finally:
                self._active_requests -= 1
    
    @property
    def active_requests(self) -> int:
        return self._active_requests
    
    async def shutdown(self):
        """Shutdown the LLM process."""
        await self.engine.cleanup()


# Multiprocessing-based LLM for true isolation
class LLMProcess:
    """
    LLM running in a separate process.
    
    For production deployments where complete isolation is needed.
    """
    
    def __init__(
        self,
        engine_dir: str,
        tokenizer_path: str,
        device: str = "cuda:0",
    ):
        import multiprocessing as mp
        
        self.engine_dir = engine_dir
        self.tokenizer_path = tokenizer_path
        self.device = device
        
        self._request_queue = mp.Queue()
        self._response_queue = mp.Queue()
        self._process: Optional[mp.Process] = None
        
    def start(self):
        """Start LLM process."""
        import multiprocessing as mp
        
        self._process = mp.Process(
            target=self._llm_worker,
            args=(
                self.engine_dir,
                self.tokenizer_path,
                self.device,
                self._request_queue,
                self._response_queue,
            ),
            daemon=True,
        )
        self._process.start()
        
        # Wait for ready signal
        status = self._response_queue.get(timeout=120)
        if status != "ready":
            raise RuntimeError(f"LLM process failed to start: {status}")
        
        logger.info(f"LLM process started (PID: {self._process.pid})")
        
    def stop(self):
        """Stop LLM process."""
        if self._process:
            self._request_queue.put(None)
            self._process.join(timeout=10)
            if self._process.is_alive():
                self._process.terminate()
            logger.info("LLM process stopped")
    
    @staticmethod
    def _llm_worker(
        engine_dir: str,
        tokenizer_path: str,
        device: str,
        request_queue: 'mp.Queue',
        response_queue: 'mp.Queue',
    ):
        """Worker function in separate process."""
        import torch
        torch.cuda.set_device(device)
        
        try:
            # Initialize engine
            engine = OrpheusLLMEngine(engine_dir, tokenizer_path)
            asyncio.run(engine.load())
            
            response_queue.put("ready")
            logger.info(f"LLM worker ready on {device}")
            
            while True:
                request = request_queue.get()
                
                if request is None:
                    break
                
                request_id, text, voice, config_dict = request
                
                try:
                    config = GenerationConfig(**config_dict) if config_dict else GenerationConfig()
                    tokens = asyncio.run(engine.generate_tokens(text, voice, config))
                    response_queue.put((request_id, tokens, None))
                except Exception as e:
                    response_queue.put((request_id, None, str(e)))
                    
        except Exception as e:
            response_queue.put(f"error: {e}")
            
        logger.info("LLM worker exiting")
    
    def generate(
        self,
        request_id: str,
        text: str,
        voice: str = "tara",
        config: Optional[Dict] = None,
    ):
        """Submit generation request."""
        self._request_queue.put((request_id, text, voice, config))
    
    def get_result(self, timeout: float = None) -> Tuple[str, Optional[List[int]], Optional[str]]:
        """Get generation result."""
        return self._response_queue.get(timeout=timeout)


if __name__ == "__main__":
    # Test the LLM engine
    import argparse
    import yaml
    
    parser = argparse.ArgumentParser(description="Test Orpheus LLM")
    parser.add_argument("--config", default="config/model_config.yaml")
    parser.add_argument("--text", default="Hello, this is a test of the Orpheus TTS system.")
    parser.add_argument("--voice", default="tara")
    
    args = parser.parse_args()
    
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    async def test():
        engine = OrpheusLLMEngine(
            config['model']['trt_engine_path'],
            config['model']['hf_model_path'],
        )
        await engine.load()
        
        logger.info(f"Testing with: {args.text}")
        
        # Test streaming
        tokens = []
        async for chunk in engine.generate_tokens_stream(args.text, args.voice):
            tokens.extend(chunk)
            logger.info(f"Received chunk: {len(chunk)} tokens")
        
        logger.info(f"Total tokens: {len(tokens)}")
        logger.info(f"Stats: {engine.get_stats()}")
        
        await engine.cleanup()
    
    asyncio.run(test())
