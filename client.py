#!/usr/bin/env python3
"""
Orpheus TTS Client for Real-Time Speech Streaming

High-performance async client designed for minimal latency TTS.
Based on the Baseten client code pattern with optimizations.

Features:
- Session reuse for reduced connection overhead
- Streaming audio with chunked transfer
- WebSocket support for real-time applications
- Batch processing for non-real-time use cases

Usage:
    python client.py --text "Hello, world!" --voice tara --output speech.wav
"""

import os
import sys
import time
import uuid
import asyncio
import argparse
import logging
from pathlib import Path
from typing import Optional, List, Callable, AsyncGenerator
from dataclasses import dataclass

import aiohttp
import httpx

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class TTSConfig:
    """TTS request configuration."""
    max_tokens: int = 4096
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    stop_token_ids: List[int] = None
    
    def __post_init__(self):
        if self.stop_token_ids is None:
            self.stop_token_ids = [128258, 128009]
    
    def to_dict(self):
        return {
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repetition_penalty": self.repetition_penalty,
            "stop_token_ids": self.stop_token_ids,
        }


class OrpheusTTSClient:
    """
    Async client for Orpheus TTS server.
    
    Optimized for low-latency streaming with session reuse.
    """
    
    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        timeout: float = 60.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session: Optional[aiohttp.ClientSession] = None
        self._connector: Optional[aiohttp.TCPConnector] = None
        
    async def __aenter__(self):
        await self.connect()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
    
    async def connect(self):
        """Initialize connection with session reuse."""
        # Create connector with keep-alive for reduced latency
        self._connector = aiohttp.TCPConnector(
            limit=100,
            limit_per_host=20,
            keepalive_timeout=60,
            enable_cleanup_closed=True,
        )
        
        self._session = aiohttp.ClientSession(
            connector=self._connector,
            timeout=aiohttp.ClientTimeout(total=self.timeout),
        )
        
        # Warmup connection
        try:
            async with self._session.get(f"{self.base_url}/health") as resp:
                if resp.status == 200:
                    logger.info("Connected to Orpheus TTS server")
        except Exception as e:
            logger.warning(f"Warmup failed: {e}")
    
    async def close(self):
        """Close the session."""
        if self._session:
            await self._session.close()
        if self._connector:
            await self._connector.close()
    
    async def health_check(self) -> dict:
        """Check server health."""
        async with self._session.get(f"{self.base_url}/health") as resp:
            return await resp.json()
    
    async def list_voices(self) -> dict:
        """Get available voices."""
        async with self._session.get(f"{self.base_url}/v1/voices") as resp:
            return await resp.json()
    
    async def synthesize(
        self,
        text: str,
        voice: str = "tara",
        config: Optional[TTSConfig] = None,
        streaming: bool = True,
    ) -> bytes:
        """
        Synthesize speech from text.
        
        Args:
            text: Text to synthesize
            voice: Voice to use
            config: Generation configuration
            streaming: Enable streaming (faster TTFB)
            
        Returns:
            Audio bytes (WAV format)
        """
        config = config or TTSConfig()
        request_id = str(uuid.uuid4())
        
        payload = {
            "prompt": text,
            "voice": voice,
            "request_id": request_id,
            "streaming": streaming,
            **config.to_dict()
        }
        
        start_time = time.perf_counter()
        
        async with self._session.post(
            f"{self.base_url}/v1/audio/speech",
            json=payload,
        ) as resp:
            if resp.status != 200:
                error_text = await resp.text()
                raise Exception(f"Synthesis failed: {resp.status} - {error_text}")
            
            audio_buffer = bytearray()
            first_chunk = True
            chunk_count = 0
            
            async for chunk in resp.content.iter_chunked(4096):
                if first_chunk:
                    ttfb = (time.perf_counter() - start_time) * 1000
                    logger.info(f"[{request_id[:8]}] TTFB: {ttfb:.1f}ms")
                    first_chunk = False
                
                audio_buffer.extend(chunk)
                chunk_count += 1
            
            total_time = time.perf_counter() - start_time
            logger.info(
                f"[{request_id[:8]}] Complete: {len(audio_buffer)} bytes "
                f"in {total_time:.2f}s ({chunk_count} chunks)"
            )
            
            return bytes(audio_buffer)
    
    async def synthesize_stream(
        self,
        text: str,
        voice: str = "tara",
        config: Optional[TTSConfig] = None,
        on_chunk: Optional[Callable[[bytes], None]] = None,
    ) -> AsyncGenerator[bytes, None]:
        """
        Synthesize speech with streaming output.
        
        Args:
            text: Text to synthesize
            voice: Voice to use
            config: Generation configuration
            on_chunk: Optional callback for each chunk
            
        Yields:
            Audio chunks (WAV format)
        """
        config = config or TTSConfig()
        request_id = str(uuid.uuid4())
        
        payload = {
            "prompt": text,
            "voice": voice,
            "request_id": request_id,
            "streaming": True,
            **config.to_dict()
        }
        
        start_time = time.perf_counter()
        first_chunk = True
        
        async with self._session.post(
            f"{self.base_url}/v1/audio/speech",
            json=payload,
        ) as resp:
            if resp.status != 200:
                error_text = await resp.text()
                raise Exception(f"Synthesis failed: {resp.status} - {error_text}")
            
            async for chunk in resp.content.iter_chunked(4096):
                if first_chunk:
                    ttfb = (time.perf_counter() - start_time) * 1000
                    logger.info(f"[{request_id[:8]}] TTFB: {ttfb:.1f}ms")
                    first_chunk = False
                
                if on_chunk:
                    on_chunk(chunk)
                
                yield chunk
    
    async def synthesize_websocket(
        self,
        text: str,
        voice: str = "tara",
        config: Optional[TTSConfig] = None,
    ) -> bytes:
        """
        Synthesize using WebSocket for real-time streaming.
        
        Lower latency than HTTP for real-time applications.
        """
        config = config or TTSConfig()
        
        ws_url = self.base_url.replace("http", "ws") + "/v1/audio/stream"
        
        audio_buffer = bytearray()
        start_time = time.perf_counter()
        first_chunk = True
        
        async with self._session.ws_connect(ws_url) as ws:
            # Send request
            await ws.send_json({
                "text": text,
                "voice": voice,
                **config.to_dict()
            })
            
            # Receive audio chunks
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.BINARY:
                    if first_chunk:
                        ttfb = (time.perf_counter() - start_time) * 1000
                        logger.info(f"WebSocket TTFB: {ttfb:.1f}ms")
                        first_chunk = False
                    
                    audio_buffer.extend(msg.data)
                    
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    data = msg.json()
                    if data.get("status") == "done":
                        break
                    if "error" in data:
                        raise Exception(f"WebSocket error: {data['error']}")
                        
                elif msg.type in (aiohttp.WSMsgType.ERROR, aiohttp.WSMsgType.CLOSED):
                    break
        
        total_time = time.perf_counter() - start_time
        logger.info(f"WebSocket complete: {len(audio_buffer)} bytes in {total_time:.2f}s")
        
        return bytes(audio_buffer)


class BatchProcessor:
    """
    Batch processor for non-real-time TTS tasks.
    
    Optimized for throughput when latency is not critical.
    """
    
    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        max_concurrent: int = 8,
    ):
        self.base_url = base_url
        self.max_concurrent = max_concurrent
        self._client: Optional[OrpheusTTSClient] = None
        self._semaphore: Optional[asyncio.Semaphore] = None
    
    async def __aenter__(self):
        self._client = OrpheusTTSClient(self.base_url)
        await self._client.connect()
        self._semaphore = asyncio.Semaphore(self.max_concurrent)
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._client:
            await self._client.close()
    
    async def process_batch(
        self,
        texts: List[str],
        voice: str = "tara",
        output_dir: str = "./output",
        config: Optional[TTSConfig] = None,
    ) -> List[str]:
        """
        Process a batch of texts.
        
        Args:
            texts: List of texts to synthesize
            voice: Voice to use
            output_dir: Output directory for audio files
            config: Generation configuration
            
        Returns:
            List of output file paths
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        async def process_one(idx: int, text: str) -> str:
            async with self._semaphore:
                filename = f"speech_{idx:04d}.wav"
                filepath = output_path / filename
                
                try:
                    audio = await self._client.synthesize(
                        text, voice, config, streaming=True
                    )
                    
                    with open(filepath, 'wb') as f:
                        f.write(audio)
                    
                    logger.info(f"Saved: {filename}")
                    return str(filepath)
                    
                except Exception as e:
                    logger.error(f"Failed [{idx}]: {e}")
                    return None
        
        tasks = [process_one(i, text) for i, text in enumerate(texts)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        return [r for r in results if r and not isinstance(r, Exception)]


async def benchmark_ttfb(
    client: OrpheusTTSClient,
    num_requests: int = 10,
    voice: str = "tara",
):
    """Benchmark time-to-first-byte."""
    test_text = "Hello, this is a test of the text to speech system."
    
    ttfb_times = []
    total_times = []
    
    for i in range(num_requests):
        start = time.perf_counter()
        first_chunk_time = None
        
        async for chunk in client.synthesize_stream(test_text, voice):
            if first_chunk_time is None:
                first_chunk_time = time.perf_counter()
        
        end = time.perf_counter()
        
        ttfb = (first_chunk_time - start) * 1000
        total = (end - start) * 1000
        
        ttfb_times.append(ttfb)
        total_times.append(total)
        
        logger.info(f"Request {i+1}: TTFB={ttfb:.1f}ms, Total={total:.1f}ms")
    
    avg_ttfb = sum(ttfb_times) / len(ttfb_times)
    avg_total = sum(total_times) / len(total_times)
    min_ttfb = min(ttfb_times)
    max_ttfb = max(ttfb_times)
    
    print(f"\n=== TTFB Benchmark Results ===")
    print(f"Requests: {num_requests}")
    print(f"Avg TTFB: {avg_ttfb:.1f}ms")
    print(f"Min TTFB: {min_ttfb:.1f}ms")
    print(f"Max TTFB: {max_ttfb:.1f}ms")
    print(f"Avg Total: {avg_total:.1f}ms")


async def main():
    """Main client entry point."""
    parser = argparse.ArgumentParser(description="Orpheus TTS Client")
    parser.add_argument("--url", default="http://localhost:8000", help="Server URL")
    parser.add_argument("--text", help="Text to synthesize")
    parser.add_argument("--voice", default="tara", help="Voice to use")
    parser.add_argument("--output", default="output.wav", help="Output file")
    parser.add_argument("--websocket", action="store_true", help="Use WebSocket")
    parser.add_argument("--benchmark", action="store_true", help="Run TTFB benchmark")
    parser.add_argument("--benchmark-requests", type=int, default=10, help="Benchmark requests")
    
    args = parser.parse_args()
    
    async with OrpheusTTSClient(args.url) as client:
        # Health check
        health = await client.health_check()
        print(f"Server status: {health}")
        
        if args.benchmark:
            await benchmark_ttfb(client, args.benchmark_requests, args.voice)
            return
        
        if not args.text:
            # Interactive mode
            print("\nAvailable voices:", await client.list_voices())
            print("\nEnter text to synthesize (Ctrl+C to exit):")
            
            try:
                while True:
                    text = input("> ").strip()
                    if not text:
                        continue
                    
                    audio = await client.synthesize(text, args.voice)
                    
                    output_path = f"output_{int(time.time())}.wav"
                    with open(output_path, 'wb') as f:
                        f.write(audio)
                    print(f"Saved: {output_path}")
                    
            except KeyboardInterrupt:
                print("\nBye!")
        else:
            # Single synthesis
            if args.websocket:
                audio = await client.synthesize_websocket(args.text, args.voice)
            else:
                audio = await client.synthesize(args.text, args.voice)
            
            with open(args.output, 'wb') as f:
                f.write(audio)
            print(f"Saved: {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
