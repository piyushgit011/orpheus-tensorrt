#!/usr/bin/env python3
"""
Orpheus TTS Session Scheduler with Micro-Batching

This implements the high-concurrency, low-latency architecture:
- Token-level micro-batching across multiple sessions
- Pre-allocated KV cache for N concurrent sessions
- Streaming audio decode overlapped with LLM compute
- Fair scheduling with TTFB prioritization

Target: 16-32 concurrent sessions on RTX 4090 with <150ms TTFB
"""

import os
import sys
import time
import asyncio
import logging
import uuid
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
import threading
import queue
import heapq

import numpy as np
import torch

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SessionState(Enum):
    """Session lifecycle states."""
    PENDING = "pending"       # Waiting to start
    PREFILL = "prefill"       # Processing input prompt
    GENERATING = "generating" # Generating tokens
    FLUSHING = "flushing"     # Flushing remaining audio
    COMPLETED = "completed"   # Done
    ERROR = "error"           # Failed


@dataclass
class SessionConfig:
    """Configuration for a TTS session."""
    max_new_tokens: int = 4096
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 50
    
    # Audio flushing strategy
    flush_first_n_tokens: int = 7      # Flush after first N tokens (low TTFB)
    flush_every_n_tokens: int = 14     # Then flush every N tokens
    
    # Stop conditions
    stop_token_ids: List[int] = field(default_factory=lambda: [128258, 128009])


@dataclass 
class TTSSession:
    """
    A single TTS session with its state and buffers.
    
    Each session maintains:
    - Input/output token buffers
    - KV cache slot reference
    - Audio output queue for streaming
    - Timing metrics
    """
    session_id: str
    text: str
    voice: str
    config: SessionConfig
    
    # State
    state: SessionState = SessionState.PENDING
    priority: int = 0  # Lower = higher priority (for new sessions)
    
    # Tokens
    input_ids: Optional[torch.Tensor] = None
    generated_tokens: List[int] = field(default_factory=list)
    tokens_since_flush: int = 0
    total_tokens: int = 0
    
    # KV cache
    kv_cache_slot: int = -1  # Assigned slot in pre-allocated cache
    
    # Audio streaming
    audio_queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue())
    pending_audio_tokens: List[int] = field(default_factory=list)
    
    # Timing
    created_at: float = field(default_factory=time.perf_counter)
    first_token_at: Optional[float] = None
    first_audio_at: Optional[float] = None
    completed_at: Optional[float] = None
    
    # Client callback
    on_audio_chunk: Optional[Callable[[bytes], None]] = None
    
    def __post_init__(self):
        self.audio_queue = asyncio.Queue()
        
    def should_flush_audio(self) -> bool:
        """Check if we should decode and send audio now."""
        if self.first_audio_at is None:
            # First flush - prioritize low TTFB
            return self.tokens_since_flush >= self.config.flush_first_n_tokens
        else:
            # Subsequent flushes
            return self.tokens_since_flush >= self.config.flush_every_n_tokens
    
    def add_token(self, token: int):
        """Add a generated token."""
        if self.first_token_at is None:
            self.first_token_at = time.perf_counter()
            
        self.generated_tokens.append(token)
        self.pending_audio_tokens.append(token)
        self.tokens_since_flush += 1
        self.total_tokens += 1
        
        # Check stop condition
        if token in self.config.stop_token_ids:
            self.state = SessionState.FLUSHING
    
    def flush_tokens(self) -> List[int]:
        """Get tokens to decode and reset flush counter."""
        tokens = self.pending_audio_tokens.copy()
        self.pending_audio_tokens.clear()
        self.tokens_since_flush = 0
        return tokens
    
    def mark_audio_sent(self):
        """Mark that audio was sent to client."""
        if self.first_audio_at is None:
            self.first_audio_at = time.perf_counter()
    
    def get_ttfb_ms(self) -> float:
        """Get time to first byte in milliseconds."""
        if self.first_audio_at:
            return (self.first_audio_at - self.created_at) * 1000
        return -1
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get session metrics."""
        now = time.perf_counter()
        elapsed = (self.completed_at or now) - self.created_at
        
        return {
            "session_id": self.session_id,
            "state": self.state.value,
            "total_tokens": self.total_tokens,
            "ttfb_ms": self.get_ttfb_ms(),
            "elapsed_s": elapsed,
            "tokens_per_sec": self.total_tokens / elapsed if elapsed > 0 else 0,
        }


class SessionScheduler:
    """
    Fair scheduler for concurrent TTS sessions.
    
    Implements:
    - Priority queue with TTFB boost for new sessions
    - Round-robin within priority levels
    - Starvation prevention
    """
    
    def __init__(
        self,
        max_concurrent: int = 32,
        max_batch_size: int = 16,
        ttfb_priority_tokens: int = 20,  # Boost priority for first N tokens
    ):
        self.max_concurrent = max_concurrent
        self.max_batch_size = max_batch_size
        self.ttfb_priority_tokens = ttfb_priority_tokens
        
        # Session storage
        self._sessions: Dict[str, TTSSession] = {}
        self._pending_queue: deque = deque()  # New sessions waiting
        self._active_sessions: List[str] = []  # Currently generating
        
        # Scheduling state
        self._round_robin_index = 0
        self._lock = threading.Lock()
        
        # Stats
        self._total_sessions = 0
        self._completed_sessions = 0
        
    def add_session(self, session: TTSSession) -> bool:
        """Add a new session to the scheduler."""
        with self._lock:
            if len(self._sessions) >= self.max_concurrent:
                # Queue is full
                logger.warning(f"Max concurrent sessions reached ({self.max_concurrent})")
                return False
            
            self._sessions[session.session_id] = session
            self._pending_queue.append(session.session_id)
            self._total_sessions += 1
            
            logger.debug(f"Session {session.session_id[:8]} added to queue")
            return True
    
    def remove_session(self, session_id: str):
        """Remove a completed session."""
        with self._lock:
            if session_id in self._sessions:
                del self._sessions[session_id]
                if session_id in self._active_sessions:
                    self._active_sessions.remove(session_id)
                self._completed_sessions += 1
    
    def pick_sessions(self, max_count: int = None) -> List[TTSSession]:
        """
        Pick sessions for the next batch.
        
        Strategy:
        1. Prioritize new sessions (for TTFB)
        2. Then round-robin among active sessions
        3. Respect max_batch_size
        """
        max_count = max_count or self.max_batch_size
        selected: List[TTSSession] = []
        
        with self._lock:
            # First: activate pending sessions
            while self._pending_queue and len(selected) < max_count:
                session_id = self._pending_queue.popleft()
                session = self._sessions.get(session_id)
                
                if session and session.state == SessionState.PENDING:
                    session.state = SessionState.PREFILL
                    session.priority = 0  # High priority
                    self._active_sessions.append(session_id)
                    selected.append(session)
            
            # Second: pick from active sessions (round-robin with priority)
            if self._active_sessions:
                # Sort by priority and round-robin
                active_with_priority = []
                for sid in self._active_sessions:
                    sess = self._sessions.get(sid)
                    if sess and sess.state in (SessionState.PREFILL, SessionState.GENERATING):
                        # Boost priority for sessions needing TTFB
                        priority = sess.priority
                        if sess.first_audio_at is None and sess.total_tokens < self.ttfb_priority_tokens:
                            priority = -1  # Highest priority
                        active_with_priority.append((priority, sid, sess))
                
                # Sort by priority
                active_with_priority.sort(key=lambda x: x[0])
                
                for _, sid, sess in active_with_priority:
                    if len(selected) >= max_count:
                        break
                    if sess not in selected:
                        selected.append(sess)
        
        return selected
    
    def get_session(self, session_id: str) -> Optional[TTSSession]:
        """Get a session by ID."""
        return self._sessions.get(session_id)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get scheduler statistics."""
        with self._lock:
            active_count = len([s for s in self._sessions.values() 
                               if s.state in (SessionState.PREFILL, SessionState.GENERATING)])
            return {
                "total_sessions": self._total_sessions,
                "completed_sessions": self._completed_sessions,
                "current_sessions": len(self._sessions),
                "active_sessions": active_count,
                "pending_sessions": len(self._pending_queue),
                "max_concurrent": self.max_concurrent,
                "max_batch_size": self.max_batch_size,
            }


class KVCacheManager:
    """
    Pre-allocated KV cache manager for concurrent sessions.
    
    Pre-allocates KV cache slots to avoid allocation during inference.
    """
    
    def __init__(
        self,
        num_slots: int = 32,
        num_layers: int = 28,  # Llama 3.2 3B has 28 layers
        num_heads: int = 8,    # 8 KV heads
        head_dim: int = 128,
        max_seq_len: int = 4096,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
    ):
        self.num_slots = num_slots
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.dtype = dtype
        self.device = device
        
        # Track slot usage
        self._slot_usage: Dict[int, str] = {}  # slot -> session_id
        self._free_slots: List[int] = list(range(num_slots))
        self._lock = threading.Lock()
        
        # Pre-allocated cache (will be initialized on first use)
        self._k_cache: Optional[torch.Tensor] = None
        self._v_cache: Optional[torch.Tensor] = None
        self._seq_lens: Optional[torch.Tensor] = None
        self._initialized = False
        
    def initialize(self):
        """Pre-allocate the KV cache."""
        if self._initialized:
            return
            
        logger.info(f"Pre-allocating KV cache for {self.num_slots} slots...")
        
        # Shape: [num_slots, num_layers, num_heads, max_seq_len, head_dim]
        cache_shape = (
            self.num_slots,
            self.num_layers,
            self.num_heads,
            self.max_seq_len,
            self.head_dim,
        )
        
        # Calculate memory
        elem_size = 2 if self.dtype == torch.float16 else 4
        cache_size_gb = (np.prod(cache_shape) * elem_size * 2) / (1024**3)  # x2 for K and V
        logger.info(f"KV cache size: {cache_size_gb:.2f} GB")
        
        self._k_cache = torch.zeros(cache_shape, dtype=self.dtype, device=self.device)
        self._v_cache = torch.zeros(cache_shape, dtype=self.dtype, device=self.device)
        self._seq_lens = torch.zeros(self.num_slots, dtype=torch.int32, device=self.device)
        
        self._initialized = True
        logger.info("KV cache pre-allocated successfully")
    
    def allocate_slot(self, session_id: str) -> int:
        """Allocate a KV cache slot for a session."""
        with self._lock:
            if not self._free_slots:
                return -1
            
            slot = self._free_slots.pop(0)
            self._slot_usage[slot] = session_id
            
            # Reset this slot's sequence length
            if self._seq_lens is not None:
                self._seq_lens[slot] = 0
            
            return slot
    
    def release_slot(self, slot: int):
        """Release a KV cache slot."""
        with self._lock:
            if slot in self._slot_usage:
                del self._slot_usage[slot]
                self._free_slots.append(slot)
    
    def get_cache_for_slots(self, slots: List[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get KV cache tensors for specific slots."""
        if not self._initialized:
            self.initialize()
        
        return (
            self._k_cache[slots],
            self._v_cache[slots],
            self._seq_lens[slots],
        )
    
    def update_seq_len(self, slot: int, new_len: int):
        """Update sequence length for a slot."""
        if self._seq_lens is not None:
            self._seq_lens[slot] = new_len
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with self._lock:
            return {
                "total_slots": self.num_slots,
                "used_slots": len(self._slot_usage),
                "free_slots": len(self._free_slots),
                "initialized": self._initialized,
            }


@dataclass
class SchedulerConfig:
    """Configuration for the session scheduler and batching."""
    # Concurrency
    max_concurrent_sessions: int = 32    # Total concurrent sessions
    max_batch_size: int = 16             # Sessions per forward pass
    
    # TTFB optimization
    ttfb_priority_tokens: int = 20       # Prioritize until this many tokens
    flush_first_n_tokens: int = 7        # SNAC needs 7 tokens for first frame
    flush_every_n_tokens: int = 14       # Then every 14 tokens (~160ms audio)
    
    # Limits
    max_new_tokens_per_call: int = 4096  # Max tokens per request
    max_input_tokens: int = 2048         # Max prompt tokens
    
    # KV cache
    kv_cache_slots: int = 32
    max_context_len: int = 4096
    
    # Timeouts
    session_timeout_s: float = 60.0
    idle_timeout_s: float = 5.0


class BatchInferenceEngine:
    """
    Batched inference engine for concurrent TTS sessions.
    
    Combines:
    - Session scheduler
    - KV cache manager
    - Micro-batched LLM inference
    - Streaming audio decode
    """
    
    def __init__(
        self,
        llm_engine,  # OrpheusLLMEngine instance
        snac_decoder,  # SNACDecoder instance
        config: SchedulerConfig = None,
    ):
        self.llm = llm_engine
        self.snac = snac_decoder
        self.config = config or SchedulerConfig()
        
        # Initialize components
        self.scheduler = SessionScheduler(
            max_concurrent=self.config.max_concurrent_sessions,
            max_batch_size=self.config.max_batch_size,
            ttfb_priority_tokens=self.config.ttfb_priority_tokens,
        )
        
        self.kv_cache = KVCacheManager(
            num_slots=self.config.kv_cache_slots,
            max_seq_len=self.config.max_context_len,
        )
        
        # Engine state
        self._running = False
        self._main_loop_task: Optional[asyncio.Task] = None
        self._stats_lock = threading.Lock()
        
        # Metrics
        self._total_batches = 0
        self._total_tokens = 0
        self._total_audio_chunks = 0
        
    async def start(self):
        """Start the inference engine."""
        logger.info("Starting batch inference engine...")
        
        # Initialize components
        self.kv_cache.initialize()
        
        self._running = True
        self._main_loop_task = asyncio.create_task(self._main_loop())
        
        logger.info("Batch inference engine started")
    
    async def stop(self):
        """Stop the inference engine."""
        self._running = False
        if self._main_loop_task:
            self._main_loop_task.cancel()
            try:
                await self._main_loop_task
            except asyncio.CancelledError:
                pass
        logger.info("Batch inference engine stopped")
    
    async def submit_request(
        self,
        text: str,
        voice: str = "tara",
        config: SessionConfig = None,
    ) -> TTSSession:
        """
        Submit a new TTS request.
        
        Returns a session that can be used to stream audio.
        """
        config = config or SessionConfig(
            flush_first_n_tokens=self.config.flush_first_n_tokens,
            flush_every_n_tokens=self.config.flush_every_n_tokens,
            max_new_tokens=self.config.max_new_tokens_per_call,
        )
        
        session = TTSSession(
            session_id=str(uuid.uuid4()),
            text=text,
            voice=voice,
            config=config,
        )
        
        # Allocate KV cache slot
        slot = self.kv_cache.allocate_slot(session.session_id)
        if slot < 0:
            session.state = SessionState.ERROR
            raise RuntimeError("No available KV cache slots")
        session.kv_cache_slot = slot
        
        # Pre-tokenize input
        prompt = self.llm.format_prompt(text, voice)
        session.input_ids = self.llm.tokenizer.encode(prompt, return_tensors="pt").cuda()
        
        # Add to scheduler
        if not self.scheduler.add_session(session):
            self.kv_cache.release_slot(slot)
            session.state = SessionState.ERROR
            raise RuntimeError("Scheduler queue full")
        
        logger.info(f"Session {session.session_id[:8]} submitted ({len(text)} chars)")
        
        return session
    
    async def _main_loop(self):
        """
        Main inference loop with micro-batching.
        
        This is the core loop that:
        1. Picks sessions for batching
        2. Runs batched forward pass
        3. Decodes audio for sessions ready to flush
        4. Streams audio to clients
        """
        logger.info("Main inference loop started")
        
        while self._running:
            try:
                # Pick sessions for this batch
                sessions = self.scheduler.pick_sessions()
                
                if not sessions:
                    # No active sessions, sleep briefly
                    await asyncio.sleep(0.001)
                    continue
                
                # Build batch and run inference
                await self._process_batch(sessions)
                
                # Small yield to allow other tasks
                await asyncio.sleep(0)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Main loop error: {e}")
                import traceback
                traceback.print_exc()
                await asyncio.sleep(0.1)
        
        logger.info("Main inference loop stopped")
    
    async def _process_batch(self, sessions: List[TTSSession]):
        """Process a batch of sessions."""
        if not sessions:
            return
        
        batch_size = len(sessions)
        start_time = time.perf_counter()
        
        # TODO: Implement actual batched TensorRT-LLM inference
        # For now, process sessions sequentially with async
        # In production, this would be a single batched forward pass
        
        tasks = []
        for session in sessions:
            if session.state == SessionState.PREFILL:
                tasks.append(self._prefill_session(session))
            elif session.state == SessionState.GENERATING:
                tasks.append(self._generate_token(session))
            elif session.state == SessionState.FLUSHING:
                tasks.append(self._flush_session(session))
        
        if tasks:
            await asyncio.gather(*tasks)
        
        # Decode audio for sessions ready to flush
        audio_tasks = []
        for session in sessions:
            if session.should_flush_audio() or session.state == SessionState.FLUSHING:
                audio_tasks.append(self._decode_audio(session))
        
        if audio_tasks:
            await asyncio.gather(*audio_tasks)
        
        # Update metrics
        with self._stats_lock:
            self._total_batches += 1
        
        elapsed = time.perf_counter() - start_time
        if elapsed > 0.05:  # Log if batch took >50ms
            logger.debug(f"Batch of {batch_size} took {elapsed*1000:.1f}ms")
    
    async def _prefill_session(self, session: TTSSession):
        """Run prefill (process input prompt) for a session."""
        # In real implementation, this would:
        # 1. Run the prompt through TensorRT-LLM
        # 2. Populate the KV cache for this session's slot
        
        session.state = SessionState.GENERATING
        logger.debug(f"Session {session.session_id[:8]} prefill complete")
    
    async def _generate_token(self, session: TTSSession):
        """Generate next token for a session."""
        # In real implementation, this would be part of batched forward pass
        # For demo, we'll use the LLM engine directly
        
        try:
            # Generate one token (simplified - real impl uses batching)
            # This is placeholder logic
            if session.total_tokens >= session.config.max_new_tokens:
                session.state = SessionState.FLUSHING
                return
            
            # Simulate token generation
            # In real impl, tokens come from batched TensorRT-LLM output
            token = 128266 + (session.total_tokens % 100)  # Fake audio token
            session.add_token(token)
            
            with self._stats_lock:
                self._total_tokens += 1
                
        except Exception as e:
            logger.error(f"Token generation error: {e}")
            session.state = SessionState.ERROR
    
    async def _flush_session(self, session: TTSSession):
        """Flush remaining tokens and complete session."""
        # Decode any remaining audio
        if session.pending_audio_tokens:
            await self._decode_audio(session)
        
        session.state = SessionState.COMPLETED
        session.completed_at = time.perf_counter()
        
        # Release resources
        self.kv_cache.release_slot(session.kv_cache_slot)
        
        # Signal completion
        await session.audio_queue.put(None)
        
        metrics = session.get_metrics()
        logger.info(
            f"Session {session.session_id[:8]} complete: "
            f"{metrics['total_tokens']} tokens, "
            f"TTFB={metrics['ttfb_ms']:.0f}ms, "
            f"{metrics['tokens_per_sec']:.0f} tok/s"
        )
        
        # Remove from scheduler
        self.scheduler.remove_session(session.session_id)
    
    async def _decode_audio(self, session: TTSSession):
        """Decode audio tokens and stream to client."""
        tokens = session.flush_tokens()
        
        if not tokens:
            return
        
        try:
            # Decode with SNAC
            audio = self.snac.decode(tokens)
            
            if audio is not None and len(audio) > 0:
                # Convert to bytes
                audio_int16 = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
                audio_bytes = audio_int16.tobytes()
                
                # Send to client
                await session.audio_queue.put(audio_bytes)
                session.mark_audio_sent()
                
                if session.on_audio_chunk:
                    session.on_audio_chunk(audio_bytes)
                
                with self._stats_lock:
                    self._total_audio_chunks += 1
                    
        except Exception as e:
            logger.error(f"Audio decode error: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get engine statistics."""
        with self._stats_lock:
            return {
                "scheduler": self.scheduler.get_stats(),
                "kv_cache": self.kv_cache.get_stats(),
                "total_batches": self._total_batches,
                "total_tokens": self._total_tokens,
                "total_audio_chunks": self._total_audio_chunks,
            }


# Export main classes
__all__ = [
    "SessionState",
    "SessionConfig", 
    "TTSSession",
    "SessionScheduler",
    "KVCacheManager",
    "SchedulerConfig",
    "BatchInferenceEngine",
]
