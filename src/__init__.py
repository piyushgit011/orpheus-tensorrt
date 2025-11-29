# Orpheus TTS source package
# Optimized for RTX 4090 with FP8 TensorRT-LLM

from .llm_engine import (
    OrpheusLLMEngine,
    LLMProcessManager,
    GenerationConfig,
    VOICE_PROMPTS,
)

from .snac_decoder import (
    SNACDecoder,
    StreamingAudioDecoder,
    SNACDecoderProcess,
    SAMPLE_RATE,
    AUDIO_TOKEN_OFFSET,
    AUDIO_TOKENS_PER_FRAME,
)

__all__ = [
    # LLM Engine
    "OrpheusLLMEngine",
    "LLMProcessManager",
    "GenerationConfig",
    "VOICE_PROMPTS",
    
    # SNAC Decoder
    "SNACDecoder",
    "StreamingAudioDecoder",
    "SNACDecoderProcess",
    "SAMPLE_RATE",
    "AUDIO_TOKEN_OFFSET",
    "AUDIO_TOKENS_PER_FRAME",
]

__version__ = "2.0.0"
