"""
=============================================================================
ByteDance Inference — Industrial-Grade LLM Inference Acceleration Toolkit
=============================================================================

Target:    Accelerate LLM inference 2-8× via state-of-the-art techniques
Methods:   Speculative Decoding, PagedAttention, FlashAttention,
           Operator Fusion, Continuous Batching, KV Cache Quantization
Pipeline:  Load → Optimize → Warmup → Generate → Benchmark

Core Techniques:
    Speculative Decoding — Draft-then-verify pipeline (2-4× speedup)
    PagedAttention       — Virtual memory for KV cache (-55% memory)
    FlashAttention       — IO-aware exact attention (2-3× faster)
    Operator Fusion      — Fused LayerNorm+Linear, QKV merge
    KV Cache Quant       — KIVI 2/4-bit asymmetric KV compression
    Continuous Batching  — Dynamic request-level batching (vLLM-style)
    Attention Sparse     — Sliding window, global+local, strided
    Graph Optimization   — torch.fx pattern matching + constant folding

Quick Start:
    >>> from bytedance_inference import InferenceConfig, InferenceEngine
    >>> config = InferenceConfig.for_hardware("jetson_thor")
    >>> engine = InferenceEngine(config)
    >>> engine.load_model(my_model, tokenizer)
    >>> result = engine.generate("Hello, world!")
"""

from .config import (
    InferenceConfig,
    KVConfig,
    SpeculativeConfig,
    AttentionConfig,
    FusionConfig,
    BatchConfig,
    HARDWARE_INFERENCE_PROFILES,
)
from .engine import (
    InferenceEngine,
    ModelInfo,
    create_edge_engine,
)
from .generator import (
    AutoregressiveGenerator,
    StoppingCriteria,
    GenerationMetrics,
    RepetitionPenaltyProcessor,
    TemperatureProcessor,
    TopKProcessor,
    TopPProcessor,
)
from .kv_cache import (
    PagedKVCache,
    KVCacheManager,
    quantize_kv_cache,
    dequantize_kv_cache,
    create_eviction_policy,
)
from .attention import (
    flash_attention,
    detect_attention_backend,
    SparseAttentionMask,
    SparseMaskConfig,
)
from .speculative import (
    SpeculativeDecoder,
    DraftModelManager,
    AdaptiveSpeculator,
)
from .fusion import (
    GraphOptimizer,
    PatternMatcher,
)
from .batch import (
    ContinuousBatcher,
    InferenceScheduler,
)

__version__ = "1.0.0"
__all__ = [
    # Config
    "InferenceConfig", "KVConfig", "SpeculativeConfig",
    "AttentionConfig", "FusionConfig", "BatchConfig",
    "HARDWARE_INFERENCE_PROFILES",
    # Engine
    "InferenceEngine", "ModelInfo", "create_edge_engine",
    # Generator
    "AutoregressiveGenerator", "StoppingCriteria", "GenerationMetrics",
    "RepetitionPenaltyProcessor", "TemperatureProcessor",
    "TopKProcessor", "TopPProcessor",
    # KV Cache
    "PagedKVCache", "KVCacheManager",
    "quantize_kv_cache", "dequantize_kv_cache",
    "create_eviction_policy",
    # Attention
    "flash_attention", "detect_attention_backend",
    "SparseAttentionMask", "SparseMaskConfig",
    # Speculative
    "SpeculativeDecoder", "DraftModelManager", "AdaptiveSpeculator",
    # Fusion
    "GraphOptimizer", "PatternMatcher",
    # Batch
    "ContinuousBatcher", "InferenceScheduler",
]
