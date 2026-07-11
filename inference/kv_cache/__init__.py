"""
=============================================================================
KV Cache Optimization Module
=============================================================================

Provides PagedAttention-style virtual memory management, KV cache
quantization (KIVI), and eviction policies for memory-constrained
edge inference.

Key Components:
    PagedKVCache    — Block-level virtual memory for KV caches
    KVCacheManager  — High-level orchestrator with memory budgeting
    KV quantization — KIVI-style 2/4-bit asymmetric KV compression
    Eviction        — LRU, LFU, H2O, StreamingLLM policies
"""

from .paged import PagedKVCache, KVCacheBlock, BlockTable, broadcast_kv_for_gqa
from .manager import KVCacheManager, SequenceState
from .quant import (
    quantize_key_kivi,
    dequantize_key_kivi,
    quantize_value_kivi,
    dequantize_value_kivi,
    quantize_kv_cache,
    dequantize_kv_cache,
    compute_layer_sensitivity,
    find_kv_outlier_channels,
    kv_cache_compression_stats,
)
from .eviction import (
    BaseEvictionPolicy,
    LRUPolicy,
    LFUPolicy,
    H2OPolicy,
    StreamingLLMPolicy,
    create_eviction_policy,
    compute_h2o_scores,
    get_top_heavy_hitters,
)

__all__ = [
    # PagedAttention
    "PagedKVCache", "KVCacheBlock", "BlockTable", "broadcast_kv_for_gqa",
    # Manager
    "KVCacheManager", "SequenceState",
    # KV Quantization
    "quantize_key_kivi", "dequantize_key_kivi",
    "quantize_value_kivi", "dequantize_value_kivi",
    "quantize_kv_cache", "dequantize_kv_cache",
    "compute_layer_sensitivity", "find_kv_outlier_channels",
    "kv_cache_compression_stats",
    # Eviction
    "BaseEvictionPolicy", "LRUPolicy", "LFUPolicy",
    "H2OPolicy", "StreamingLLMPolicy",
    "create_eviction_policy", "compute_h2o_scores", "get_top_heavy_hitters",
]
