"""
=============================================================================
Attention Optimization Module
=============================================================================

Provides FlashAttention integration, sparse attention patterns, and
attention profiling tools for efficient inference.

Key Components:
    flash_attention    — Unified backend-optimized attention (FlashAttn/SDPA/Naive)
    SparseAttentionMask — Token-level and block-level sparse masks
    SparseMaskConfig    — Configuration for sparse attention patterns
"""

from .flash import (
    flash_attention,
    detect_attention_backend,
    print_attention_backend_info,
    create_alibi_slopes,
    AttentionProfiler,
)
from .sparse import (
    SparseMaskConfig,
    SparseAttentionMask,
    make_sliding_window_mask,
    make_dilated_sliding_window_mask,
    make_global_local_mask,
    make_strided_sparse_mask,
    make_block_sparse_mask,
    compute_attention_entropy,
    select_dense_tokens,
)

__all__ = [
    # FlashAttention
    "flash_attention",
    "detect_attention_backend",
    "print_attention_backend_info",
    "create_alibi_slopes",
    "AttentionProfiler",
    # Sparse attention
    "SparseMaskConfig",
    "SparseAttentionMask",
    "make_sliding_window_mask",
    "make_dilated_sliding_window_mask",
    "make_global_local_mask",
    "make_strided_sparse_mask",
    "make_block_sparse_mask",
    "compute_attention_entropy",
    "select_dense_tokens",
]
