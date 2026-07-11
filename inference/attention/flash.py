"""
=============================================================================
FlashAttention Integration — Optimized Exact Attention
=============================================================================

Reference:
    Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention
    with IO-Awareness", NeurIPS 2022.

    Dao, "FlashAttention-2: Faster Attention with Better Parallelism and
    Work Partitioning", 2023.

    Shah et al., "FlashAttention-3: Fast and Accurate Attention with
    Asynchrony and Low-Precision", 2024.

Core Idea
---------
Standard attention computes S = QK^T (O(N^2) memory), then P = softmax(S),
then O = PV. FlashAttention restructures this as a tiled algorithm that
keeps Q, K, V in slow HBM and computes attention in fast SRAM tiles,
avoiding materializing the N×N attention matrix.

This module provides a unified wrapper that auto-detects the best available
backend (FlashAttention-2/3 > PyTorch SDPA > naive implementation) and
provides a consistent API with GQA/MQA support.

Integration with inference pipeline
-----------------------------------
The flash_attention() function is called instead of manual attention
computation. It handles:
    - GQA/MQA key/value broadcasting
    - Causal masking
    - Custom softmax scaling
    - ALiBi position biases
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import importlib
import warnings


# =============================================================================
# Backend Detection
# =============================================================================
_FLASH_ATTN_AVAILABLE: Optional[bool] = None


def _check_flash_attn() -> bool:
    """Check if the flash_attn package is installed and functional."""
    global _FLASH_ATTN_AVAILABLE
    if _FLASH_ATTN_AVAILABLE is None:
        try:
            importlib.import_module("flash_attn")
            _FLASH_ATTN_AVAILABLE = True
        except ImportError:
            _FLASH_ATTN_AVAILABLE = False
    return _FLASH_ATTN_AVAILABLE


def _get_flash_attn_version() -> Optional[Tuple[int, int, int]]:
    """Get FlashAttention version as (major, minor, patch) or None."""
    if not _check_flash_attn():
        return None
    try:
        from flash_attn import __version__
        parts = __version__.split(".")
        return tuple(int(p) for p in parts[:3])
    except Exception:
        return None


def detect_attention_backend() -> str:
    """Detect the best available attention backend.

    Returns one of: "flash_attn_3", "flash_attn_2", "sdpa", "naive"
    """
    fa_version = _get_flash_attn_version()
    if fa_version is not None:
        if fa_version[0] >= 3:
            return "flash_attn_3"
        elif fa_version[0] >= 2:
            return "flash_attn_2"
        return "flash_attn_2"  # treat v1 as v2-capable

    # Check PyTorch SDPA availability
    if hasattr(F, "scaled_dot_product_attention"):
        return "sdpa"

    return "naive"


# =============================================================================
# Unified Attention API
# =============================================================================
@torch.no_grad()
def flash_attention(
    q: torch.Tensor,  # (batch, seq_len_q, num_q_heads, head_dim)
    k: torch.Tensor,  # (batch, seq_len_k, num_kv_heads, head_dim)
    v: torch.Tensor,  # (batch, seq_len_k, num_kv_heads, head_dim)
    is_causal: bool = True,
    softmax_scale: Optional[float] = None,
    dropout_p: float = 0.0,
    window_size: Optional[Tuple[int, int]] = None,
    alibi_slopes: Optional[torch.Tensor] = None,
    impl: str = "auto",
) -> torch.Tensor:
    """
    Unified, backend-optimized multi-head attention.

    Parameters
    ----------
    q : (B, Sq, Hq, D)
        Query tensor.
    k : (B, Sk, Hk, D)
        Key tensor. Hk may differ from Hq for GQA/MQA.
    v : (B, Sk, Hk, D)
        Value tensor.
    is_causal : bool
        Apply causal mask (Sq == Sk required).
    softmax_scale : float or None
        Default = 1/sqrt(D).
    dropout_p : float
        Dropout probability (0.0 for inference; only works with naive/SDPA).
    window_size : (left, right) or None
        Sliding window attention window size.
    alibi_slopes : (Hq,) tensor or None
        ALiBi position bias slopes.
    impl : str
        "auto" — detect best backend
        "flash_attn" — force FlashAttention (error if unavailable)
        "sdpa" — force PyTorch SDPA
        "naive" — manual implementation

    Returns
    -------
    output : (B, Sq, Hq, D)
    """
    if impl == "auto":
        impl = detect_attention_backend()
        if impl.startswith("flash_attn"):
            impl = "flash_attn"

    if softmax_scale is None:
        softmax_scale = 1.0 / (q.shape[-1] ** 0.5)

    # GQA/MQA: broadcast K/V to match Q heads
    if q.shape[2] != k.shape[2]:
        k, v = _broadcast_kv_for_gqa(q, k, v)

    # Dispatch to backend
    if impl in ("flash_attn", "flash_attn_2", "flash_attn_3"):
        return _flash_attn_forward(
            q, k, v, is_causal, softmax_scale, dropout_p, window_size, alibi_slopes
        )
    elif impl == "sdpa":
        return _sdpa_forward(
            q, k, v, is_causal, softmax_scale, dropout_p, alibi_slopes
        )
    else:
        return _naive_attention(
            q, k, v, is_causal, softmax_scale, dropout_p, alibi_slopes
        )


# =============================================================================
# Backend Implementations
# =============================================================================
def _broadcast_kv_for_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Broadcast KV heads to match Q heads for GQA/MQA."""
    num_q_heads = q.shape[2]
    num_kv_heads = k.shape[2]
    if num_q_heads == num_kv_heads:
        return k, v

    group_size = num_q_heads // num_kv_heads
    # (B, Sk, Hk, D) → (B, Sk, Hk, 1, D) → (B, Sk, Hq, D)
    k_bc = k.unsqueeze(3).expand(-1, -1, -1, group_size, -1).reshape(
        k.shape[0], k.shape[1], num_q_heads, k.shape[-1]
    )
    v_bc = v.unsqueeze(3).expand(-1, -1, -1, group_size, -1).reshape(
        v.shape[0], v.shape[1], num_q_heads, v.shape[-1]
    )
    return k_bc, v_bc


def _flash_attn_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool,
    softmax_scale: float,
    dropout_p: float,
    window_size: Optional[Tuple[int, int]],
    alibi_slopes: Optional[torch.Tensor],
) -> torch.Tensor:
    """Use flash_attn package for optimized attention."""
    if not _check_flash_attn():
        warnings.warn("flash_attn not available; falling back to SDPA.")
        return _sdpa_forward(q, k, v, is_causal, softmax_scale, dropout_p, alibi_slopes)

    try:
        from flash_attn import flash_attn_func
    except ImportError:
        from flash_attn.flash_attn_interface import flash_attn_func

    # flash_attn expects (batch, seqlen, nheads, headdim) — already in this format
    # q, k, v: (B, S, H, D)

    # Handle batch dimension
    batch = q.shape[0]
    if batch > 1:
        outputs = []
        for i in range(batch):
            out_i = flash_attn_func(
                q[i:i+1], k[i:i+1], v[i:i+1],
                causal=is_causal,
                softmax_scale=softmax_scale,
                dropout_p=dropout_p,
                window_size=window_size or (-1, -1),
                alibi_slopes=alibi_slopes,
            )
            outputs.append(out_i)
        return torch.cat(outputs, dim=0)

    return flash_attn_func(
        q, k, v,
        causal=is_causal,
        softmax_scale=softmax_scale,
        dropout_p=dropout_p,
        window_size=window_size or (-1, -1),
        alibi_slopes=alibi_slopes,
    )


def _sdpa_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool,
    softmax_scale: float,
    dropout_p: float,
    alibi_slopes: Optional[torch.Tensor],
) -> torch.Tensor:
    """Use PyTorch's F.scaled_dot_product_attention (auto-selects best CUDA kernel)."""
    # SDPA expects (B, H, S, D)
    q_sdpa = q.transpose(1, 2)  # (B, Hq, Sq, D)
    k_sdpa = k.transpose(1, 2)  # (B, Hk, Sk, D)
    v_sdpa = v.transpose(1, 2)  # (B, Hk, Sk, D)

    # ALiBi: create attention bias
    attn_bias = None
    if alibi_slopes is not None:
        attn_bias = _make_alibi_bias(
            q_sdpa.shape[2], k_sdpa.shape[2], alibi_slopes, q.device, q.dtype
        )

    out = F.scaled_dot_product_attention(
        q_sdpa, k_sdpa, v_sdpa,
        attn_mask=attn_bias,
        dropout_p=dropout_p if dropout_p > 0 else 0.0,
        is_causal=is_causal,
        scale=softmax_scale,
    )

    return out.transpose(1, 2)  # back to (B, S, H, D)


def _naive_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool,
    softmax_scale: float,
    dropout_p: float,
    alibi_slopes: Optional[torch.Tensor],
) -> torch.Tensor:
    """Manual attention implementation (CPU fallback, no FlashAttention dependency)."""
    # (B, S, H, D) → (B, H, S, D)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    # Attention scores
    attn_weights = torch.matmul(q, k.transpose(-2, -1)) * softmax_scale

    # ALiBi
    if alibi_slopes is not None:
        alibi_bias = _make_alibi_bias(
            attn_weights.shape[-2], attn_weights.shape[-1],
            alibi_slopes, attn_weights.device, attn_weights.dtype,
        )
        attn_weights = attn_weights + alibi_bias

    # Causal mask
    if is_causal:
        causal_mask = torch.triu(
            torch.ones(attn_weights.shape[-2], attn_weights.shape[-1],
                       dtype=torch.bool, device=attn_weights.device),
            diagonal=1,
        )
        attn_weights = attn_weights.masked_fill(causal_mask, float("-inf"))

    # Softmax
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)

    # Dropout
    if dropout_p > 0:
        attn_weights = F.dropout(attn_weights, p=dropout_p)

    # Output
    out = torch.matmul(attn_weights, v)
    return out.transpose(1, 2)  # back to (B, S, H, D)


# =============================================================================
# ALiBi Position Bias
# =============================================================================
def _make_alibi_bias(
    seq_len_q: int,
    seq_len_k: int,
    slopes: torch.Tensor,  # (num_heads,)
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create ALiBi attention bias matrix.

    ALiBi (Attention with Linear Biases) adds a non-learned position bias
    that penalizes attention to distant tokens linearly: bias = -m * distance.

    This helps with length extrapolation beyond training context.

    Returns bias of shape (1, num_heads, seq_len_q, seq_len_k).
    """
    # Distance matrix: position_k - position_q (negative for causal)
    pos_q = torch.arange(seq_len_q, device=device).unsqueeze(1)  # (Q, 1)
    pos_k = torch.arange(seq_len_k, device=device).unsqueeze(0)  # (1, K)
    distance = pos_k - pos_q  # (Q, K)

    distance = distance.unsqueeze(0)  # (1, Q, K)

    # Apply slopes: bias = -slope * |distance| for causal, penalty for looking back
    # Simplified: bias = -slope * abs(distance) for positive distance (looking back)
    # For causal: only penalize looking back (k <= q)
    slopes = slopes.to(device=device, dtype=torch.float32)
    slopes = slopes.unsqueeze(-1).unsqueeze(-1)  # (H, 1, 1)

    bias = -slopes * distance.abs().float()
    return bias.to(dtype)


def create_alibi_slopes(num_heads: int) -> torch.Tensor:
    """Create ALiBi slopes geometrically spaced.

    Standard slopes from the paper: 2^(-8/n * i) for i in [1, n].
    These are powers of 2 in the range [2^(-8), 2^(-8/n)].
    """
    ratio = 2 ** (-8 / num_heads)
    return torch.tensor([ratio ** (i + 1) for i in range(num_heads)])


# =============================================================================
# Attention Forward Hook for Profiling
# =============================================================================
class AttentionProfiler:
    """Lightweight profiler to measure attention computation time."""

    def __init__(self):
        self.total_time_ms: float = 0.0
        self.num_calls: int = 0
        self._start_event = None
        self._end_event = None

    def start(self):
        if torch.cuda.is_available():
            self._start_event = torch.cuda.Event(enable_timing=True)
            self._end_event = torch.cuda.Event(enable_timing=True)
            self._start_event.record()
        else:
            import time
            self._start_time = time.perf_counter()

    def stop(self):
        if torch.cuda.is_available() and self._start_event is not None:
            self._end_event.record()
            torch.cuda.synchronize()
            self.total_time_ms += self._start_event.elapsed_time(self._end_event)
        else:
            import time
            self.total_time_ms += (time.perf_counter() - self._start_time) * 1000
        self.num_calls += 1

    @property
    def avg_time_ms(self) -> float:
        return self.total_time_ms / max(self.num_calls, 1)

    def reset(self):
        self.total_time_ms = 0.0
        self.num_calls = 0


# =============================================================================
# Backend Summary
# =============================================================================
def print_attention_backend_info():
    """Print information about available attention backends."""
    print("=" * 50)
    print("Attention Backend Detection")
    print("=" * 50)

    fa_available = _check_flash_attn()
    print(f"  FlashAttention:   {'✅ available' if fa_available else '❌ not installed'}")
    if fa_available:
        ver = _get_flash_attn_version()
        print(f"  FlashAttn version: {'.'.join(map(str, ver)) if ver else 'unknown'}")

    sdpa_available = hasattr(F, "scaled_dot_product_attention")
    print(f"  PyTorch SDPA:      {'✅ available' if sdpa_available else '❌ not available'}")

    best = detect_attention_backend()
    print(f"\n  → Best backend: {best}")
    print("=" * 50)
