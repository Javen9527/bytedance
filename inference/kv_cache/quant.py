"""
=============================================================================
KV Cache Quantization — KIVI-Style 2/4-bit Compression
=============================================================================

Reference:
    Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache",
    ICML 2024.

    Hooper et al., "KVQuant: Towards 10 Million Context Length LLM Inference
    with KV Cache Quantization", MLSys 2024.

Core Idea
---------
KV cache memory grows as O(batch × seq_len × layers × heads × head_dim).
For long contexts (32K+), KV cache can dominate memory usage.

KIVI (Key-Value cache quantization with Intra-channel and inter-channel Variance
aware scheme) quantizes KV differently based on their statistical properties:

    Key tensors:   Use **per-channel** quantization (one scale per head_dim).
                   Keys exhibit high variance across channels (head dims) but
                   low variance across tokens — different channels have
                   very different magnitude ranges.

    Value tensors: Use **per-token** quantization (one scale per token position).
                   Values exhibit high variance across tokens but lower
                   variance across channels — each token position has a
                   characteristic overall activation magnitude.

This asymmetric K/V quantization scheme achieves 2-bit quality close to
FP16, enabling million-token context on a single GPU.

Additional Techniques (KVQuant)
-------------------------------
    - Dense-and-sparse: Keep a small fraction of outlier dimensions in FP16
    - Non-uniform quantization: Learned quantization grids (not implemented here)
    - Sensitivity-aware: More bits for sensitive layers (early + late)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import Tuple, Optional


# =============================================================================
# KIVI: Asymmetric K/V Quantization
# =============================================================================
def quantize_key_kivi(
    key: torch.Tensor,  # (seq_len, num_heads, head_dim)
    bits: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Per-channel quantization for Key tensors.

    Keys have high variance across channels (head_dim dimension) but
    relatively stable distribution across tokens. Per-channel quantization
    gives each channel its own scale.

    Parameters
    ----------
    key : (seq_len, num_heads, head_dim)
    bits : 2 or 4

    Returns
    -------
    q_key_int : torch.Tensor, int8 dtype, (seq_len, num_heads, head_dim)
    scales : torch.Tensor, (num_heads, head_dim)
        Per-channel FP16 scale factors.
    """
    if bits not in (2, 4):
        raise ValueError(f"KIVI supports 2 or 4 bits; got {bits}")

    seq_len, num_heads, head_dim = key.shape
    max_val = 2 ** bits - 1  # unsigned range

    # Per-channel range: max over sequence dimension
    # Shape: (num_heads, head_dim)
    # For each (head, channel), the scale is based on the max |value| across all tokens
    key_abs = key.abs().float()  # (seq_len, num_heads, head_dim)
    max_per_channel = key_abs.max(dim=0)[0].clamp(min=1e-8)  # (num_heads, head_dim)

    # Asymmetric quantization: shift to [0, max_val]
    # range = max - min, but for keys min ≈ -max so we use [-max, max] → [0, 2*max]
    scales = (2 * max_per_channel) / max_val  # (num_heads, head_dim)
    scales = scales.half()

    # Shift into positive range: key + max_per_channel → [0, 2*max]
    key_shifted = key.float() + max_per_channel.unsqueeze(0)  # (seq, heads, dim)
    q_int = torch.round(key_shifted / scales.unsqueeze(0)).clamp(0, max_val)
    q_int = q_int.to(torch.uint8)

    return q_int, scales


def dequantize_key_kivi(
    q_key_int: torch.Tensor,  # (seq_len, num_heads, head_dim), uint8
    scales: torch.Tensor,      # (num_heads, head_dim)
    bits: int = 4,
) -> torch.Tensor:
    """
    Dequantize Key tensor: key ≈ scale * (q_int - center).

    Returns key_fp of same shape and dtype as scales.

    Parameters
    ----------
    bits : int
        Bit width used for quantization (must match quantize_key_kivi's bits).
    """
    max_val = 2 ** bits - 1  # e.g., 15 for 4-bit, 3 for 2-bit
    center = max_val / 2.0
    key_fp = scales.unsqueeze(0).float() * (q_key_int.float() - center)
    return key_fp.to(scales.dtype)


def quantize_value_kivi(
    value: torch.Tensor,  # (seq_len, num_heads, head_dim)
    bits: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Per-token quantization for Value tensors.

    Values have high variance across tokens but relatively consistent
    distribution across channels. Per-token quantization gives each
    token position its own scale.

    Parameters
    ----------
    value : (seq_len, num_heads, head_dim)
    bits : 2 or 4

    Returns
    -------
    q_value_int : torch.Tensor, uint8, (seq_len, num_heads, head_dim)
    scales : torch.Tensor, (seq_len, 1, 1)
        Per-token FP16 scale factors.
    """
    if bits not in (2, 4):
        raise ValueError(f"KIVI supports 2 or 4 bits; got {bits}")

    seq_len = value.shape[0]
    max_val = 2 ** bits - 1

    # Per-token range: max over (head, channel) for each token
    value_abs = value.abs().float()
    max_per_token = value_abs.reshape(seq_len, -1).max(dim=1)[0].clamp(min=1e-8)
    max_per_token = max_per_token.unsqueeze(1).unsqueeze(1)  # (seq_len, 1, 1)

    scales = (2 * max_per_token) / max_val
    scales = scales.half()

    # Shift into positive range
    value_shifted = value.float() + max_per_token
    q_int = torch.round(value_shifted / scales).clamp(0, max_val)
    q_int = q_int.to(torch.uint8)

    return q_int, scales


def dequantize_value_kivi(
    q_value_int: torch.Tensor,  # (seq_len, num_heads, head_dim)
    scales: torch.Tensor,        # (seq_len, 1, 1)
    bits: int = 4,
) -> torch.Tensor:
    """Dequantize Value tensor.

    Parameters
    ----------
    bits : int
        Bit width used for quantization (must match quantize_value_kivi's bits).
    """
    max_val = 2 ** bits - 1
    center = max_val / 2.0
    value_fp = scales.float() * (q_value_int.float() - center)
    return value_fp.to(scales.dtype)


# =============================================================================
# Full KV Cache Quantize/Dequantize
# =============================================================================
def quantize_kv_cache(
    k_cache: torch.Tensor,  # (num_layers, seq_len, num_heads, head_dim)
    v_cache: torch.Tensor,  # (num_layers, seq_len, num_heads, head_dim)
    bits: int = 4,
) -> dict:
    """
    Quantize an entire KV cache using the KIVI scheme.

    Parameters
    ----------
    k_cache : (num_layers, seq_len, num_heads, head_dim)
    v_cache : (num_layers, seq_len, num_heads, head_dim)
    bits : 2 or 4

    Returns
    -------
    dict with:
        q_k: list of (seq_len, num_heads, head_dim) uint8 tensors  [per layer]
        q_v: list of (seq_len, num_heads, head_dim) uint8 tensors  [per layer]
        k_scales: list of (num_heads, head_dim) tensors             [per layer]
        v_scales: list of (seq_len, 1, 1) tensors                   [per layer]
        original_bytes, compressed_bytes, compression_ratio
    """
    num_layers = k_cache.shape[0]
    original_bytes = (
        k_cache.numel() * k_cache.element_size()
        + v_cache.numel() * v_cache.element_size()
    )

    q_k_list, k_scales_list = [], []
    q_v_list, v_scales_list = [], []

    for layer_idx in range(num_layers):
        qk, ksc = quantize_key_kivi(k_cache[layer_idx], bits)
        qv, vsc = quantize_value_kivi(v_cache[layer_idx], bits)
        q_k_list.append(qk)
        k_scales_list.append(ksc)
        q_v_list.append(qv)
        v_scales_list.append(vsc)

    # Calculate compressed size
    compressed_bytes = sum(
        qk.numel() * qk.element_size() + ksc.numel() * ksc.element_size()
        for qk, ksc in zip(q_k_list, k_scales_list)
    ) + sum(
        qv.numel() * qv.element_size() + vsc.numel() * vsc.element_size()
        for qv, vsc in zip(q_v_list, v_scales_list)
    )

    return {
        "q_k": q_k_list,
        "q_v": q_v_list,
        "k_scales": k_scales_list,
        "v_scales": v_scales_list,
        "original_bytes": original_bytes,
        "compressed_bytes": compressed_bytes,
        "compression_ratio": original_bytes / max(compressed_bytes, 1),
    }


def dequantize_kv_cache(quantized: dict) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dequantize a KIVI-compressed KV cache back to FP16."""
    q_k_list = quantized["q_k"]
    q_v_list = quantized["q_v"]
    k_scales = quantized["k_scales"]
    v_scales = quantized["v_scales"]

    k_fp_list, v_fp_list = [], []
    for qk, qv, ksc, vsc in zip(q_k_list, q_v_list, k_scales, v_scales):
        k_fp_list.append(dequantize_key_kivi(qk, ksc))
        v_fp_list.append(dequantize_value_kivi(qv, vsc))

    return torch.stack(k_fp_list), torch.stack(v_fp_list)


# =============================================================================
# Sensitivity-Aware KV Cache Quantization
# =============================================================================
def compute_layer_sensitivity(
    attention_scores: torch.Tensor,  # (num_layers, seq_len, num_heads, seq_len)
    threshold: float = 0.95,
) -> torch.Tensor:
    """Identify which layers are most sensitive to quantization.

    Layers whose attention is highly focused (low entropy = few tokens
    dominate) are more sensitive to KV quantization error. These layers
    should receive more bits.

    Returns a bit allocation: 4 for sensitive layers, 2 for others.
    """
    num_layers = attention_scores.shape[0]

    # Average attention entropy across heads and positions
    # Lower entropy = more focused attention = more sensitive
    avg_attn = attention_scores.mean(dim=2)  # (layers, seq, seq)
    entropy = -(avg_attn * (avg_attn + 1e-8).log()).sum(dim=-1).mean(dim=-1)

    # Normalize: higher entropy = less sensitive
    norm_entropy = (entropy - entropy.min()) / (entropy.max() - entropy.min() + 1e-8)

    # Sensitive layers (low entropy) get 4 bits, others get 2 bits
    bit_allocation = torch.where(norm_entropy < (1 - threshold), 4, 2)
    return bit_allocation.int()


# =============================================================================
# Dense-and-Sparse KV Cache
# =============================================================================
def find_kv_outlier_channels(
    k_cache: torch.Tensor,  # (layers, seq_len, heads, head_dim)
    v_cache: torch.Tensor,  # (layers, seq_len, heads, head_dim)
    outlier_fraction: float = 0.01,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Identify outlier channels that should be kept in FP16.

    Based on KVQuant's finding: a small fraction of dimensions account
    for a disproportionate amount of quantization error. Keeping these
    1% of channels in FP16 dramatically improves overall accuracy.

    Returns
    -------
    k_outlier_mask : (num_layers, num_heads, head_dim) bool
    v_outlier_mask : (num_layers, num_heads, head_dim) bool
    """
    # Pool over layers and sequence for per-channel variance
    k_variance = k_cache.float().var(dim=(0, 1))  # (num_heads, head_dim)
    v_variance = v_cache.float().var(dim=(0, 1))  # (num_heads, head_dim)

    num_channels = k_variance.numel()
    num_outliers = max(1, int(num_channels * outlier_fraction))

    # Top-K most variant channels
    k_flat = k_variance.flatten()
    v_flat = v_variance.flatten()

    _, k_topk_idx = torch.topk(k_flat, num_outliers)
    _, v_topk_idx = torch.topk(v_flat, num_outliers)

    k_mask = torch.zeros(num_channels, dtype=torch.bool, device=k_cache.device)
    v_mask = torch.zeros(num_channels, dtype=torch.bool, device=v_cache.device)
    k_mask[k_topk_idx] = True
    v_mask[v_topk_idx] = True

    return k_mask.reshape_as(k_variance), v_mask.reshape_as(v_variance)


# =============================================================================
# Statistics
# =============================================================================
def kv_cache_compression_stats(
    k_fp16: torch.Tensor,
    v_fp16: torch.Tensor,
    k_quant: torch.Tensor,
    v_quant: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    bits: int,
) -> dict:
    """Compute comprehensive compression & accuracy statistics.

    Returns dict with:
        - original_mb, compressed_mb, compression_ratio
        - k_mse, v_mse, k_cosine, v_cosine
        - effective_bits_per_value
    """
    orig_bytes = k_fp16.numel() * k_fp16.element_size() + v_fp16.numel() * v_fp16.element_size()
    comp_bytes = (
        k_quant.numel() * (bits / 8)
        + v_quant.numel() * (bits / 8)
        + k_scales.numel() * k_scales.element_size()
        + v_scales.numel() * v_scales.element_size()
    )

    k_fp32 = k_fp16.float()
    v_fp32 = v_fp16.float()
    k_q_fp32 = k_quant.float()
    v_q_fp32 = v_quant.float()

    k_mse = F.mse_loss(k_q_fp32, k_fp32).item()
    v_mse = F.mse_loss(v_q_fp32, v_fp32).item()

    k_cos = F.cosine_similarity(k_q_fp32.flatten(), k_fp32.flatten(), dim=0).item()
    v_cos = F.cosine_similarity(v_q_fp32.flatten(), v_fp32.flatten(), dim=0).item()

    return {
        "original_mb": orig_bytes / (1024 ** 2),
        "compressed_mb": comp_bytes / (1024 ** 2),
        "compression_ratio": orig_bytes / max(comp_bytes, 1),
        "k_mse": k_mse,
        "v_mse": v_mse,
        "k_cosine_sim": k_cos,
        "v_cosine_sim": v_cos,
        "bits": bits,
        "effective_bits_per_value": 8 * comp_bytes / max(k_fp16.numel() + v_fp16.numel(), 1),
    }
