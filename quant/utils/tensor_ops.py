"""
=============================================================================
Tensor Operations — low-level utilities used across quantization methods
=============================================================================
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import Tuple, Optional
import math


# ---------------------------------------------------------------------------
# Core quantize / dequantize
# ---------------------------------------------------------------------------
def quantize_symmetric(
    w: torch.Tensor,
    bits: int,
    group_size: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Symmetric per-group (or per-channel) quantization: w → int.

    Returns
    -------
    q_int : torch.Tensor (int8 or int32)
        Quantized integer weights.
    scales : torch.Tensor (float)
        Scale factors. Shape depends on group_size:
          - group_size == -1:  (out_features, 1)
          - otherwise:          (out_features, in_features // group_size)
    """
    qmax = 2 ** (bits - 1) - 1
    shape = w.shape  # (out_features, in_features)
    out_f, in_f = shape

    if group_size <= 0:
        # Per-channel
        w_max = w.abs().max(dim=1, keepdim=True)[0].clamp(min=1e-8)
        scales = w_max / qmax
        q_int = torch.clamp(torch.round(w / scales), -qmax, qmax).to(torch.int8)
        return q_int, scales.squeeze(1)  # (out_features,)
    else:
        # Per-group
        num_groups = (in_f + group_size - 1) // group_size
        scales = torch.zeros(out_f, num_groups, device=w.device, dtype=torch.float32)
        q_int = torch.zeros(out_f, in_f, device=w.device, dtype=torch.int8)
        for g in range(num_groups):
            start = g * group_size
            end = min(start + group_size, in_f)
            w_group = w[:, start:end]
            w_max = w_group.abs().max(dim=1, keepdim=True)[0].clamp(min=1e-8)
            scales[:, g] = (w_max / qmax).squeeze(1)
            q_int[:, start:end] = torch.clamp(
                torch.round(w_group / scales[:, g:g + 1]), -qmax, qmax
            ).to(torch.int8)
        return q_int, scales


def dequantize_symmetric(
    q_int: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = -1,
) -> torch.Tensor:
    """Reverse of quantize_symmetric: int → float."""
    shape = q_int.shape
    out_f, in_f = shape

    if group_size <= 0:
        return q_int.float() * scales.unsqueeze(1)
    else:
        out = torch.zeros(out_f, in_f, device=q_int.device, dtype=torch.float32)
        num_groups = scales.shape[1]
        for g in range(num_groups):
            start = g * group_size
            end = min(start + group_size, in_f)
            out[:, start:end] = q_int[:, start:end].float() * scales[:, g:g + 1]
        return out


# ---------------------------------------------------------------------------
# Hessian utilities (GPTQ)
# ---------------------------------------------------------------------------
def accumulate_hessian(
    H: torch.Tensor,
    inp: torch.Tensor,
    nsamples: int,
) -> Tuple[torch.Tensor, int]:
    """
    Streaming Hessian accumulation.

    H = H + 2 * X^T X   (approximation; see GPTQ paper §3)
    where X ∈ R^{n × d_col} contains the input activations.

    The factor of 2 comes from the second-order Taylor expansion:
        ΔL ≈ 0.5 * δw^T * (2X^TX) * δw = δw^T * H * δw

    Streaming formula:
        H_new = (n/(n+m)) * H_old + (1/(n+m)) * 2 * X_new^T X_new
        n_new = n + m
    """
    if inp.dim() == 3:
        inp = inp.reshape((-1, inp.shape[-1]))

    m = inp.shape[0]
    inp = inp.float()
    H_new = inp.t() @ inp  # (d_col, d_col)

    if nsamples > 0:
        alpha = nsamples / (nsamples + m)
        beta = 1.0 / (nsamples + m)
        H = alpha * H + beta * 2.0 * H_new
    else:
        H = (2.0 / m) * H_new

    return H, nsamples + m


def cholesky_prepare(H: torch.Tensor, percdamp: float = 0.01) -> torch.Tensor:
    """
    Cholesky-based preparation of Hessian inverse for GPTQ.

    Returns the upper-triangular Cholesky factor of H⁻¹, which contains
    exactly the information needed for the sequential compensation updates.

    Steps:
        1. Add damping to diagonal
        2. Cholesky: H = L @ L^T
        3. Cholesky inverse: H⁻¹ = (L⁻¹)^T @ L⁻¹
        4. Cholesky of inverse (upper): H_inv = chol(H⁻¹, upper=True)
    """
    d_col = H.shape[0]
    damp = percdamp * torch.mean(torch.diag(H))
    diag_idx = torch.arange(d_col, device=H.device)
    H[diag_idx, diag_idx] += damp

    try:
        H = torch.linalg.cholesky(H)
    except RuntimeError:
        # Retry with 10× damping
        H[diag_idx, diag_idx] += damp * 9
        H = torch.linalg.cholesky(H)

    H = torch.cholesky_inverse(H)
    H = torch.linalg.cholesky(H, upper=True)
    return H


# ---------------------------------------------------------------------------
# AWQ utilities
# ---------------------------------------------------------------------------
def compute_activation_stats(
    inp: torch.Tensor,
    running_stats: Optional[torch.Tensor] = None,
    nsamples: int = 0,
) -> Tuple[torch.Tensor, int]:
    """
    Streaming per-channel activation magnitude.

    s_channel = running average of |x| along the feature dimension.
    """
    if inp.dim() == 3:
        inp = inp.reshape((-1, inp.shape[-1]))
    m = inp.shape[0]
    ch_mean = inp.float().abs().mean(dim=0)  # (d_col,)

    if running_stats is not None and nsamples > 0:
        alpha = nsamples / (nsamples + m)
        beta = 1.0 / (nsamples + m)
        running_stats = alpha * running_stats + beta * ch_mean * m
    else:
        running_stats = ch_mean

    return running_stats, nsamples + m


# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------
def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    """Flattened cosine similarity between two tensors."""
    return F.cosine_similarity(
        a.flatten().float(), b.flatten().float(), dim=0
    ).item()


# ---------------------------------------------------------------------------
# Memory estimation
# ---------------------------------------------------------------------------
def estimate_memory(
    out_features: int,
    in_features: int,
    bits: int,
    group_size: int,
    dtype_bytes: int = 2,  # FP16 scales
) -> dict:
    """Estimate memory for a quantized weight matrix."""
    weight_bytes = out_features * in_features * bits / 8
    groups = (in_features + group_size - 1) // group_size
    scale_bytes = out_features * groups * dtype_bytes
    total = weight_bytes + scale_bytes
    fp16_bytes = out_features * in_features * 2
    return {
        "fp16_mb": fp16_bytes / (1024 ** 2),
        "int_mb": total / (1024 ** 2),
        "compression_ratio": fp16_bytes / total,
        "scale_overhead_pct": 100 * scale_bytes / total,
    }
