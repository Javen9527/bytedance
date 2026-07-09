"""
=============================================================================
GPTQ Weight Packing — INT4 weight interleaving for GPU-accelerated inference
=============================================================================

Packing Format
--------------
GPTQ packs INT4 weights along the **in_features** dimension.

For a weight matrix W ∈ R^{out_features × in_features}, the packed
representation stores two 4-bit values per uint8 byte:

    packed[b] = (w[2b+1] << 4) | (w[2b] & 0x0F)

This is the format expected by:
    - GPTQ-for-LLaMA (original reference)
    - AutoGPTQ
    - ExLlama / ExLlamaV2
    - vLLM (gptq_marlin kernel)
    - TensorRT-LLM

Act-Order (desc_act)
--------------------
When act_order=True, columns are permuted before packing. The permutation
index `g_idx ∈ [0, groups)` maps each column to its quantization group.
During inference, weights are reordered back using the inverse permutation.

Group Quantization
------------------
For group_size=128, each group of 128 columns shares one FP16 scale (and
optionally one FP16 zero-point). Scales are stored as:
    scales ∈ R^{out_features × (in_features / group_size)}
"""

from __future__ import annotations

import torch
from typing import Optional
from dataclasses import dataclass

from ..config import QuantConfig
from ..quantizer import QuantizedWeight


# =========================================================================
# GPTQ Packed Weight
# =========================================================================
@dataclass
class GPTQPackedWeight:
    """GPTQ-format packed INT4 weights ready for GPU inference.

    Attributes
    ----------
    qweight : torch.Tensor (int32)
        Packed INT4 weights. Shape: (out_features, in_features // 32 * bits).
        Each int32 holds 8 INT4 values.
        Layout [0, 2, 4, 6, 1, 3, 5, 7] interleave per group of 8.
    scales : torch.Tensor (float16)
        Per-group scales.
        Shape: (out_features, in_features // group_size) if no act_order,
        else (groups, out_features).
    qzeros : torch.Tensor (int32)
        Packed zero-points, same layout as qweight.
    g_idx : torch.Tensor (int32) or None
        Group index for act-order. Shape: (in_features,).
    bits : int
        Quantization bit-width.
    group_size : int
        Number of columns per quantization group.
    """

    qweight: torch.Tensor
    scales: torch.Tensor
    qzeros: torch.Tensor
    g_idx: Optional[torch.Tensor]
    bits: int
    group_size: int

    def to_quantized_weight(self) -> QuantizedWeight:
        """Unpack into a generic QuantizedWeight for analysis."""
        # Unpack INT4 from int32
        q_int = _unpack_int32(self.qweight, self.bits)  # (out_f, in_f)
        zeros = _unpack_int32(self.qzeros, self.bits) if self.qzeros is not None else None
        scale_type = "group" if self.group_size > 0 else "channel"
        return QuantizedWeight(
            q_weight=q_int,
            scales=self.scales,
            zeros=zeros,
            g_idx=self.g_idx,
            scale_type=scale_type,
        )

    @property
    def memory_mb(self) -> float:
        """Estimate memory usage in MB."""
        total = 0
        for t in [self.qweight, self.scales, self.qzeros]:
            if t is not None:
                total += t.numel() * t.element_size()
        if self.g_idx is not None:
            total += self.g_idx.numel() * self.g_idx.element_size()
        return total / (1024 ** 2)


# =========================================================================
# Packing
# =========================================================================
def pack_gptq(
    q_int: torch.Tensor,
    scales: torch.Tensor,
    config: QuantConfig,
    zeros: Optional[torch.Tensor] = None,
    g_idx: Optional[torch.Tensor] = None,
) -> GPTQPackedWeight:
    """
    Pack INT4 weights into the GPTQ GPU format.

    Parameters
    ----------
    q_int : torch.Tensor (int8), shape (out_features, in_features)
        Quantized integer weights in [-7, 7].
    scales : torch.Tensor (float)
        Per-group FP16 scales.
    config : QuantConfig
    zeros : torch.Tensor or None
        Quantized zero-points (None for symmetric quantization).
    g_idx : torch.Tensor or None
        Act-order group indices.

    Returns
    -------
    GPTQPackedWeight
    """
    bits = config.bits
    out_f, in_f = q_int.shape

    # Convert to unsigned representation for packing
    # INT4 signed: [-8, 7] → unpacked uint4: [0, 15]
    # Bias: add 8 so [-8,7] maps to [0,15]
    if config.sym:
        q_uint = (q_int.to(torch.int32) + 8) & 0x0F  # Now in [0, 15]
    else:
        q_uint = q_int.to(torch.int32) & 0x0F

    # Pack 8 INT4 values into each int32
    # GPTQ interleave order within a group of 8:
    #   pos:  0  1  2  3  4  5  6  7
    #   bit:  0  8 16 24  4 12 20 28
    packed = _pack_int32_gptq(q_uint, bits)

    # Pack zeros similarly (zero-points stored in quantized domain)
    if zeros is not None:
        qzeros = (zeros.to(torch.int32) + 8) & 0x0F
        qzeros = _pack_int32_gptq(qzeros, bits)
    else:
        # Symmetric: zeros are all 8 (=0 in signed)
        # 0x88888888 as unsigned int32; as signed int32 = -2004318072
        qzeros = torch.full_like(packed, -2004318072)

    # Scale format: (out_features, num_groups)
    # For act_order: (num_groups, out_features) — transposed
    if g_idx is not None:
        scales = scales.T.contiguous()

    return GPTQPackedWeight(
        qweight=packed,
        scales=scales.to(torch.float16),
        qzeros=qzeros,
        g_idx=g_idx.to(torch.int32) if g_idx is not None else None,
        bits=bits,
        group_size=config.group_size,
    )


# =========================================================================
# INT4 packing / unpacking (GPTQ interleave format)
# =========================================================================

# GPTQ nibble order within a group of 8 columns:
#   0, 2, 4, 6, 1, 3, 5, 7
GPTQ_ORDER = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], dtype=torch.long)
GPTQ_REVERSE_ORDER = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], dtype=torch.long)


def _pack_int32_gptq(q_uint: torch.Tensor, bits: int) -> torch.Tensor:
    """
    Pack INT4 values into int32 using GPTQ interleave order.

    Each int32 holds 8 consecutive INT4 values (after applying interleave).
    For group_size=128, each group of 128 columns produces 16 int32 values
    per row.

    Parameters
    ----------
    q_uint : torch.Tensor (int32), shape (out_f, in_f)
        Unsigned INT4 values in [0, 15].
    bits : int

    Returns
    -------
    torch.Tensor (int32), shape (out_f, in_f * bits // 32)
    """
    out_f, in_f = q_uint.shape
    assert bits == 4, "Only 4-bit packing is supported"
    assert in_f % 32 == 0, f"in_features must be divisible by 32, got {in_f}"

    # Reshape to process groups of 8
    # (out_f, in_f) → (out_f, in_f//8, 8)
    q_reshaped = q_uint.reshape(out_f, -1, 8)

    # Apply GPTQ interleave: reorder within each group of 8
    device = q_uint.device
    order = GPTQ_ORDER.to(device)
    q_interleaved = q_reshaped[:, :, order]  # (out_f, in_f//8, 8)

    # Pack 8 × 4-bit → 32-bit
    shifts = torch.tensor([0, 4, 8, 12, 16, 20, 24, 28], dtype=torch.int64, device=device)
    packed = (q_interleaved.to(torch.int64) << shifts.unsqueeze(0).unsqueeze(0)).sum(dim=2).to(torch.int32)

    return packed  # (out_f, in_f // 8)


def _unpack_int32(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """
    Unpack int32 GPTQ-format weights back to INT4 per column.

    Parameters
    ----------
    packed : torch.Tensor (int32), shape (out_f, in_f // 8)
    bits : int

    Returns
    -------
    torch.Tensor (int32), shape (out_f, in_f)
        Unpacked INT4 values in [-8, 7].
    """
    assert bits == 4
    out_f, packed_len = packed.shape
    in_f = packed_len * 8

    device = packed.device
    shifts = torch.tensor([0, 4, 8, 12, 16, 20, 24, 28], dtype=torch.int32, device=device)

    # Unpack: extract each 4-bit nibble
    unpacked = torch.zeros(out_f, in_f, dtype=torch.int32, device=device)
    for k in range(8):
        nibble = (packed >> shifts[k]) & 0x0F
        pos = GPTQ_ORDER[k].item()
        unpacked[:, pos::8] = nibble

    # Convert back to signed: [0,15] → [-8,7]
    signed = unpacked - 8
    return signed.to(torch.int8)


# =========================================================================
# AWQ packing (for cross-reference)
# =========================================================================
def pack_awq(
    q_int: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor] = None,
) -> dict:
    """
    AWQ packs along out_features (columns in AWQ's convention).
    Unlike GPTQ, AWQ uses a different nibble interleave:
        AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]
    which happens to be the same as GPTQ but the packing axis differs.

    This is included for completeness; see awq/packing.py for the full
    AWQ-specific path.
    """
    out_f, in_f = q_int.shape
    assert in_f % 8 == 0, f"in_features must be divisible by 8, got {in_f}"

    q_uint = (q_int.to(torch.int32) + 8) & 0x0F
    q_reshaped = q_uint.reshape(-1, 8, out_f)
    order = GPTQ_ORDER  # AWQ uses same order
    device = q_int.device
    order = order.to(device)
    q_interleaved = q_reshaped[:, order.to(device), :]
    shifts = torch.tensor([0, 4, 8, 12, 16, 20, 24, 28], dtype=torch.int32, device=device)
    packed = (q_interleaved.to(torch.int32) << shifts.unsqueeze(0).unsqueeze(2)).sum(dim=1)

    return {
        "qweight": packed,
        "scales": scales,
        "qzeros": zeros,
    }
