"""
=============================================================================
Sparse Attention Patterns — O(N log N) Attention
=============================================================================

Reference:
    Child et al., "Generating Long Sequences with Sparse Transformers", 2019.
    Beltagy et al., "Longformer: The Long-Document Transformer", 2020.
    Zaheer et al., "Big Bird: Transformers for Longer Sequences", NeurIPS 2020.
    Jiang et al., "Mistral 7B" (Sliding Window Attention), 2023.

Core Idea
---------
Full self-attention has O(N^2) complexity in sequence length. For edge
deployment with limited memory, sparse attention patterns can reduce this
to O(N * W) where W << N is the window size.

This module provides several sparse attention mask patterns that can be
applied before the attention computation:

    1. Sliding Window — each token attends to W tokens before it
    2. Dilated Sliding Window — sliding window with gaps (Longformer-style)
    3. Global + Local — a few global tokens attend everywhere, others use window
    4. Strided Sparse — sparse blocks with stride spacing

Using sparse masks with FlashAttention
--------------------------------------
FlashAttention-2 supports block-sparse attention masks where the mask
specifies which blocks (not individual tokens) are computed. This module
produces both token-level masks (for naive/SDPA backends) and block-level
masks (for FlashAttention-2 sparse mode).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import Optional, Tuple, List
from dataclasses import dataclass
import math


# =============================================================================
# Sparse Mask Config
# =============================================================================
@dataclass
class SparseMaskConfig:
    """Configuration for sparse attention patterns.

    Attributes
    ----------
    pattern : str
        "sliding_window", "dilated", "global_local", "strided", "block_sparse"
    window_size : int
        Size of the local attention window.
    dilation : int
        Dilation factor for dilated sliding window.
    num_global_tokens : int
        Number of global tokens (attends to all tokens).
    global_tokens_at : str
        "beginning" or "both_ends" — where to place global tokens.
    block_size : int
        Block size for block-sparse masking (typically 16, 32, 64, 128).
    stride : int
        Stride for strided sparse pattern.
    random_blocks : int
        Number of random blocks for BigBird-style random attention.
    """
    pattern: str = "sliding_window"
    window_size: int = 4096
    dilation: int = 1
    num_global_tokens: int = 4
    global_tokens_at: str = "beginning"
    block_size: int = 64
    stride: int = 128
    random_blocks: int = 0


# =============================================================================
# Token-Level Sparse Masks (for SDPA / Naive)
# =============================================================================
def make_sliding_window_mask(
    seq_len: int,
    window_size: int,
    is_causal: bool = True,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Create a sliding window attention mask.

    Each query position i attends to key positions [i - window_size + 1, i]
    (for causal) or [i - window_size//2, i + window_size//2] (for bidirectional).

    Returns bool tensor of shape (seq_len, seq_len), True = attend.
    """
    positions = torch.arange(seq_len, device=device)
    i_pos = positions.unsqueeze(1)  # (Q, 1)
    j_pos = positions.unsqueeze(0)  # (1, K)

    if is_causal:
        # Causal: attend to positions max(0, i-window_size+1) through i
        mask = (j_pos <= i_pos) & (j_pos >= i_pos - (window_size - 1))
    else:
        half = window_size // 2
        mask = (j_pos >= i_pos - half) & (j_pos <= i_pos + half)

    return mask


def make_dilated_sliding_window_mask(
    seq_len: int,
    window_size: int,
    dilation: int = 2,
    is_causal: bool = True,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Create a dilated sliding window mask.

    Similar to the standard sliding window, but gaps of `dilation` between
    attended positions. Each query attends to [i - d*w, i - d*(w-1), ..., i]
    where d is the dilation factor.

    This gives a wider receptive field for the same number of computations.
    """
    positions = torch.arange(seq_len, device=device)
    distance = positions.unsqueeze(1) - positions.unsqueeze(0)  # (Q, K)

    if is_causal:
        # Attend to self and positions at intervals of dilation back
        mask = torch.zeros(seq_len, seq_len, dtype=torch.bool, device=device)
        for i in range(seq_len):
            for w in range(window_size):
                k = i - w * dilation
                if k >= 0:
                    mask[i, k] = True
    else:
        mask = torch.zeros(seq_len, seq_len, dtype=torch.bool, device=device)
        half = window_size // 2
        for i in range(seq_len):
            for w in range(-half, half + 1):
                k = i + w * dilation
                if 0 <= k < seq_len:
                    mask[i, k] = True

    return mask


def make_global_local_mask(
    seq_len: int,
    window_size: int,
    num_global_tokens: int = 4,
    global_at: str = "beginning",
    is_causal: bool = True,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Create a global + local attention mask (BigBird/Longformer style).

    A small number of "global" tokens attend to (and are attended by) ALL
    tokens. These typically represent special tokens like [CLS] or system
    prompt tokens.

    All other tokens use a sliding window attention pattern.

    Parameters
    ----------
    seq_len : int
    window_size : int
        Local window size for non-global tokens.
    num_global_tokens : int
        Number of tokens designated as global.
    global_at : str
        "beginning" — first N tokens are global
        "both_ends" — first and last N/2 tokens are global

    Returns
    -------
    mask : (seq_len, seq_len) bool, True = attend
    """
    # Start with sliding window mask for all tokens
    mask = make_sliding_window_mask(seq_len, window_size, is_causal, device)

    # Make global tokens attend to all
    if global_at == "beginning":
        global_indices = list(range(min(num_global_tokens, seq_len)))
    elif global_at == "both_ends":
        half = num_global_tokens // 2
        global_indices = list(range(min(half, seq_len)))
        global_indices += list(range(max(0, seq_len - half), seq_len))
    else:
        global_indices = []

    for gi in global_indices:
        # Global token attends to all tokens
        mask[gi, :] = True
        # All tokens attend to global token
        mask[:, gi] = True

    # Enforce causality
    if is_causal:
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))
        mask = mask & causal_mask

    return mask


def make_strided_sparse_mask(
    seq_len: int,
    stride: int,
    local_window: int = 128,
    is_causal: bool = True,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Create a strided sparse attention mask.

    Attention is organized into blocks of size (local_window × local_window)
    with a strided pattern: query block i attends to key blocks
    [i, i-1, i-2, ...] up to `stride` blocks back, then sparse samples
    beyond that.

    This gives O(N * local_window * stride) complexity.
    """
    if is_causal:
        mask = torch.zeros(seq_len, seq_len, dtype=torch.bool, device=device)
        num_blocks = (seq_len + local_window - 1) // local_window

        for q_block in range(num_blocks):
            q_start = q_block * local_window
            q_end = min(q_start + local_window, seq_len)

            # Dense attention to recent blocks
            for k_block in range(max(0, q_block - stride + 1), q_block + 1):
                k_start = k_block * local_window
                k_end = min(k_start + local_window, seq_len)
                mask[q_start:q_end, k_start:k_end] = True

            # Sparse attention to older blocks (sample one per block)
            for k_block in range(0, max(0, q_block - stride + 1)):
                k_start = k_block * local_window
                k_end = min(k_start + local_window, seq_len)
                # Attend to the first token of each old block (representative)
                mask[q_start:q_end, k_start] = True

        return mask
    else:
        # Bidirectional strided: blocks attend to nearby blocks in both directions
        mask = torch.zeros(seq_len, seq_len, dtype=torch.bool, device=device)
        num_blocks = (seq_len + local_window - 1) // local_window

        for q_block in range(num_blocks):
            q_start = q_block * local_window
            q_end = min(q_start + local_window, seq_len)

            for k_block in range(max(0, q_block - stride // 2),
                                 min(num_blocks, q_block + stride // 2 + 1)):
                k_start = k_block * local_window
                k_end = min(k_start + local_window, seq_len)
                mask[q_start:q_end, k_start:k_end] = True

        return mask


# =============================================================================
# Block-Sparse Masks (for FlashAttention-2 Sparse Mode)
# =============================================================================
def make_block_sparse_mask(
    seq_len: int,
    block_size: int,
    sparsity: float = 0.5,
    is_causal: bool = True,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Create a block-sparse attention mask compatible with FlashAttention-2.

    Instead of per-token masks, this creates per-block masks where each
    block is of size `block_size × block_size`. FlashAttention-2 can
    efficiently skip entire blocks that are masked out.

    For causal attention, only the lower-triangular blocks are attended.

    Parameters
    ----------
    seq_len : int
    block_size : int
        Must divide seq_len evenly.
    sparsity : float
        Fraction of blocks to mask out (0.0 = dense, 1.0 = all masked).
        For causal, this applies to the lower-triangular blocks.
    is_causal : bool

    Returns
    -------
    block_mask : (num_blocks, num_blocks) bool
        True = compute this block, False = skip.
    """
    assert seq_len % block_size == 0, f"seq_len ({seq_len}) must be divisible by block_size ({block_size})"
    num_blocks = seq_len // block_size

    if is_causal:
        # All lower-triangular blocks are candidates
        mask = torch.tril(torch.ones(num_blocks, num_blocks, dtype=torch.bool, device=device))
    else:
        mask = torch.ones(num_blocks, num_blocks, dtype=torch.bool, device=device)

    # Apply sparsity: randomly mask out a fraction of non-zero blocks
    if sparsity > 0 and not is_causal:
        # For non-causal, randomly mask blocks
        rand = torch.rand(num_blocks, num_blocks, device=device)
        diagonal_mask = torch.eye(num_blocks, dtype=torch.bool, device=device)
        # Keep diagonal blocks (self-attention) + random fraction of others
        mask = (rand < (1 - sparsity)) | diagonal_mask

    elif sparsity > 0 and is_causal:
        # For causal, sparsity only applies to off-diagonal blocks
        rand = torch.rand(num_blocks, num_blocks, device=device)
        diagonal_mask = torch.eye(num_blocks, dtype=torch.bool, device=device)
        mask = mask & ((rand < (1 - sparsity)) | diagonal_mask)

    return mask


# =============================================================================
# Sparse Attention Application
# =============================================================================
class SparseAttentionMask:
    """
    Wraps a sparse attention mask and provides utilities for applying it
    during inference.

    Usage:
        >>> sparse_mask = SparseAttentionMask.from_config(seq_len=4096, config=...)
        >>> attention_weights = sparse_mask.apply(attention_weights)
    """

    def __init__(self, mask: torch.Tensor):
        """Initialize with a bool mask of shape (seq_len, seq_len)."""
        self.mask = mask  # (Q, K), True = attend

    @classmethod
    def from_config(
        cls,
        seq_len: int,
        config: SparseMaskConfig,
        device: torch.device = torch.device("cpu"),
    ) -> "SparseAttentionMask":
        """Create a sparse mask from a configuration."""
        if config.pattern == "sliding_window":
            mask = make_sliding_window_mask(
                seq_len, config.window_size, is_causal=True, device=device
            )
        elif config.pattern == "dilated":
            mask = make_dilated_sliding_window_mask(
                seq_len, config.window_size, config.dilation, is_causal=True, device=device
            )
        elif config.pattern == "global_local":
            mask = make_global_local_mask(
                seq_len, config.window_size, config.num_global_tokens,
                config.global_tokens_at, is_causal=True, device=device,
            )
        elif config.pattern == "strided":
            mask = make_strided_sparse_mask(
                seq_len, config.stride, is_causal=True, device=device,
            )
        else:
            raise ValueError(f"Unknown sparse pattern: {config.pattern}")

        return cls(mask)

    def apply(self, attention_weights: torch.Tensor) -> torch.Tensor:
        """Apply sparse mask to attention weights.

        Parameters
        ----------
        attention_weights : (... , Q, K)

        Returns
        -------
        masked_weights with -inf where mask is False
        """
        # Broadcast mask to match attention_weights dimensions
        mask = self.mask.to(attention_weights.device)
        while mask.dim() < attention_weights.dim():
            mask = mask.unsqueeze(0)

        return attention_weights.masked_fill(~mask, float("-inf"))

    def sparsity(self) -> float:
        """Return the fraction of masked-out entries."""
        return 1.0 - self.mask.float().mean().item()

    def compute_ops(self) -> int:
        """Estimate number of attention operations (QK dot products)."""
        return self.mask.sum().item()

    def __repr__(self) -> str:
        return (
            f"SparseAttentionMask(shape={list(self.mask.shape)}, "
            f"sparsity={self.sparsity():.1%}, ops={self.compute_ops()})"
        )


# =============================================================================
# Dense-and-Sparse Hybrid
# =============================================================================
@torch.no_grad()
def compute_attention_entropy(
    attention_weights: torch.Tensor,  # (..., Q, K)
) -> torch.Tensor:
    """Compute per-query entropy of attention distributions.

    High entropy = uniform attention (token is not very selective)
    Low entropy = focused attention (token attends to few keys)

    This can be used to dynamically decide which tokens need dense
    attention (high-entropy) vs can use sparse (low-entropy).
    """
    eps = 1e-8
    log_probs = (attention_weights + eps).log()
    entropy = -(attention_weights * log_probs).sum(dim=-1)
    return entropy


def select_dense_tokens(
    entropy: torch.Tensor,  # (seq_len,)
    threshold: float = 0.5,
) -> torch.Tensor:
    """Select tokens that should use dense attention based on entropy threshold.

    Returns bool tensor of shape (seq_len,), True = use dense attention.
    """
    normalized = (entropy - entropy.min()) / (entropy.max() - entropy.min() + 1e-8)
    return normalized > threshold
