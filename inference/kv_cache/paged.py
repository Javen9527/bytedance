"""
=============================================================================
PagedAttention — Virtual Memory for KV Cache
=============================================================================

Reference:
    Kwon et al., "Efficient Memory Management for Large Language Model
    Serving with PagedAttention", SOSP 2023 (vLLM).

Core Idea
---------
Instead of allocating contiguous KV cache per sequence (which leads to
fragmentation and over-provisioning), PagedAttention treats the KV cache
as a virtual memory system:

    - The KV cache is divided into fixed-size "blocks" (pages)
    - Each sequence maintains a "page table" mapping logical positions to
      physical blocks
    - Blocks are allocated on-demand and shared across sequences via
      copy-on-write (for prefix sharing in beam search / parallel decoding)
    - A global "block pool" manages free/allocated blocks

This eliminates fragmentation and reduces peak memory by ~55% compared
to vanilla contiguous allocation (vLLM paper, Figure 5).

Data Structures
---------------
    Physical Block: Contiguous GPU memory storing K/V for `page_size` tokens
                    Shape: (num_layers, 2, num_heads, page_size, head_dim)
                    The "2" accounts for K and V.

    Page Table:     Per-sequence mapping: logical_block_idx -> physical_block_id
                    Stored as a list of ints.

    Block Pool:     Global allocator managing `num_total_blocks` blocks.
                    Tracks free blocks, allocated blocks, and reference counts.

Copy-on-Write (CoW)
-------------------
When multiple sequences share a prefix (beam search, parallel decoding),
they share the same physical blocks. When a sequence writes to a shared
block, the block is copied before modification (CoW). Reference counting
tracks how many sequences reference each block.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from collections import defaultdict


# =============================================================================
# Data Structures
# =============================================================================
@dataclass
class KVCacheBlock:
    """A single physical block of KV cache memory.

    Attributes
    ----------
    block_id : int
        Unique identifier in the block pool.
    data : torch.Tensor or None
        The allocated memory, shape (num_layers, 2, num_kv_heads, page_size, head_dim).
        None until allocated.
    ref_count : int
        Number of sequences referencing this block.
    is_free : bool
        Whether this block is available for allocation.
    last_access_time : float
        Timestamp of last access (for LRU eviction).
    access_count : int
        Total number of accesses (for LFU eviction).
    """
    block_id: int
    data: Optional[torch.Tensor] = None
    ref_count: int = 0
    is_free: bool = True
    last_access_time: float = 0.0
    access_count: int = 0
    _content_hash: Optional[int] = None  # for dedup


@dataclass
class BlockTable:
    """Per-sequence page table: maps logical→physical blocks.

    Attributes
    ----------
    seq_id : int
        Unique sequence identifier.
    physical_blocks : List[int]
        Ordered list of physical block IDs for this sequence.
    num_tokens : int
        Total tokens in this sequence (sum of blocks * page_size, minus padding).
    num_prompt_tokens : int
        Number of prompt tokens (used to separate prefill cache from decode cache).
    """
    seq_id: int
    physical_blocks: List[int] = field(default_factory=list)
    num_tokens: int = 0
    num_prompt_tokens: int = 0

    @property
    def num_blocks(self) -> int:
        return len(self.physical_blocks)

    @property
    def num_decode_tokens(self) -> int:
        return max(0, self.num_tokens - self.num_prompt_tokens)

    def block_id_at(self, logical_idx: int) -> Optional[int]:
        """Get physical block ID for a logical position."""
        if 0 <= logical_idx < len(self.physical_blocks):
            return self.physical_blocks[logical_idx]
        return None


# =============================================================================
# Paged KVCache — Main Implementation
# =============================================================================
class PagedKVCache:
    """
    PagedAttention-style KV cache manager.

    Implements block-level virtual memory for KV caches with:
        - On-demand block allocation
        - Reference counting for prefix sharing
        - Copy-on-write for shared blocks
        - Memory budgeting and eviction

    Usage Example
    -------------
    >>> cache = PagedKVCache(
    ...     num_layers=32, num_kv_heads=8, head_dim=128,
    ...     page_size=16, num_blocks=1024, device="cuda"
    ... )
    >>> seq_id = cache.create_sequence()
    >>> # Allocate blocks for a prompt
    >>> cache.allocate_blocks(seq_id, num_new_tokens=512)
    >>> # Write KV tensors
    >>> cache.write_kv(seq_id, layer_idx, logical_pos, k_tensor, v_tensor)
    >>> # Read KV for attention
    >>> k, v = cache.read_kv(seq_id, layer_idx, range(0, seq_len))
    >>> # Free when done
    >>> cache.free_sequence(seq_id)
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int = 16,
        num_blocks: int = 1024,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
    ):
        """
        Parameters
        ----------
        num_layers : int
            Number of transformer layers.
        num_kv_heads : int
            Number of key/value attention heads (for GQA, this is kv_heads, not q_heads).
        head_dim : int
            Dimension per attention head.
        page_size : int
            Tokens per block. Powers of 2 work best for memory alignment.
        num_blocks : int
            Total physical blocks. Determines max total tokens = num_blocks * page_size.
        dtype : torch.dtype
            Storage dtype for KV cache tensors.
        device : str
            Device for memory allocation.
        """
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.num_blocks = num_blocks
        self.dtype = dtype
        self.device = device

        # Block pool
        self.blocks: List[KVCacheBlock] = [
            KVCacheBlock(block_id=i) for i in range(num_blocks)
        ]
        self.free_blocks: Set[int] = set(range(num_blocks))

        # Sequence tracking
        self.sequences: Dict[int, BlockTable] = {}
        self._next_seq_id: int = 0

        # Statistics
        self._total_allocations: int = 0
        self._total_frees: int = 0
        self._cow_copies: int = 0

        # Import time for LRU tracking
        import time as _time
        self._time = _time

    # ------------------------------------------------------------------
    # Block Management
    # ------------------------------------------------------------------
    def _allocate_block(self) -> Optional[int]:
        """Allocate one physical block. Returns block_id or None if OOM."""
        if not self.free_blocks:
            return None
        block_id = self.free_blocks.pop()
        block = self.blocks[block_id]

        # Allocate tensor if first use
        if block.data is None:
            block.data = torch.zeros(
                self.num_layers, 2, self.num_kv_heads, self.page_size, self.head_dim,
                dtype=self.dtype, device=self.device,
            )

        block.is_free = False
        block.ref_count = 1
        block.last_access_time = self._time.time()
        block.access_count = 1
        self._total_allocations += 1
        return block_id

    def _free_block(self, block_id: int):
        """Release a physical block back to the pool."""
        if block_id in self.free_blocks:
            return
        block = self.blocks[block_id]
        block.ref_count = max(0, block.ref_count - 1)
        if block.ref_count == 0:
            block.is_free = True
            # Zero out data to prevent information leakage
            if block.data is not None:
                block.data.zero_()
            self.free_blocks.add(block_id)
            self._total_frees += 1

    def _incref_block(self, block_id: int):
        """Increment reference count (for sharing)."""
        self.blocks[block_id].ref_count += 1

    # ------------------------------------------------------------------
    # Sequence Management
    # ------------------------------------------------------------------
    def create_sequence(self) -> int:
        """Create a new sequence and return its seq_id."""
        seq_id = self._next_seq_id
        self._next_seq_id += 1
        self.sequences[seq_id] = BlockTable(seq_id=seq_id)
        return seq_id

    def allocate_blocks(self, seq_id: int, num_new_tokens: int) -> int:
        """Allocate enough blocks for `num_new_tokens` additional tokens.

        Returns the number of newly allocated blocks.
        """
        table = self.sequences[seq_id]
        current_tokens = table.num_tokens
        target_tokens = current_tokens + num_new_tokens

        # Calculate blocks needed
        current_blocks = table.num_blocks
        target_blocks = (target_tokens + self.page_size - 1) // self.page_size
        blocks_needed = target_blocks - current_blocks

        if blocks_needed <= 0:
            return 0

        allocated = 0
        for _ in range(blocks_needed):
            block_id = self._allocate_block()
            if block_id is None:
                raise RuntimeError(
                    f"OOM: cannot allocate block. "
                    f"Free: {len(self.free_blocks)}, needed: {blocks_needed - allocated}"
                )
            table.physical_blocks.append(block_id)
            allocated += 1

        table.num_tokens = target_tokens
        return allocated

    def share_prefix(self, src_seq_id: int, dst_seq_id: int, num_shared_tokens: int):
        """Share prefix blocks between two sequences (used in beam search).

        The destination sequence inherits shared prefix blocks via reference
        counting. Subsequent writes to shared blocks trigger copy-on-write.

        Parameters
        ----------
        src_seq_id : int
            Source sequence to share from.
        dst_seq_id : int
            Destination sequence to share into.
        num_shared_tokens : int
            Number of prompt tokens to share.
        """
        src_table = self.sequences[src_seq_id]
        dst_table = self.sequences[dst_seq_id]

        if num_shared_tokens <= 0:
            return

        num_shared_blocks = (num_shared_tokens + self.page_size - 1) // self.page_size
        shared_blocks = src_table.physical_blocks[:num_shared_blocks]

        for block_id in shared_blocks:
            self._incref_block(block_id)

        dst_table.physical_blocks = list(shared_blocks)
        dst_table.num_tokens = num_shared_tokens
        dst_table.num_prompt_tokens = num_shared_tokens

    def free_sequence(self, seq_id: int):
        """Release all blocks owned by a sequence."""
        if seq_id not in self.sequences:
            return
        table = self.sequences.pop(seq_id)
        for block_id in table.physical_blocks:
            self._free_block(block_id)

    # ------------------------------------------------------------------
    # KV Cache I/O
    # ------------------------------------------------------------------
    @torch.no_grad()
    def write_kv(
        self,
        seq_id: int,
        layer_idx: int,
        logical_positions: torch.Tensor,  # shape (num_tokens,) — positions within sequence
        k_tensor: torch.Tensor,            # shape (num_tokens, num_kv_heads, head_dim)
        v_tensor: torch.Tensor,            # shape (num_tokens, num_kv_heads, head_dim)
    ):
        """Write K/V tensors into the cache at specified logical positions.

        Handles copy-on-write: if a block is shared (ref_count > 1), it is
        copied before writing.

        Parameters
        ----------
        seq_id : int
            Target sequence.
        layer_idx : int
            Which transformer layer (0-indexed).
        logical_positions : torch.Tensor, shape (N,)
            Token positions within the sequence (0 to seq_len-1).
        k_tensor : torch.Tensor, shape (N, num_kv_heads, head_dim)
            Key tensors to write.
        v_tensor : torch.Tensor, shape (N, num_kv_heads, head_dim)
            Value tensors to write.
        """
        table = self.sequences[seq_id]
        num_tokens = logical_positions.shape[0]

        for i in range(num_tokens):
            pos = logical_positions[i].item()
            block_idx = pos // self.page_size
            offset = pos % self.page_size
            block_id = table.physical_blocks[block_idx]

            # Copy-on-write
            if self.blocks[block_id].ref_count > 1:
                block_id = self._cow_block(block_id, seq_id, block_idx)
                self._cow_copies += 1

            self.blocks[block_id].data[layer_idx, 0, :, offset, :] = k_tensor[i].to(
                dtype=self.dtype, device=self.device
            )
            self.blocks[block_id].data[layer_idx, 1, :, offset, :] = v_tensor[i].to(
                dtype=self.dtype, device=self.device
            )

    @torch.no_grad()
    def read_kv(
        self,
        seq_id: int,
        layer_idx: int,
        logical_positions: torch.Tensor,  # shape (N,)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Read K/V tensors for specified positions.

        Returns
        -------
        k : torch.Tensor, shape (N, num_kv_heads, head_dim)
        v : torch.Tensor, shape (N, num_kv_heads, head_dim)
        """
        table = self.sequences[seq_id]
        num_tokens = logical_positions.shape[0]

        k_out = torch.zeros(num_tokens, self.num_kv_heads, self.head_dim,
                            dtype=self.dtype, device=self.device)
        v_out = torch.zeros(num_tokens, self.num_kv_heads, self.head_dim,
                            dtype=self.dtype, device=self.device)

        for i in range(num_tokens):
            pos = logical_positions[i].item()
            block_idx = pos // self.page_size
            offset = pos % self.page_size
            block_id = table.physical_blocks[block_idx]

            k_out[i] = self.blocks[block_id].data[layer_idx, 0, :, offset, :]
            v_out[i] = self.blocks[block_id].data[layer_idx, 1, :, offset, :]

        return k_out, v_out

    @torch.no_grad()
    def read_kv_batch(
        self,
        seq_id: int,
        layer_idx: int,
        start_pos: int,
        end_pos: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Read a contiguous range of K/V tensors (more efficient than per-token).

        Parameters
        ----------
        seq_id : int
        layer_idx : int
        start_pos : int
            Start position (inclusive).
        end_pos : int
            End position (exclusive).

        Returns
        -------
        k : torch.Tensor, shape (end_pos-start_pos, num_kv_heads, head_dim)
        v : torch.Tensor, shape (end_pos-start_pos, num_kv_heads, head_dim)
        """
        table = self.sequences[seq_id]
        num_tokens = end_pos - start_pos

        k_out = torch.zeros(num_tokens, self.num_kv_heads, self.head_dim,
                            dtype=self.dtype, device=self.device)
        v_out = torch.zeros(num_tokens, self.num_kv_heads, self.head_dim,
                            dtype=self.dtype, device=self.device)

        for i, pos in enumerate(range(start_pos, end_pos)):
            block_idx = pos // self.page_size
            offset = pos % self.page_size
            block_id = table.physical_blocks[block_idx]

            k_out[i] = self.blocks[block_id].data[layer_idx, 0, :, offset, :]
            v_out[i] = self.blocks[block_id].data[layer_idx, 1, :, offset, :]

        return k_out, v_out

    # ------------------------------------------------------------------
    # Copy-on-Write
    # ------------------------------------------------------------------
    def _cow_block(self, src_block_id: int, seq_id: int, table_idx: int) -> int:
        """Copy a shared block for write isolation.

        1. Allocate a new block
        2. Copy data from the shared block to the new block
        3. Decrement ref_count of the shared block
        4. Update the sequence's page table
        5. Return the new block ID
        """
        new_block_id = self._allocate_block()
        if new_block_id is None:
            raise RuntimeError("OOM during copy-on-write")

        # Copy data
        src_data = self.blocks[src_block_id].data
        if src_data is not None:
            self.blocks[new_block_id].data = src_data.clone()

        # Update ref counts
        self._free_block(src_block_id)  # decref old (may free if ref_count reaches 0)

        # Update page table
        self.sequences[seq_id].physical_blocks[table_idx] = new_block_id

        return new_block_id

    # ------------------------------------------------------------------
    # Memory & Statistics
    # ------------------------------------------------------------------
    @property
    def free_block_count(self) -> int:
        return len(self.free_blocks)

    @property
    def allocated_block_count(self) -> int:
        return self.num_blocks - len(self.free_blocks)

    @property
    def total_tokens_capacity(self) -> int:
        return self.num_blocks * self.page_size

    @property
    def memory_usage_bytes(self) -> int:
        """Estimate GPU memory usage."""
        if self.blocks[0].data is None:
            return 0
        return (
            self.num_blocks
            * self.num_layers
            * 2  # K + V
            * self.num_kv_heads
            * self.page_size
            * self.head_dim
            * self.blocks[0].data.element_size()
        )

    def memory_usage_mb(self) -> float:
        return self.memory_usage_bytes / (1024 ** 2)

    def stats(self) -> dict:
        """Return current memory management statistics."""
        return {
            "num_blocks": self.num_blocks,
            "free_blocks": self.free_block_count,
            "allocated_blocks": self.allocated_block_count,
            "active_sequences": len(self.sequences),
            "total_allocations": self._total_allocations,
            "total_frees": self._total_frees,
            "cow_copies": self._cow_copies,
            "memory_mb": self.memory_usage_mb(),
            "utilization_pct": 100.0 * self.allocated_block_count / self.num_blocks,
        }

    def reset(self):
        """Reset all state (for testing)."""
        for block in self.blocks:
            block.ref_count = 0
            block.is_free = True
            block.access_count = 0
        self.free_blocks = set(range(self.num_blocks))
        self.sequences.clear()
        self._next_seq_id = 0
        self._total_allocations = 0
        self._total_frees = 0
        self._cow_copies = 0

    def __repr__(self) -> str:
        s = self.stats()
        return (
            f"PagedKVCache(blocks={s['num_blocks']}, free={s['free_blocks']}, "
            f"seqs={s['active_sequences']}, mem={s['memory_mb']:.0f}MB, "
            f"util={s['utilization_pct']:.1f}%)"
        )


# =============================================================================
# Utility: GQA Broadcast Helper
# =============================================================================
def broadcast_kv_for_gqa(
    k: torch.Tensor,  # (seq_len, num_kv_heads, head_dim)
    v: torch.Tensor,  # (seq_len, num_kv_heads, head_dim)
    num_q_heads: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Broadcast KV from GQA heads to match Q heads.

    For Grouped-Query Attention, the number of KV heads is smaller than
    the number of Q heads. This function repeats KV heads to match.

    Example: num_kv_heads=4, num_q_heads=32 → each KV head is repeated 8 times.

    Parameters
    ----------
    k : (seq_len, num_kv_heads, head_dim)
    v : (seq_len, num_kv_heads, head_dim)
    num_q_heads : int
        Target number of query heads.

    Returns
    -------
    k_broadcast : (seq_len, num_q_heads, head_dim)
    v_broadcast : (seq_len, num_q_heads, head_dim)
    """
    num_kv_heads = k.shape[1]
    if num_q_heads == num_kv_heads:
        return k, v

    # Group size: how many Q heads share one KV head
    group_size = num_q_heads // num_kv_heads
    # (seq, kv_heads, head_dim) → (seq, kv_heads, 1, head_dim) → repeat → (seq, q_heads, head_dim)
    k_bc = k.unsqueeze(2).expand(-1, -1, group_size, -1).reshape(-1, num_q_heads, k.shape[-1])
    v_bc = v.unsqueeze(2).expand(-1, -1, group_size, -1).reshape(-1, num_q_heads, v.shape[-1])
    return k_bc, v_bc
