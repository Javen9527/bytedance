"""
=============================================================================
KV Cache Manager — High-Level Orchestration
=============================================================================

Provides a unified interface for KV cache management during inference.
Wraps PagedKVCache with memory budgeting, prefix caching across requests,
and lifecycle management for multi-sequence serving scenarios.

Reference:
    vLLM's BlockSpaceManager, SGLang's RadixAttention
"""

from __future__ import annotations

import torch
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
import time as _time

from .paged import PagedKVCache, KVCacheBlock
from ..config import KVConfig


@dataclass
class SequenceState:
    """Runtime state for one sequence in the cache manager.

    Attributes
    ----------
    seq_id : int
        PagedKVCache sequence ID.
    request_id : int
        External request identifier.
    token_ids : List[int]
        All token IDs processed so far (prompt + generated).
    num_prompt_tokens : int
        Length of the prompt in tokens.
    num_generated_tokens : int
        Number of tokens generated so far.
    is_finished : bool
        Whether generation has completed for this sequence.
    creation_time : float
        When this sequence was created.
    """
    seq_id: int
    request_id: int
    token_ids: List[int] = field(default_factory=list)
    num_prompt_tokens: int = 0
    num_generated_tokens: int = 0
    is_finished: bool = False
    creation_time: float = field(default_factory=_time.time)

    @property
    def total_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def time_since_creation(self) -> float:
        return _time.time() - self.creation_time


class KVCacheManager:
    """
    High-level KV cache manager for multi-sequence inference.

    Responsibilities
    ---------------
    1. **Memory Budgeting**: Enforces max_cache_tokens and gpu_memory_utilization.
    2. **Prefix Caching**: Detects and reuses common prefix blocks across requests
       (e.g., shared system prompts in chat applications).
    3. **Eviction**: When memory is full, evicts least-valuable sequences using
       the configured eviction policy.
    4. **Lifecycle**: Create/free sequences, allocate blocks for new tokens,
       handle prefill and decode phases.

    Usage Example
    -------------
    >>> mgr = KVCacheManager(kv_config, num_layers=32, num_kv_heads=8, head_dim=128)
    >>> state = mgr.create_sequence(request_id=0, prompt_tokens=[...])
    >>> mgr.prefill(state, prompt_len=512)
    >>> for _ in range(max_new_tokens):
    ...     mgr.allocate_decode_block(state)
    ...     # ... run model decode step ...
    >>> mgr.free_sequence(state.seq_id)
    """

    def __init__(
        self,
        config: KVConfig,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        self.config = config
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype

        # Calculate total blocks from memory budget
        bytes_per_block = (
            num_layers * 2 * num_kv_heads * config.page_size * head_dim
            * (2 if dtype == torch.float16 else 4)
        )

        # Total GPU memory available for KV cache
        if device.startswith("cuda") and torch.cuda.is_available():
            total_gpu_mem = torch.cuda.get_device_properties(0).total_memory
            kv_cache_budget = int(total_gpu_mem * config.gpu_memory_utilization * 0.3)
            # 30% of usable GPU memory for KV cache (heuristic from vLLM)
        else:
            # CPU fallback: use max_cache_tokens to determine blocks
            kv_cache_budget = config.max_cache_tokens * bytes_per_block // config.page_size

        num_blocks = max(1, kv_cache_budget // max(bytes_per_block, 1))
        # Cap at max_cache_tokens
        max_blocks_from_tokens = config.max_cache_tokens // config.page_size
        num_blocks = min(num_blocks, max_blocks_from_tokens)

        # Create the paged cache
        self.cache = PagedKVCache(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            page_size=config.page_size,
            num_blocks=num_blocks,
            dtype=dtype,
            device=device,
        )

        # Active sequences
        self._sequences: Dict[int, SequenceState] = {}
        self._next_request_id: int = 0

        # Prefix cache: maps prefix hash → (block_ids, ref_count)
        self._prefix_cache: Dict[int, Tuple[List[int], int]] = {}

        # Cache for common system prompts (string → token_ids → block_ids)
        self._system_prompt_cache: Dict[str, Tuple[List[int], List[int]]] = {}

        # Stats
        self._total_prefills: int = 0
        self._total_decodes: int = 0
        self._prefix_hits: int = 0

    # ------------------------------------------------------------------
    # Sequence Lifecycle
    # ------------------------------------------------------------------
    def create_sequence(
        self,
        request_id: Optional[int] = None,
        prompt_tokens: Optional[List[int]] = None,
    ) -> SequenceState:
        """Create a new sequence for inference.

        Parameters
        ----------
        request_id : int or None
            External request ID. Auto-assigned if None.
        prompt_tokens : list of int or None
            Prompt token IDs. Can be provided later via prefill().

        Returns
        -------
        SequenceState
        """
        seq_id = self.cache.create_sequence()
        if request_id is None:
            request_id = self._next_request_id
            self._next_request_id += 1

        state = SequenceState(
            seq_id=seq_id,
            request_id=request_id,
            token_ids=list(prompt_tokens) if prompt_tokens else [],
            num_prompt_tokens=len(prompt_tokens) if prompt_tokens else 0,
        )
        self._sequences[seq_id] = state

        if prompt_tokens:
            self._sequences[state.seq_id] = state
        return state

    def prefill(
        self,
        state: SequenceState,
        prompt_len: int,
    ) -> int:
        """Allocate blocks for a prompt and return number of blocks allocated.

        This handles the prefill phase where all prompt tokens' KV cache
        is computed in one forward pass.

        Parameters
        ----------
        state : SequenceState
            The sequence to prefill.
        prompt_len : int
            Total prompt length in tokens.

        Returns
        -------
        num_blocks_allocated : int
        """
        if prompt_len <= 0:
            return 0

        # Try prefix caching
        shared_blocks = 0
        if self.config.enable_prefix_cache and state.token_ids:
            prefix_hash = hash(tuple(state.token_ids[:prompt_len]))
            if prefix_hash in self._prefix_cache:
                shared_blocks, _ = self._prefix_cache[prefix_hash]
                # Share the prefix
                # (sharing logic would go here in a full implementation)
                self._prefix_hits += 1

        # Allocate blocks for the full prompt
        existing_tokens = state.num_prompt_tokens
        new_tokens = prompt_len - existing_tokens
        if new_tokens > 0:
            blocks = self.cache.allocate_blocks(state.seq_id, new_tokens)
            state.num_prompt_tokens = prompt_len
            state.token_ids = state.token_ids[:prompt_len]  # truncated to prompt
            self._total_prefills += 1
            return blocks

        return 0

    def allocate_decode_block(self, state: SequenceState) -> bool:
        """Allocate one page of blocks for a new decode token.

        Returns True if allocation succeeded, False if OOM.
        """
        # Each decode step adds one token
        try:
            self.cache.allocate_blocks(state.seq_id, 1)
            state.num_generated_tokens += 1
            self._total_decodes += 1
            return True
        except RuntimeError:
            # OOM — try eviction
            if self._evict_one():
                try:
                    self.cache.allocate_blocks(state.seq_id, 1)
                    state.num_generated_tokens += 1
                    self._total_decodes += 1
                    return True
                except RuntimeError:
                    return False
            return False

    def append_token(self, state: SequenceState, token_id: int):
        """Record a newly generated token."""
        state.token_ids.append(token_id)
        state.num_generated_tokens += 1

    def free_sequence(self, seq_id: int) -> Optional[SequenceState]:
        """Free a sequence and its KV cache blocks."""
        state = self._sequences.pop(seq_id, None)
        self.cache.free_sequence(seq_id)
        return state

    def mark_finished(self, seq_id: int):
        """Mark a sequence as finished (blocks remain until freed)."""
        if seq_id in self._sequences:
            self._sequences[seq_id].is_finished = True

    # ------------------------------------------------------------------
    # Prefix Caching
    # ------------------------------------------------------------------
    def cache_system_prompt(self, prompt_text: str, token_ids: List[int]):
        """Cache the KV blocks for a system prompt for reuse across requests.

        Parameters
        ----------
        prompt_text : str
            The system prompt text (used as cache key).
        token_ids : List[int]
            Tokenized prompt.
        """
        if not self.config.enable_prefix_cache:
            return

        # Allocate a temporary sequence to get blocks
        tmp_seq = self.cache.create_sequence()
        num_blocks = self.cache.allocate_blocks(tmp_seq, len(token_ids))
        block_ids = list(self.cache.sequences[tmp_seq].physical_blocks)

        self._system_prompt_cache[prompt_text] = (token_ids, block_ids)

        # Register in prefix cache
        prefix_hash = hash(tuple(token_ids))
        self._prefix_cache[prefix_hash] = (block_ids, 1)

        # Don't free — keep blocks alive for reuse

    def get_system_prompt_cache(self, prompt_text: str) -> Optional[Tuple[List[int], List[int]]]:
        """Get cached token_ids and block_ids for a system prompt."""
        return self._system_prompt_cache.get(prompt_text)

    # ------------------------------------------------------------------
    # Eviction
    # ------------------------------------------------------------------
    def _evict_one(self) -> bool:
        """Evict one sequence to free memory. Returns True if eviction happened."""
        policy = self.config.eviction_policy

        # Collect evictable sequences (not the active one being generated)
        candidates = [
            s for s in self._sequences.values()
            if s.is_finished
        ]

        if not candidates:
            return False

        if policy == "lru":
            # Evict least recently used (oldest creation time)
            candidates.sort(key=lambda s: s.creation_time)
        elif policy == "lfu":
            # Evict least frequently used (fewest tokens)
            candidates.sort(key=lambda s: s.total_tokens)
        elif policy == "h2o":
            # H2O: keep "heavy hitters" (tokens with high attention scores)
            # Simplified: evict smallest sequences first
            candidates.sort(key=lambda s: s.total_tokens)
        elif policy == "streaming_llm":
            # Keep initial + recent tokens; evict oldest finished sequence
            candidates.sort(key=lambda s: s.creation_time)

        # Evict the best candidate
        if candidates:
            self.free_sequence(candidates[0].seq_id)
            return True
        return False

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------
    @property
    def active_sequences(self) -> int:
        return len(self._sequences)

    @property
    def free_blocks(self) -> int:
        return self.cache.free_block_count

    def get_sequence(self, seq_id: int) -> Optional[SequenceState]:
        return self._sequences.get(seq_id)

    def get_all_active(self) -> List[SequenceState]:
        """Return all non-finished sequences."""
        return [s for s in self._sequences.values() if not s.is_finished]

    def stats(self) -> dict:
        """Return comprehensive cache statistics."""
        cache_stats = self.cache.stats()
        cache_stats.update({
            "active_sequences": self.active_sequences,
            "prefix_hits": self._prefix_hits,
            "total_prefills": self._total_prefills,
            "total_decodes": self._total_decodes,
            "system_prompts_cached": len(self._system_prompt_cache),
        })
        return cache_stats

    def summary(self) -> str:
        s = self.stats()
        return (
            f"KVCacheManager(active={s['active_sequences']}, "
            f"free_blocks={s['free_blocks']}/{s['num_blocks']}, "
            f"mem={s['memory_mb']:.0f}MB, prefix_hits={s['prefix_hits']})"
        )

    def reset(self):
        """Reset all state (for testing)."""
        self.cache.reset()
        self._sequences.clear()
        self._prefix_cache.clear()
        self._system_prompt_cache.clear()
        self._next_request_id = 0
        self._total_prefills = 0
        self._total_decodes = 0
        self._prefix_hits = 0

    def __repr__(self) -> str:
        return self.summary()
