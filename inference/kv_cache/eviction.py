"""
=============================================================================
KV Cache Eviction Policies
=============================================================================

When KV cache memory is exhausted, eviction policies determine which
cached tokens to discard. The choice of policy significantly impacts
generation quality, especially for long-context tasks.

Reference:
    Xiao et al., "Efficient Streaming Language Models with Attention Sinks",
    (StreamingLLM), 2023.

    Zhang et al., "H2O: Heavy-Hitter Oracle for Efficient Generative
    Inference of Large Language Models", NeurIPS 2023.

Supported Policies
------------------
1. **LRU** (Least Recently Used): Evicts oldest cache entries first.
   Simple and effective for FIFO workloads.

2. **LFU** (Least Frequently Used): Evicts entries accessed least often.
   Better for workloads with repeated access patterns.

3. **H2O** (Heavy-Hitter Oracle): Uses attention scores to identify
   "heavy hitter" tokens that accumulate most of the attention mass.
   Keeps these high-attention tokens + recent tokens.

4. **StreamingLLM**: Keeps initial "attention sink" tokens (first 4)
   + most recent W tokens. Discards everything in the middle.
   Enables infinite-length streaming without retraining.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import List, Optional, Tuple
from dataclasses import dataclass
from collections import OrderedDict


# =============================================================================
# Data Structures
# =============================================================================
@dataclass
class CacheEntry:
    """Metadata for a single cache entry."""
    key: int              # Token position or block ID
    last_access: float    # Timestamp of last access
    access_count: int     # Total number of accesses
    cumulative_attention: float = 0.0  # Sum of attention scores (for H2O)
    is_attention_sink: bool = False     # Is this one of the initial "sink" tokens?


# =============================================================================
# Base Eviction Policy
# =============================================================================
class BaseEvictionPolicy:
    """Abstract base for KV cache eviction policies.

    Subclasses must implement get_victim().
    """

    def __init__(self, max_entries: int):
        self.max_entries = max_entries
        self._entries: OrderedDict[int, CacheEntry] = OrderedDict()

    def touch(self, key: int, timestamp: float):
        """Record that a cache entry was accessed."""
        if key in self._entries:
            entry = self._entries[key]
            entry.last_access = timestamp
            entry.access_count += 1
            self._entries.move_to_end(key)
        else:
            self._entries[key] = CacheEntry(
                key=key, last_access=timestamp, access_count=1
            )

    def record_attention(self, key: int, attention_score: float):
        """Record attention score for H2O-style policies."""
        if key in self._entries:
            self._entries[key].cumulative_attention += attention_score

    def is_full(self) -> bool:
        return len(self._entries) >= self.max_entries

    def get_victim(self) -> int:
        """Select the next entry to evict. Must be implemented by subclasses."""
        raise NotImplementedError

    def evict(self) -> Optional[int]:
        """Evict one entry. Returns the evicted key or None."""
        if len(self._entries) == 0:
            return None
        victim = self.get_victim()
        if victim is not None:
            del self._entries[victim]
        return victim

    def evict_batch(self, n: int) -> List[int]:
        """Evict n entries."""
        evicted = []
        for _ in range(n):
            v = self.evict()
            if v is None:
                break
            evicted.append(v)
        return evicted

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: int) -> bool:
        return key in self._entries


# =============================================================================
# Concrete Policies
# =============================================================================
class LRUPolicy(BaseEvictionPolicy):
    """Least Recently Used: evict the entry with the oldest last_access time."""

    def get_victim(self) -> Optional[int]:
        if len(self._entries) == 0:
            return None
        # First item in OrderedDict is the least recently accessed
        victim, _ = next(iter(self._entries.items()))
        return victim


class LFUPolicy(BaseEvictionPolicy):
    """Least Frequently Used: evict the entry with the fewest accesses."""

    def get_victim(self) -> Optional[int]:
        if len(self._entries) == 0:
            return None
        return min(self._entries.items(), key=lambda x: x[1].access_count)[0]


class H2OPolicy(BaseEvictionPolicy):
    """
    Heavy-Hitter Oracle (H2O).

    Identifies "heavy hitter" tokens that attract a disproportionate share
    of attention. Combines two retention criteria:

        1. Heavy Hitters: Tokens with high cumulative attention scores.
           These represent "important" content that the model frequently
           attends to (e.g., key entities, instructions).

        2. Recent Tokens: Always keep the most recent tokens to ensure
           local coherence.

    Eviction always targets tokens with the LOWEST cumulative attention
    among non-recent, non-sink tokens.

    Parameters
    ----------
    max_entries : int
        Total capacity.
    heavy_hitter_ratio : float
        Fraction of cache reserved for heavy hitters (top-K by attention).
        The rest is for recent tokens.
    """
    def __init__(
        self,
        max_entries: int,
        heavy_hitter_ratio: float = 0.5,
    ):
        super().__init__(max_entries)
        self.heavy_hitter_ratio = heavy_hitter_ratio
        self.num_heavy_hitters = int(max_entries * heavy_hitter_ratio)
        self.num_recent = max_entries - self.num_heavy_hitters
        self._recent_keys: List[int] = []  # Track recent tokens in order

    def touch(self, key: int, timestamp: float):
        super().touch(key, timestamp)
        if key not in self._recent_keys:
            self._recent_keys.append(key)

    def get_victim(self) -> Optional[int]:
        if len(self._entries) == 0:
            return None

        # Find heavy hitters (top by attention)
        sorted_entries = sorted(
            self._entries.items(),
            key=lambda x: x[1].cumulative_attention,
            reverse=True,
        )
        heavy_hitter_keys = {
            k for k, _ in sorted_entries[:self.num_heavy_hitters]
        }

        # Recent keys to keep
        recent_to_keep = set(self._recent_keys[-self.num_recent:])
        protected = heavy_hitter_keys | recent_to_keep

        # Evict the least-attention entry that isn't protected
        candidates = [
            (k, e) for k, e in sorted_entries
            if k not in protected
        ]

        if candidates:
            # Evict the one with lowest attention
            return min(candidates, key=lambda x: x[1].cumulative_attention)[0]

        # If all are protected, evict the lowest-attention one
        return sorted_entries[-1][0]


class StreamingLLMPolicy(BaseEvictionPolicy):
    """
    StreamingLLM Policy.

    Observation: Initial tokens serve as "attention sinks" — even though
    they carry little semantic meaning, the model assigns them high attention
    scores. Discarding these sink tokens causes a sharp perplexity increase.

    Solution: Always keep:
        1. Initial K tokens (typically K=4, the "attention sinks")
        2. Most recent W tokens (for local coherence)

    Everything in the middle can be safely evicted.

    Parameters
    ----------
    max_entries : int
        Total cache capacity.
    num_initial_tokens : int
        Number of initial "sink" tokens to always keep (default 4).
    num_recent_tokens : int
        Number of most recent tokens to keep (default = capacity - 4).
    """
    def __init__(
        self,
        max_entries: int,
        num_initial_tokens: int = 4,
        num_recent_tokens: Optional[int] = None,
    ):
        super().__init__(max_entries)
        self.num_initial_tokens = num_initial_tokens
        self.num_recent_tokens = num_recent_tokens or (max_entries - num_initial_tokens)
        self._insertion_order: List[int] = []

    def touch(self, key: int, timestamp: float):
        super().touch(key, timestamp)
        if key not in self._insertion_order:
            self._insertion_order.append(key)
        # Mark initial tokens as attention sinks
        if len(self._insertion_order) <= self.num_initial_tokens:
            self._entries[key].is_attention_sink = True

    def get_victim(self) -> Optional[int]:
        if len(self._entries) <= self.num_initial_tokens + self.num_recent_tokens:
            return None

        # The "middle" tokens are those between initial sinks and recent
        initial_keys = set(self._insertion_order[:self.num_initial_tokens])
        recent_keys = set(self._insertion_order[-self.num_recent_tokens:])
        protected = initial_keys | recent_keys

        # Evict the oldest non-protected token
        for key in self._insertion_order:
            if key not in protected and key in self._entries:
                return key

        return None


# =============================================================================
# Policy Factory
# =============================================================================
POLICY_REGISTRY = {
    "lru": LRUPolicy,
    "lfu": LFUPolicy,
    "h2o": H2OPolicy,
    "streaming_llm": StreamingLLMPolicy,
}


def create_eviction_policy(
    policy_name: str,
    max_entries: int,
    **kwargs,
) -> BaseEvictionPolicy:
    """Factory for creating eviction policy instances.

    Parameters
    ----------
    policy_name : str
        One of: "lru", "lfu", "h2o", "streaming_llm".
    max_entries : int
        Maximum cache entries.
    **kwargs
        Passed to policy constructor (e.g., heavy_hitter_ratio for H2O,
        num_initial_tokens for StreamingLLM).

    Returns
    -------
    BaseEvictionPolicy
    """
    if policy_name not in POLICY_REGISTRY:
        raise ValueError(
            f"Unknown eviction policy '{policy_name}'. "
            f"Available: {list(POLICY_REGISTRY.keys())}"
        )
    return POLICY_REGISTRY[policy_name](max_entries=max_entries, **kwargs)


# =============================================================================
# Attention Score Aggregation for H2O
# =============================================================================
@torch.no_grad()
def compute_h2o_scores(
    attention_weights: torch.Tensor,  # (num_layers, num_heads, seq_len, seq_len)
    aggregation: str = "sum",
) -> torch.Tensor:
    """Compute per-token "heavy hitter" scores from attention weights.

    Aggregates attention across all layers and heads.

    Parameters
    ----------
    attention_weights : (L, H, S, S)
        Full attention weight tensor.
    aggregation : "sum" or "max"
        How to aggregate across layers: sum (total attention received)
        or max (peak attention received).

    Returns
    -------
    scores : (S,)
        Per-position heavy-hitter score.
    """
    # Sum attention received by each key position across all queries
    # attention_weights: (L, H, Q, K) — K is the key dimension
    # We want per-key-position scores: sum over Q, H, L
    if aggregation == "sum":
        scores = attention_weights.sum(dim=(0, 1, 2))  # (seq_len,)
    elif aggregation == "max":
        scores = attention_weights.amax(dim=(0, 1, 2))  # (seq_len,)
    else:
        raise ValueError(f"Unknown aggregation: {aggregation}")

    return scores


def get_top_heavy_hitters(
    scores: torch.Tensor,
    top_k: int,
    exclude_recent: int = 0,
) -> torch.Tensor:
    """Get indices of top-K heavy hitter tokens.

    Parameters
    ----------
    scores : (S,)
        Per-token attention scores.
    top_k : int
        Number of heavy hitters to select.
    exclude_recent : int
        Exclude the most recent `exclude_recent` tokens (they are always kept).

    Returns
    -------
    indices : (top_k,)
        Indices of heavy hitter tokens.
    """
    if exclude_recent > 0:
        scores = scores[:-exclude_recent] if exclude_recent < len(scores) else scores[:0]

    if len(scores) <= top_k:
        return torch.arange(len(scores), device=scores.device)

    return torch.topk(scores, top_k).indices
