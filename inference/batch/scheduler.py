"""
=============================================================================
Inference Scheduler — Request Scheduling & Chunked Prefill
=============================================================================

Reference:
    Agrawal et al., "SARATHI: Efficient LLM Inference by Piggybacking
    Decodes with Chunked Prefills", SOSP 2023.

    Patel et al., "Splitwise: Efficient Generative LLM Inference Using
    Phase Splitting", ISCA 2024.

Core Idea
---------
LLM inference has two distinct phases with different compute characteristics:

    1. Prefill: Process all prompt tokens in parallel
       → Compute-bound (matrix multiplies, attention over full prompt)
       → Latency proportional to prompt length

    2. Decode: Generate one token at a time autoregressively
       → Memory-bandwidth-bound (reads all weights, writes one token)
       → Latency proportional to model size, NOT sequence length

Problem: When a long prefill request arrives during decoding, it can
block decode steps for many milliseconds (the "prefill bubble").

Solutions implemented:
    1. Chunked Prefill (SARATHI): Split long prefill into smaller chunks
       and interleave with decode steps → smooths latency
    2. Priority Scheduling: Urgent/real-time requests jump the queue
    3. Prefill-Decode Disaggregation: (conceptual) separate prefill and
       decode across different workers/GPUs
"""

from __future__ import annotations

import torch
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque
import time
import heapq


# =============================================================================
# Scheduler Config
# =============================================================================
@dataclass
class SchedulerConfig:
    """Configuration for the inference scheduler.

    Attributes
    ----------
    policy : str
        "fifo" — first in, first out
        "priority" — higher priority requests served first
        "shortest_first" — shortest prompts first (minimizes avg latency)
    max_batch_size : int
        Maximum concurrent requests.
    max_waiting : int
        Maximum requests in queue before rejecting.
    use_chunked_prefill : bool
        Enable chunked prefill (SARATHI).
    prefill_chunk_size : int
        Tokens per prefill chunk.
    max_prefill_tokens : int
        Maximum total prefill tokens per batch.
    timeout_ms : int
        Max time a request can wait.
    """
    policy: str = "fifo"
    max_batch_size: int = 8
    max_waiting: int = 256
    use_chunked_prefill: bool = True
    prefill_chunk_size: int = 512
    max_prefill_tokens: int = 8192
    timeout_ms: int = 30000


# =============================================================================
# Request (scheduler-facing)
# =============================================================================
@dataclass
class ScheduleRequest:
    """A request tracked by the scheduler.

    Attributes
    ----------
    id : int
    prompt_ids : torch.Tensor
    prefill_position : int
        How many prompt tokens have been prefilled so far (for chunked prefill).
    total_prompt_len : int
        Total prompt length.
    max_new_tokens : int
    priority : int
    arrival_time : float
    admitted_time : float or None
    finished : bool
    """
    id: int
    prompt_ids: torch.Tensor
    prefill_position: int = 0
    total_prompt_len: int = 0
    max_new_tokens: int = 256
    priority: int = 0
    arrival_time: float = field(default_factory=time.time)
    admitted_time: Optional[float] = None
    finished: bool = False

    @property
    def prefill_remaining(self) -> int:
        return max(0, self.total_prompt_len - self.prefill_position)

    @property
    def is_prefill_complete(self) -> bool:
        return self.prefill_position >= self.total_prompt_len

    @property
    def waiting_time_ms(self) -> float:
        ref = self.admitted_time or time.time()
        return (ref - self.arrival_time) * 1000


# =============================================================================
# Inference Scheduler
# =============================================================================
class InferenceScheduler:
    """
    Request scheduler for LLM inference with chunked prefill support.

    Orchestrates the prefill-decode cycle:
        1. Select requests for the next batch
        2. For prefill: split into chunks, interleave with decode
        3. Track completion, handle timeouts

    Usage
    -----
    >>> scheduler = InferenceScheduler(SchedulerConfig())
    >>> req_id = scheduler.submit(prompt_ids, priority=1)
    >>> batch_ids, batch_type = scheduler.schedule_next()
    >>> # ... run model forward ...
    >>> scheduler.mark_step_complete(req_id, finished=False)
    """

    def __init__(self, config: SchedulerConfig):
        self.config = config
        self._requests: Dict[int, ScheduleRequest] = {}
        self._queue: deque[int] = deque()  # FIFO
        self._priority_queue: List[Tuple[int, int, int]] = []  # (-priority, arrival_order, id)
        self._next_id: int = 0
        self._arrival_counter: int = 0  # Tie-breaker for priority queue

        # Current batch
        self._active_ids: List[int] = []

        # Stats
        self._total_submitted: int = 0
        self._total_completed: int = 0
        self._total_timeouts: int = 0

    # ------------------------------------------------------------------
    # Request Submission
    # ------------------------------------------------------------------
    def submit(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 256,
        priority: int = 0,
    ) -> int:
        """Submit a new inference request.

        Returns the request ID.
        """
        if len(self._requests) >= self.config.max_waiting:
            raise RuntimeError(
                f"Request queue full ({self.config.max_waiting}). "
                f"Try again later."
            )

        req_id = self._next_id
        self._next_id += 1

        req = ScheduleRequest(
            id=req_id,
            prompt_ids=prompt_ids,
            total_prompt_len=prompt_ids.shape[0],
            max_new_tokens=max_new_tokens,
            priority=priority,
        )
        self._requests[req_id] = req
        self._queue.append(req_id)
        heapq.heappush(
            self._priority_queue,
            (-priority, self._arrival_counter, req_id)
        )
        self._arrival_counter += 1
        self._total_submitted += 1

        return req_id

    # ------------------------------------------------------------------
    # Scheduling
    # ------------------------------------------------------------------
    def schedule_next(self) -> Tuple[List[int], str]:
        """Select the next batch of requests to process.

        Returns
        -------
        request_ids : List[int]
            IDs of requests in this batch.
        phase : str
            "prefill" or "decode" — what phase this batch is for.
        """
        self._active_ids = self._select_batch()

        # Classify phase
        has_prefill = any(
            not self._requests[rid].is_prefill_complete
            for rid in self._active_ids
        )
        has_decode = any(
            self._requests[rid].is_prefill_complete
            for rid in self._active_ids
        )

        if has_prefill:
            return self._active_ids, "prefill"
        elif has_decode:
            return self._active_ids, "decode"
        else:
            return [], "idle"

    def _select_batch(self) -> List[int]:
        """Select up to max_batch_size requests for the next forward pass."""
        selected = []
        prefill_tokens = 0

        # Source queue based on policy
        if self.config.policy == "priority":
            # Work on a COPY to avoid destroying the priority queue
            source = list(self._priority_queue)  # list of (-priority, arrival, rid)
        else:
            # FIFO or shortest_first
            source = list(self._queue)

        # Process queue
        candidates = []
        for entry in source:
            if self.config.policy == "priority":
                neg_pri, _, rid = entry
            else:
                rid = entry

            if rid not in self._requests:
                continue

            req = self._requests[rid]
            if req.finished:
                continue

            # Check timeout
            if req.waiting_time_ms > self.config.timeout_ms:
                req.finished = True
                self._total_timeouts += 1
                continue

            candidates.append(rid)

        # Select up to max_batch_size
        for rid in candidates[:self.config.max_batch_size]:
            req = self._requests[rid]

            if not req.is_prefill_complete:
                # Chunked prefill
                chunk = min(
                    req.prefill_remaining,
                    self.config.prefill_chunk_size,
                )
                if prefill_tokens + chunk <= self.config.max_prefill_tokens:
                    prefill_tokens += chunk
                    selected.append(rid)
                    if rid in self._queue:
                        self._queue.remove(rid)
            else:
                # Decode — always admits
                selected.append(rid)

        return selected

    def schedule_single_decode(self, req_id: int):
        """Schedule a single decode step (bypasses batch for 1-request edge use)."""
        self._active_ids = [req_id]

    # ------------------------------------------------------------------
    # Post-Step Updates
    # ------------------------------------------------------------------
    def mark_prefill_progress(self, req_id: int, tokens_processed: int):
        """Update prefill progress for chunked prefill."""
        if req_id in self._requests:
            self._requests[req_id].prefill_position += tokens_processed

    def mark_finished(self, req_id: int):
        """Mark a request as fully completed."""
        if req_id in self._requests:
            self._requests[req_id].finished = True
            self._total_completed += 1

    def get_request(self, req_id: int) -> Optional[ScheduleRequest]:
        return self._requests.get(req_id)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------
    def stats(self) -> dict:
        active_prefills = sum(
            1 for rid in self._active_ids
            if rid in self._requests and not self._requests[rid].is_prefill_complete
        )
        active_decodes = sum(
            1 for rid in self._active_ids
            if rid in self._requests and self._requests[rid].is_prefill_complete
        )
        return {
            "policy": self.config.policy,
            "total_submitted": self._total_submitted,
            "total_completed": self._total_completed,
            "total_timeouts": self._total_timeouts,
            "pending_requests": len(self._requests) - self._total_completed,
            "active_prefills": active_prefills,
            "active_decodes": active_decodes,
            "chunked_prefill": self.config.use_chunked_prefill,
        }

    def summary(self) -> str:
        s = self.stats()
        return (
            f"InferenceScheduler(policy={s['policy']}, submitted={s['total_submitted']}, "
            f"completed={s['total_completed']}, active_p={s['active_prefills']}, "
            f"active_d={s['active_decodes']})"
        )

    def __repr__(self) -> str:
        return self.summary()
