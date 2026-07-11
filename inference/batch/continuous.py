"""
=============================================================================
Continuous Batching — Dynamic Request-Level Batching
=============================================================================

Reference:
    Yu et al., "Orca: A Distributed Serving System for Transformer-Based
    Generative Models", OSDI 2022.

    Kwon et al., "Efficient Memory Management for Large Language Model
    Serving with PagedAttention" (vLLM), SOSP 2023.

Core Idea
---------
Traditional "static" batching waits for all requests in a batch to finish
before starting new ones. This is wasteful because:
    - Requests have different sequence lengths (some finish early)
    - Short requests wait for long ones
    - GPU sits idle while waiting for batch to fill

Continuous (in-flight) batching:
    - New requests can JOIN an active batch at any iteration
    - Finished requests LEAVE the batch immediately
    - GPU never waits — always processes available tokens

This is the key technique behind vLLM's 10-20x throughput improvement
over naive HF transformers serving.

For edge deployment (single-user), continuous batching is less relevant,
but for multi-user edge servers (e.g., Jetson serving multiple clients),
it's essential.
"""

from __future__ import annotations

import torch
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
import time
from collections import deque


# =============================================================================
# Data Structures
# =============================================================================
@dataclass
class BatchRequest:
    """One request in the batch.

    Attributes
    ----------
    request_id : int
        Unique request identifier.
    prompt_ids : torch.Tensor
        Tokenized prompt, shape (prompt_len,).
    max_new_tokens : int
        Maximum tokens to generate.
    temperature : float
        Sampling temperature.
    is_prefill : bool
        Whether this request is in the prefill phase.
    num_completed_tokens : int
        Number of tokens generated so far (decode tokens).
    arrival_time : float
        When this request arrived.
    priority : int
        Priority level (higher = more urgent). For priority scheduling.
    finished : bool
        Whether generation has completed.
    """
    request_id: int
    prompt_ids: torch.Tensor
    max_new_tokens: int = 256
    temperature: float = 0.0
    is_prefill: bool = True
    num_completed_tokens: int = 0
    arrival_time: float = field(default_factory=time.time)
    priority: int = 0
    finished: bool = False

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.max_new_tokens - self.num_completed_tokens)

    @property
    def total_tokens_processed(self) -> int:
        return self.prompt_ids.shape[0] + self.num_completed_tokens


@dataclass
class BatchState:
    """State of the currently running batch.

    Attributes
    ----------
    active_requests : Dict[int, BatchRequest]
        Currently active requests by ID.
    batch_input_ids : torch.Tensor
        Concatenated input IDs for the batch, shape (total_tokens,).
    request_slices : Dict[int, Tuple[int, int]]
        Slice of batch_input_ids belonging to each request: (start, end).
    """
    active_requests: Dict[int, BatchRequest] = field(default_factory=dict)
    batch_input_ids: Optional[torch.Tensor] = None
    request_slices: Dict[int, Tuple[int, int]] = field(default_factory=dict)

    @property
    def num_active(self) -> int:
        return len(self.active_requests)

    def get_active_ids(self) -> List[int]:
        return list(self.active_requests.keys())

    def get_active_requests(self) -> List[BatchRequest]:
        return list(self.active_requests.values())


# =============================================================================
# Continuous Batcher
# =============================================================================
class ContinuousBatcher:
    """
    Manages dynamic batching of inference requests.

    Features:
        - New requests join active batch without blocking
        - Finished requests leave batch immediately
        - Prefill and decode phases managed together
        - Memory-efficient padding/truncation

    Usage
    -----
    >>> batcher = ContinuousBatcher(max_batch_size=8, max_seq_len=4096)
    >>> batcher.add_request(prompt_ids, max_new_tokens=256)
    >>> while batcher.has_active():
    ...     batch = batcher.get_next_batch()
    ...     logits = model(batch)
    ...     batcher.update(logits)
    """

    def __init__(
        self,
        max_batch_size: int = 8,
        max_seq_len: int = 4096,
        pad_token_id: int = 0,
        device: torch.device = torch.device("cpu"),
    ):
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id
        self.device = device

        # Waiting requests (not yet admitted to batch)
        self._waiting: deque[BatchRequest] = deque()

        # Active batch state
        self._batch = BatchState()

        # Finished request IDs pending collection
        self._finished: List[BatchRequest] = []

        # Token budget management
        self._total_tokens_in_batch: int = 0

        # Request ID counter
        self._next_id: int = 0

    # ------------------------------------------------------------------
    # Request Management
    # ------------------------------------------------------------------
    def add_request(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        priority: int = 0,
    ) -> int:
        """Add a new request to the waiting queue.

        Returns the assigned request_id.
        """
        req_id = self._next_id
        self._next_id += 1

        request = BatchRequest(
            request_id=req_id,
            prompt_ids=prompt_ids.to(self.device),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            priority=priority,
        )
        self._waiting.append(request)
        return req_id

    def has_active(self) -> bool:
        """Check if there are active or waiting requests."""
        return self._batch.num_active > 0 or len(self._waiting) > 0

    # ------------------------------------------------------------------
    # Batch Construction
    # ------------------------------------------------------------------
    def get_next_batch(self) -> Optional[torch.Tensor]:
        """Get the next batch of input IDs for model forward pass.

        Returns None if no requests are active or waiting.
        """
        # Admit new requests
        self._admit_requests()

        if self._batch.num_active == 0:
            return None

        # Build padded batch
        return self._build_batch()

    def _admit_requests(self):
        """Move requests from waiting queue to active batch if there's room."""
        while len(self._waiting) > 0 and self._batch.num_active < self.max_batch_size:
            request = self._waiting.popleft()

            # Check sequence length budget
            new_total = self._total_tokens_in_batch + request.prompt_ids.shape[0]
            if new_total > self.max_seq_len * self.max_batch_size:
                # Not enough room — put back
                self._waiting.appendleft(request)
                break

            self._batch.active_requests[request.request_id] = request
            self._total_tokens_in_batch += request.prompt_ids.shape[0]

    def _build_batch(self) -> Optional[torch.Tensor]:
        """Build the padded batch tensor for the model forward."""
        if self._batch.num_active == 0:
            return None

        # Collect per-request sequences
        seq_lengths = []
        for req in self._batch.active_requests.values():
            if req.is_prefill:
                seq_lengths.append(req.prompt_ids.shape[0])
            else:
                # Decode: only the last token
                seq_lengths.append(1)

        max_len = max(seq_lengths) if seq_lengths else 0
        batch_size = len(seq_lengths)
        batch = torch.full(
            (batch_size, max_len), self.pad_token_id,
            dtype=torch.long, device=self.device,
        )

        self._batch.request_slices.clear()
        for i, (req_id, req) in enumerate(self._batch.active_requests.items()):
            if req.is_prefill:
                prompt_len = req.prompt_ids.shape[0]
                batch[i, -prompt_len:] = req.prompt_ids
                self._batch.request_slices[req_id] = (max_len - prompt_len, max_len)
            else:
                # Decode: one new token
                batch[i, -1] = req.prompt_ids[-1] if len(req.prompt_ids) > 0 else self.pad_token_id
                self._batch.request_slices[req_id] = (max_len - 1, max_len)

        self._batch.batch_input_ids = batch
        return batch

    # ------------------------------------------------------------------
    # Post-Forward Update
    # ------------------------------------------------------------------
    def update(
        self,
        next_tokens: torch.Tensor,  # (batch_size,)
        eos_token_id: Optional[int] = None,
    ):
        """Update batch state after one model forward pass.

        Parameters
        ----------
        next_tokens : (batch_size,)
            Sampled next token for each request in the batch.
        eos_token_id : int or None
            Token ID that signals generation completion.
        """
        for i, (req_id, req) in enumerate(list(self._batch.active_requests.items())):
            token = next_tokens[i].item()

            # Mark prefill as complete (first decode step)
            if req.is_prefill:
                req.is_prefill = False

            # Append token
            req.prompt_ids = torch.cat([
                req.prompt_ids,
                torch.tensor([token], device=self.device)
            ])
            req.num_completed_tokens += 1

            # Check completion conditions
            if eos_token_id is not None and token == eos_token_id:
                req.finished = True
            elif req.num_completed_tokens >= req.max_new_tokens:
                req.finished = True

            # Remove finished requests
            if req.finished:
                self._finished.append(req)
                del self._batch.active_requests[req_id]
                self._total_tokens_in_batch -= req.prompt_ids.shape[0]

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------
    def get_finished_requests(self) -> List[BatchRequest]:
        """Get and clear finished requests."""
        finished = list(self._finished)
        self._finished.clear()
        return finished

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------
    def stats(self) -> dict:
        return {
            "active_requests": self._batch.num_active,
            "waiting_requests": len(self._waiting),
            "finished_requests": len(self._finished),
            "total_tokens_in_batch": self._total_tokens_in_batch,
            "batch_capacity": self.max_batch_size,
        }

    def summary(self) -> str:
        s = self.stats()
        return (
            f"ContinuousBatcher(active={s['active_requests']}, "
            f"waiting={s['waiting_requests']}, capacity={s['batch_capacity']})"
        )

    def __repr__(self) -> str:
        return self.summary()
