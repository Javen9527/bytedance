"""
=============================================================================
Autoregressive Generator — Sampling & Logit Processing
=============================================================================

Provides all generation strategies for LLM inference:
    - Greedy decoding
    - Temperature sampling
    - Top-K sampling
    - Top-P (nucleus) sampling
    - Beam search
    - Repetition penalty
    - Length penalty
    - Stopping criteria (EOS, stop strings, max tokens)

Works with the inference engine's KV cache and attention optimization.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Callable, Dict, Tuple
from dataclasses import dataclass, field
import time
import warnings


# =============================================================================
# Logit Processors
# =============================================================================
class RepetitionPenaltyProcessor:
    """Penalize tokens that have appeared in the context.

    penalty = 1.0 → no penalty
    penalty > 1.0 → penalize (reduce probability)
    penalty < 1.0 → encourage (increase probability) — rarely used
    """

    def __init__(self, penalty: float = 1.1):
        self.penalty = penalty

    def __call__(
        self,
        logits: torch.Tensor,  # (batch, vocab_size)
        input_ids: torch.Tensor,  # (batch, seq_len)
    ) -> torch.Tensor:
        if self.penalty == 1.0:
            return logits

        for i in range(logits.shape[0]):
            unique_tokens = set(input_ids[i].tolist())
            for token_id in unique_tokens:
                if logits[i, token_id] > 0:
                    logits[i, token_id] /= self.penalty
                else:
                    logits[i, token_id] *= self.penalty

        return logits


class TemperatureProcessor:
    """Scale logits by temperature."""

    def __init__(self, temperature: float = 1.0):
        self.temperature = temperature

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        if self.temperature == 0:
            return logits
        return logits / self.temperature


class TopKProcessor:
    """Keep only the top-K highest logits, set rest to -inf."""

    def __init__(self, top_k: int = 50):
        self.top_k = top_k

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        if self.top_k <= 0 or self.top_k >= logits.shape[-1]:
            return logits

        top_k_vals, _ = torch.topk(logits, min(self.top_k, logits.shape[-1]), dim=-1)
        threshold = top_k_vals[:, -1].unsqueeze(-1)
        logits[logits < threshold] = float("-inf")
        return logits


class TopPProcessor:
    """Nucleus sampling: keep smallest set of tokens whose cumulative
    probability >= top_p."""

    def __init__(self, top_p: float = 0.9):
        self.top_p = top_p

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        if self.top_p >= 1.0:
            return logits

        probs = F.softmax(logits, dim=-1)
        sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)

        # Mask tokens with cumulative probability > top_p
        mask = cumsum - sorted_probs > self.top_p
        sorted_probs[mask] = 0.0

        # Scatter back
        probs = sorted_probs.scatter(1, sorted_indices, sorted_probs)
        logits = torch.log(probs.clamp(min=1e-12))

        return logits


# =============================================================================
# Stopping Criteria
# =============================================================================
@dataclass
class StoppingCriteria:
    """Check if generation should stop.

    Attributes
    ----------
    max_new_tokens : int
        Maximum tokens to generate.
    eos_token_id : int or None
        Stop when this token is generated.
    stop_strings : List[str]
        Stop when any of these strings are generated.
    """
    max_new_tokens: int = 512
    eos_token_id: Optional[int] = None
    stop_strings: List[str] = field(default_factory=list)

    def should_stop(
        self,
        generated_ids: List[int],
        num_generated: int,
        tokenizer=None,
    ) -> bool:
        """Check if generation should stop."""
        if num_generated >= self.max_new_tokens:
            return True

        if self.eos_token_id is not None and generated_ids:
            if generated_ids[-1] == self.eos_token_id:
                return True

        if self.stop_strings and tokenizer is not None:
            text = tokenizer.decode(generated_ids)
            for stop_str in self.stop_strings:
                if stop_str in text:
                    return True

        return False


# =============================================================================
# Autoregressive Generator
# =============================================================================
class AutoregressiveGenerator:
    """
    Handles autoregressive token generation with all sampling strategies.

    This is a pure generation module — it does NOT own the model or KV cache.
    It receives logits from the engine and produces the next token.

    Usage
    -----
    >>> gen = AutoregressiveGenerator(temperature=0.7, top_k=50, top_p=0.9)
    >>> next_token = gen.sample(logits, generated_ids)
    """

    def __init__(
        self,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        do_sample: bool = True,
        seed: int = 42,
    ):
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.do_sample = do_sample

        # Build processor chain
        self._processors: List[Callable] = []
        self._rep_penalty = RepetitionPenaltyProcessor(repetition_penalty)
        self._temp_proc = TemperatureProcessor(temperature)

        if top_k > 0:
            self._processors.append(TopKProcessor(top_k))
        if top_p < 1.0:
            self._processors.append(TopPProcessor(top_p))

        # Seed for reproducibility
        if seed >= 0:
            torch.manual_seed(seed)

    @torch.no_grad()
    def sample(
        self,
        logits: torch.Tensor,  # (batch, vocab_size)
        input_ids: torch.Tensor,  # (batch, context_len)
        num_samples: int = 1,
    ) -> torch.Tensor:
        """
        Sample the next token(s) from logits.

        Parameters
        ----------
        logits : (batch, vocab_size)
            Raw logits from the model.
        input_ids : (batch, context_len)
            Previous token IDs (for repetition penalty).
        num_samples : int
            Number of tokens to sample (for beam search: beam_width).

        Returns
        -------
        next_tokens : (batch, num_samples) int tensor
        """
        batch_size = logits.shape[0]

        # Apply repetition penalty
        logits = self._rep_penalty(logits, input_ids)

        # Greedy decoding
        if self.temperature == 0 or not self.do_sample:
            return logits.argmax(dim=-1).unsqueeze(-1).expand(-1, num_samples)

        # Temperature scaling
        logits = self._temp_proc(logits)

        # Apply Top-K, Top-P
        for proc in self._processors:
            logits = proc(logits)

        # Convert to probabilities
        probs = F.softmax(logits, dim=-1)

        # Sample
        if num_samples == 1:
            return torch.multinomial(probs, 1)  # (batch, 1)
        else:
            # Sample multiple tokens (beam search initialization)
            tokens = []
            for _ in range(num_samples):
                tokens.append(torch.multinomial(probs, 1))
            return torch.cat(tokens, dim=-1)  # (batch, num_samples)

    @torch.no_grad()
    def beam_search(
        self,
        logits: torch.Tensor,  # (batch_size * beam_width, vocab_size)
        beam_scores: torch.Tensor,  # (batch_size, beam_width)
        input_ids: torch.Tensor,
        beam_width: int = 4,
        length_penalty: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        One step of beam search.

        Parameters
        ----------
        logits : (batch * beam, vocab_size)
            Model output logits.
        beam_scores : (batch, beam_width)
            Cumulative scores for each beam.
        beam_width : int
            Number of beams to maintain.

        Returns
        -------
        next_tokens : (batch, beam_width)
        new_beam_scores : (batch, beam_width)
        """
        batch_size = beam_scores.shape[0]
        vocab_size = logits.shape[-1]

        # Apply processors
        logits = self._temp_proc(logits)
        for proc in self._processors:
            logits = proc(logits)

        # Log-probabilities (with length penalty for later normalization)
        log_probs = F.log_softmax(logits, dim=-1)  # (batch*beam, vocab)

        # Combine with beam scores
        # beam_scores: (batch, beam_width) → (batch, 1, beam_width)
        # log_probs:    (batch, beam_width, vocab_size)
        log_probs = log_probs.view(batch_size, beam_width, vocab_size)
        cum_scores = beam_scores.unsqueeze(-1) + log_probs  # (batch, beam, vocab)

        # Select top beam_width candidates
        flat_scores = cum_scores.view(batch_size, -1)  # (batch, beam * vocab)
        top_scores, top_indices = torch.topk(flat_scores, beam_width, dim=-1)

        # Decode indices: token_id = index % vocab_size
        next_tokens = top_indices % vocab_size
        new_beam_scores = top_scores

        return next_tokens, new_beam_scores

    def get_logit_processor_chain(self) -> List[Callable]:
        """Return the ordered list of logit processors."""
        return [self._rep_penalty, self._temp_proc] + self._processors

    def __repr__(self) -> str:
        return (
            f"AutoregressiveGenerator(T={self.temperature}, "
            f"top_k={self.top_k}, top_p={self.top_p}, "
            f"sample={self.do_sample})"
        )


# =============================================================================
# Generation Metrics
# =============================================================================
@dataclass
class GenerationMetrics:
    """Metrics for one generation run."""
    prompt_tokens: int = 0
    generated_tokens: int = 0
    total_time_ms: float = 0.0
    prefill_time_ms: float = 0.0
    tokens_per_second: float = 0.0
    ttft_ms: float = 0.0  # Time to first token
    tpot_ms: float = 0.0  # Time per output token (decode)

    def summary(self) -> str:
        return (
            f"GenerationMetrics(prompt={self.prompt_tokens}, "
            f"generated={self.generated_tokens}, "
            f"TTFT={self.ttft_ms:.0f}ms, TPOT={self.tpot_ms:.1f}ms, "
            f"speed={self.tokens_per_second:.1f} tok/s)"
        )
