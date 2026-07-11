"""
=============================================================================
Speculative Decoding — Draft-then-Verify Pipeline
=============================================================================

Reference:
    Leviathan et al., "Fast Inference from Transformers via Speculative
    Decoding", ICML 2023.

    Chen et al., "Accelerating Large Language Model Decoding with
    Speculative Sampling", 2023.

Core Idea
---------
Autoregressive decoding generates one token at a time because each token
depends on all previous tokens. This is memory-bandwidth-bound on GPUs:
each forward pass reads the entire model from HBM but only produces one token.

Speculative decoding breaks this bottleneck:
    1. Use a small, fast "draft" model to generate K candidate tokens
       autoregressively (cheap, because the draft model is small).
    2. Feed all K candidates to the large "target" model in a single
       forward pass (expensive but amortized over K tokens).
    3. Verify: accept tokens that match the target model's distribution,
       reject the first mismatch (rejection sampling).

Expected speedup: ~2-3× on typical workloads, up to 4× for high-acceptance
scenarios (code generation, structured text).

Mathematical Guarantee
----------------------
With rejection sampling, the output distribution is IDENTICAL to what the
target model would produce autoregressively. This is not an approximation —
it's an exact acceleration.

Algorithm (per iteration)
-------------------------
1. Draft: draft_model.generate(K tokens) → draft_tokens[0..K-1]
2. Target forward: target_model(prompt + draft_tokens) → logits[0..K]
3. Verify (for i in 0..K):
     sample r ~ Uniform(0,1)
     if r < min(1, p_target(x_i) / p_draft(x_i)):
         accept token i
     else:
         reject token i, sample from max(0, p_target - p_draft)
         break
4. Append accepted tokens, continue
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple, Dict
from dataclasses import dataclass, field
import time


# =============================================================================
# Data Structures
# =============================================================================
@dataclass
class SpeculativeStep:
    """Result of one speculative decoding step.

    Attributes
    ----------
    draft_tokens : List[int]
        The K tokens proposed by the draft model.
    accepted_tokens : List[int]
        Subset of draft tokens accepted by the target model (length <= K).
    num_accepted : int
        Number of tokens accepted in this step.
    num_drafted : int
        Number of tokens drafted (K).
    acceptance_rate : float
        num_accepted / num_drafted for this step.
    target_time_ms : float
        Time spent in target model forward pass.
    draft_time_ms : float
        Time spent in draft model generation.
    """
    draft_tokens: List[int] = field(default_factory=list)
    accepted_tokens: List[int] = field(default_factory=list)
    num_accepted: int = 0
    num_drafted: int = 0
    acceptance_rate: float = 0.0
    target_time_ms: float = 0.0
    draft_time_ms: float = 0.0

    @property
    def wall_time_ms(self) -> float:
        return self.target_time_ms + self.draft_time_ms

    @property
    def tokens_per_second(self) -> float:
        if self.wall_time_ms <= 0:
            return 0.0
        return (self.num_accepted + 1) / (self.wall_time_ms / 1000)


@dataclass
class SpeculativeStats:
    """Cumulative statistics for speculative decoding."""
    total_drafted: int = 0
    total_accepted: int = 0
    total_steps: int = 0
    total_target_time_ms: float = 0.0
    total_draft_time_ms: float = 0.0
    total_tokens_generated: int = 0

    @property
    def avg_acceptance_rate(self) -> float:
        return self.total_accepted / max(self.total_drafted, 1)

    @property
    def avg_tokens_per_step(self) -> float:
        return (self.total_tokens_generated + self.total_steps) / max(self.total_steps, 1)

    @property
    def total_wall_time_ms(self) -> float:
        return self.total_target_time_ms + self.total_draft_time_ms

    @property
    def overall_tokens_per_second(self) -> float:
        if self.total_wall_time_ms <= 0:
            return 0.0
        return self.total_tokens_generated / (self.total_wall_time_ms / 1000)


# =============================================================================
# Speculative Decoder
# =============================================================================
class SpeculativeDecoder:
    """
    Core speculative decoding engine.

    Orchestrates the draft → verify → accept/reject loop.

    Usage
    -----
    >>> decoder = SpeculativeDecoder(target_model, draft_model, K=5)
    >>> output_ids = decoder.generate(
    ...     input_ids, max_new_tokens=256, temperature=0.7
    ... )

    Theory of Operation
    -------------------
    The key insight is that the target model processes K tokens in PARALLEL
    (one forward pass) and verifies each against the draft distribution. With
    high-quality drafts, this yields a K-fold reduction in target model calls.
    """

    def __init__(
        self,
        target_model: nn.Module,
        draft_model: nn.Module,
        num_speculative_tokens: int = 5,
        acceptance_mode: str = "relaxed",
        device: Optional[torch.device] = None,
    ):
        """
        Parameters
        ----------
        target_model : nn.Module
            The large, accurate model whose distribution we want to sample from.
        draft_model : nn.Module
            The small, fast model that proposes candidates.
        num_speculative_tokens : int
            Number of tokens to draft per step (K). Typical: 3-8.
        acceptance_mode : str
            "strict" — reject on first token where argmax differs
            "relaxed" — rejection sampling with modified distribution (matches target)
        device : torch.device or None
        """
        self.target_model = target_model
        self.draft_model = draft_model
        self.K = num_speculative_tokens
        self.acceptance_mode = acceptance_mode
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.target_model.eval()
        self.draft_model.eval()
        self.target_model.to(self.device)
        self.draft_model.to(self.device)

        self.stats = SpeculativeStats()

    # ------------------------------------------------------------------
    # Main Generation Loop
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,  # (1, prompt_len)
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: Optional[int] = None,
        log_callback=None,
    ) -> torch.Tensor:
        """
        Generate tokens using speculative decoding.

        Parameters
        ----------
        input_ids : (1, prompt_len)
            Input token IDs.
        max_new_tokens : int
            Maximum tokens to generate.
        temperature : float
            Sampling temperature. 0.0 = greedy.
        top_k : int
            Top-K filtering. 0 = disabled.
        top_p : float
            Nucleus sampling. 1.0 = disabled.
        eos_token_id : int or None
            Stop token.
        log_callback : callable or None
            Called with (step_number, stats_dict) for progress logging.

        Returns
        -------
        output_ids : (1, prompt_len + generated_len)
        """
        generated_ids = input_ids.clone()
        total_generated = 0

        while total_generated < max_new_tokens:
            # 1. Draft: generate K candidates using the draft model
            t_draft_start = time.perf_counter()
            draft_ids = self._draft(generated_ids, temperature, top_k, top_p)
            draft_time = (time.perf_counter() - t_draft_start) * 1000

            if not draft_ids:
                break

            # 2. Target: one forward pass to verify all K candidates
            t_target_start = time.perf_counter()
            accepted_ids, num_accepted = self._verify(
                generated_ids, draft_ids, temperature, top_k, top_p
            )
            target_time = (time.perf_counter() - t_target_start) * 1000

            # 3. Record results
            num_drafted = len(draft_ids)
            step = SpeculativeStep(
                draft_tokens=draft_ids,
                accepted_tokens=accepted_ids,
                num_accepted=num_accepted,
                num_drafted=num_drafted,
                acceptance_rate=num_accepted / max(num_drafted, 1),
                target_time_ms=target_time,
                draft_time_ms=draft_time,
            )

            self._update_stats(step)

            # 4. Append accepted tokens (includes correction token if rejection occurred)
            if num_accepted > 0:
                accepted_tensor = torch.tensor(
                    accepted_ids, device=generated_ids.device
                ).unsqueeze(0)
                generated_ids = torch.cat([generated_ids, accepted_tensor], dim=1)
                total_generated += num_accepted

            # Check EOS
            if eos_token_id is not None and eos_token_id in generated_ids[0, input_ids.shape[1]:]:
                break

            # Check if we should continue
            if num_accepted == 0:
                # No tokens accepted: fall back to single-step target generation
                single_token = self._target_sample(
                    generated_ids, temperature, top_k, top_p
                )
                generated_ids = torch.cat([generated_ids, single_token.unsqueeze(0)], dim=1)
                total_generated += 1
                if eos_token_id is not None and single_token.item() == eos_token_id:
                    break

            if log_callback is not None:
                log_callback(total_generated, self.stats)

        self.stats.total_tokens_generated = total_generated
        return generated_ids

    # ------------------------------------------------------------------
    # Draft Phase
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _draft(
        self,
        context_ids: torch.Tensor,  # (1, context_len)
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> List[int]:
        """Generate K candidate tokens using the draft model.

        The draft model runs autoregressively but is much smaller than the
        target, so K draft steps cost roughly the same as 1 target step.
        """
        draft_tokens = []
        current_input = context_ids.clone()

        for _ in range(self.K):
            logits = self.draft_model(input_ids=current_input).logits[:, -1, :]

            if temperature == 0:
                next_token = logits.argmax(dim=-1).item()
            else:
                logits = logits / temperature
                if top_k > 0:
                    top_k_vals, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                    logits[logits < top_k_vals[:, -1:]] = float("-inf")
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    probs_sorted = F.softmax(sorted_logits, dim=-1)
                    cum_probs = torch.cumsum(probs_sorted, dim=-1)
                    # Keep at least the first (highest probability) token
                    mask = (cum_probs > top_p) & (torch.arange(cum_probs.shape[-1], device=cum_probs.device) > 0)
                    probs_sorted[mask] = 0.0
                    probs = probs_sorted.scatter(1, sorted_indices, probs_sorted)
                else:
                    probs = F.softmax(logits, dim=-1)
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                next_token = torch.multinomial(probs, 1).item()

            draft_tokens.append(next_token)
            current_input = torch.cat([
                current_input,
                torch.tensor([[next_token]], device=current_input.device)
            ], dim=1)

        return draft_tokens

    # ------------------------------------------------------------------
    # Verify Phase (Rejection Sampling)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _verify(
        self,
        context_ids: torch.Tensor,
        draft_ids: List[int],
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> Tuple[List[int], int]:
        """
        Verify drafted tokens using the target model.

        Implements rejection sampling:
            For each position i, accept draft token i with probability:
                min(1, p_target(draft_i) / p_draft(draft_i))

        This guarantees the output distribution matches the target model
        exactly, regardless of draft model quality.
        """
        K = len(draft_ids)

        # Single target forward pass over all K positions
        input_with_draft = torch.cat([
            context_ids,
            torch.tensor([draft_ids], device=context_ids.device)
        ], dim=1)

        target_logits = self.target_model(input_ids=input_with_draft).logits
        # target_logits: (1, context_len + K, vocab_size)
        # We need the last K positions' logits
        target_logits_k = target_logits[:, -K-1:-1, :]  # (1, K, vocab_size)

        # Also need draft logits for rejection sampling
        draft_logits_k = self._get_draft_logits(context_ids, draft_ids)

        accepted = []
        for i in range(K):
            if self.acceptance_mode == "strict":
                # Strict: accept if argmax matches
                target_max = target_logits_k[0, i].argmax().item()
                if target_max == draft_ids[i]:
                    accepted.append(draft_ids[i])
                else:
                    break
            elif self.acceptance_mode == "relaxed":
                # Relaxed: rejection sampling
                t_probs = F.softmax(target_logits_k[0, i] / max(temperature, 1e-8), dim=-1)
                d_probs = F.softmax(draft_logits_k[0, i] / max(temperature, 1e-8), dim=-1)

                draft_token_id = draft_ids[i]
                p_t = t_probs[draft_token_id].item()
                p_d = d_probs[draft_token_id].item()

                # Acceptance probability
                if p_d > 0:
                    accept_prob = min(1.0, p_t / p_d)
                else:
                    accept_prob = 0.0

                if torch.rand(1).item() < accept_prob:
                    accepted.append(draft_ids[i])
                else:
                    # Rejection: sample from residual distribution
                    residual = torch.clamp(t_probs - d_probs, min=0)
                    residual = residual / residual.sum().clamp(min=1e-8)
                    correction_token = torch.multinomial(residual, 1).item()
                    # The correction token is NOT a draft acceptance;
                    # it's the single token we generate from the residual.
                    # We append it and stop verification.
                    accepted.append(correction_token)
                    break

        return accepted, len(accepted)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _get_draft_logits(
        self,
        context_ids: torch.Tensor,
        draft_ids: List[int],
    ) -> torch.Tensor:
        """Get draft model logits for each draft position."""
        all_logits = []
        current_input = context_ids.clone()
        for token in draft_ids:
            logits = self.draft_model(input_ids=current_input).logits[:, -1, :]
            all_logits.append(logits)
            current_input = torch.cat([
                current_input,
                torch.tensor([[token]], device=current_input.device)
            ], dim=1)
        return torch.stack(all_logits, dim=1)  # (1, K, vocab_size)

    @torch.no_grad()
    def _target_sample(
        self,
        context_ids: torch.Tensor,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> torch.Tensor:
        """Single-step target model sampling (fallback when speculation fails)."""
        logits = self.target_model(input_ids=context_ids).logits[:, -1, :]
        if temperature == 0:
            return logits.argmax(dim=-1)
        logits = logits / temperature
        if top_k > 0:
            tk, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
            logits[logits < tk[:, -1:]] = float("-inf")
        if top_p < 1.0:
            s_logits, s_idx = torch.sort(logits, descending=True)
            cum = torch.cumsum(F.softmax(s_logits, dim=-1), dim=-1)
            s_logits[cum > top_p] = float("-inf")
            logits = s_logits.scatter(1, s_idx, s_logits)
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, 1).squeeze(-1)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------
    def _update_stats(self, step: SpeculativeStep):
        self.stats.total_steps += 1
        self.stats.total_drafted += step.num_drafted
        self.stats.total_accepted += step.num_accepted
        self.stats.total_draft_time_ms += step.draft_time_ms
        self.stats.total_target_time_ms += step.target_time_ms
        # Tokens generated = accepted + 1 (correction if not all accepted)
        self.stats.total_tokens_generated += step.num_accepted

    def get_stats(self) -> SpeculativeStats:
        return self.stats

    def reset_stats(self):
        self.stats = SpeculativeStats()

    def summary(self) -> str:
        s = self.stats
        return (
            f"SpeculativeDecoder(K={self.K}, mode={self.acceptance_mode})\n"
            f"  Steps: {s.total_steps}, Tokens: {s.total_tokens_generated}\n"
            f"  Drafted: {s.total_drafted}, Accepted: {s.total_accepted}\n"
            f"  Avg acceptance: {s.avg_acceptance_rate:.1%}\n"
            f"  Avg tokens/step: {s.avg_tokens_per_step:.2f}\n"
            f"  Tokens/sec: {s.overall_tokens_per_second:.1f}\n"
            f"  Target time: {s.total_target_time_ms:.0f}ms\n"
            f"  Draft time: {s.total_draft_time_ms:.0f}ms"
        )

    def __repr__(self) -> str:
        return f"SpeculativeDecoder(K={self.K}, mode={self.acceptance_mode})"
