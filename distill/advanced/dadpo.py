"""
=============================================================================
daDPO — Distribution-Aware Direct Preference Optimization Distillation
=============================================================================

Reference:
    Zhang et al., "daDPO: Distribution-Aware DPO for Distilling
    Conversational Abilities", ACL 2025 Findings.

Core Innovation:
    Traditional KD uses only the teacher's argmax response. daDPO goes
    further by incorporating the teacher's FULL PROBABILITY DISTRIBUTION
    into the DPO training objective, providing richer supervision.

    Standard DPO:
        L = −log σ( β·(log p_s(y_w|x) − log p_s(y_l|x))
                        −β·(log p_t(y_w|x) − log p_t(y_l|x)) )

    daDPO adds distribution-aware term:
        L_daDPO = L_DPO + γ · KL(p_t(·|x) || p_s(·|x))

    Key results (ACL 2025):
        - 20% pruned Vicuna1.5-7B: only −7.3% preference rate vs teacher
        - Qwen2.5-1.5B can occasionally OUTPERFORM its 7B teacher (14% win rate)
        - Theoretical guarantees unifying preference optimization and KD

Usage:
    Best suited for instruction-tuned / chat models where preference
    alignment matters as much as accuracy.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from ..base import BaseDistiller, DistillOutput
from ..config import DistillConfig
from ..training.loss import KLLoss


class daDPODistiller(BaseDistiller):
    """
    Distribution-Aware DPO distillation.

    Combines:
        1. DPO preference loss (chosen vs rejected responses)
        2. Distribution-level KL divergence (full softmax, not just argmax)

    Note: This requires preference pairs (chosen, rejected) in the data.
    For standard text-only KD, use LogitKDDistiller instead.
    """

    def __init__(self, config: DistillConfig):
        super().__init__(config)
        self.beta = config.dpo_beta
        self.gamma = 0.1  # distribution-aware weight
        self.temperature = config.temperature
        self.logit_kl = KLLoss(temperature=config.temperature)

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        chosen_ids: Optional[torch.Tensor] = None,
        rejected_ids: Optional[torch.Tensor] = None,
    ) -> DistillOutput:
        """
        Compute daDPO loss.

        Parameters
        ----------
        input_ids : prompt tokens (B, S_prompt)
        chosen_ids : chosen response (B, S_chosen)
        rejected_ids : rejected response (B, S_rejected)
        """
        if chosen_ids is None or rejected_ids is None:
            # Fall back to standard KD if no preference pairs
            from ..logit_kd.distiller import LogitKDDistiller
            fallback = LogitKDDistiller(self.config)
            fallback.teacher = self.teacher
            fallback.student = self.student
            return fallback.compute_loss(input_ids, attention_mask, labels)

        teacher = self.teacher
        student = self.student

        # ---- Get log-probabilities for chosen and rejected ----
        with torch.no_grad():
            t_chosen_logps = self._sequence_logp(teacher, input_ids, chosen_ids)
            t_rejected_logps = self._sequence_logp(teacher, input_ids, rejected_ids)

        s_chosen_logps = self._sequence_logp(student, input_ids, chosen_ids)
        s_rejected_logps = self._sequence_logp(student, input_ids, rejected_ids)

        # ---- DPO loss ----
        reward_chosen = self.beta * (s_chosen_logps - t_chosen_logps)
        reward_rejected = self.beta * (s_rejected_logps - t_rejected_logps)
        dpo_loss = -F.logsigmoid(reward_chosen - reward_rejected).mean()

        # ---- Distribution-aware term ----
        # KL between teacher and student full output distributions
        with torch.no_grad():
            t_out = teacher(input_ids=input_ids, attention_mask=attention_mask)
        s_out = student(input_ids=input_ids, attention_mask=attention_mask)

        da_loss = self.logit_kl(s_out.logits, t_out.logits.detach(), attention_mask)

        # ---- Composite ----
        loss = dpo_loss + self.gamma * da_loss

        return DistillOutput(
            student_logits=s_out.logits,
            teacher_logits=t_out.logits,
            loss=loss,
            loss_components={
                "dpo_loss": dpo_loss.item(),
                "distribution_loss": da_loss.item(),
            },
        )

    def _sequence_logp(
        self,
        model: nn.Module,
        prompt_ids: torch.Tensor,
        response_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute log-probability of response given prompt.

        For a sequence [p_0, ..., p_{P-1}, r_0, ..., r_{R-1}]:
        - Position P-1 (last prompt token) predicts r_0 (first response token)
        - Position P predicts r_1, etc.
        So we take logits[:, P-1 : P+R-1, :] to get the predictions for all R response tokens.
        """
        full_ids = torch.cat([prompt_ids, response_ids], dim=1)
        out = model(input_ids=full_ids)
        logits = out.logits  # (B, S, V)

        P = prompt_ids.shape[1]
        R = response_ids.shape[1]

        # logits at positions [P-1, P, ..., P+R-2] predict response tokens [0, 1, ..., R-1]
        if logits.shape[1] < P + R:
            raise ValueError(
                f"Sequence too long: logits length {logits.shape[1]} < "
                f"prompt {P} + response {R}"
            )
        shift_logits = logits[:, P-1 : P+R-1, :].contiguous()
        shift_labels = response_ids

        log_probs = F.log_softmax(shift_logits, dim=-1)
        token_logps = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)

        # Sum over response tokens
        return token_logps.sum(dim=-1)
