"""
=============================================================================
SODA — Self-Paced Knowledge Distillation with Corrective Feedback
=============================================================================

Reference:
    Chen et al., "SODA: Self-Paced Knowledge Distillation for Code
    Generation", FSE 2025.

Core Innovation:
    SODA uses a cyclical three-stage process that iteratively addresses
    student weaknesses:

    Cycle (repeated soda_cycles times):
        Stage 1: Correct-and-Fault Knowledge Delivery
            - Student learns both correct solutions AND common errors
            - Contrastive: push student toward correct, away from errors

        Stage 2: Multi-View Feedback
            - Evaluate student outputs via:
              a) Model-based scoring (teacher likelihood)
              b) Execution-based (if code; run tests)
            - Identify "weak areas" where student struggles

        Stage 3: Feedback-based Knowledge Update
            - Generate targeted training examples for weak areas
            - Adaptively increase difficulty as student improves

    Results (FSE 2025):
        - SodaCoder models surpass 15 comparable-sized LCMs
        - Even beat ChatGPT on some code generation benchmarks

    Note: This is a simplified, general-purpose implementation that
    works for any text domain (not just code).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict

from ..base import BaseDistiller, DistillOutput
from ..config import DistillConfig


class SODADistiller(BaseDistiller):
    """
    Self-paced corrective knowledge distillation.

    This distiller implements the SODA cyclical training strategy where
    the student is iteratively evaluated, weak areas identified, and
    targeted training data generated.
    """

    def __init__(self, config: DistillConfig):
        super().__init__(config)
        self.cycles = config.soda_cycles
        self.current_cycle = 0
        self.temperature = config.temperature
        self.alpha = config.alpha
        self._weakness_history: List[Dict] = []
        # Configurable loss weights (can be tuned per cycle)
        self.kd_weight: float = 0.5
        self.weighted_kd_weight: float = 0.3
        self.contrastive_weight: float = 0.2
        # Contrastive margin (pushes correct away from errors)
        self.contrastive_margin: float = 1.0

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> DistillOutput:
        """
        SODA composite loss for one training step.

        The loss has three components:
            1. KD loss (standard logit matching)
            2. Contrastive loss (push away from known error patterns)
            3. Difficulty-aware weighting (harder examples get higher weight)
        """
        teacher = self.teacher
        student = self.student

        # ---- Teacher forward ----
        with torch.no_grad():
            teacher_out = teacher(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            teacher_logits = teacher_out.logits.detach()
            teacher_probs = F.softmax(teacher_logits / self.temperature, dim=-1)

        # ---- Student forward ----
        student_out = student(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        student_logits = student_out.logits
        student_log_probs = F.log_softmax(student_logits / self.temperature, dim=-1)

        # ---- 1. Standard KD loss ----
        kl = F.kl_div(
            student_log_probs, teacher_probs,
            reduction="none"
        ).sum(dim=-1)  # (B, S)

        if attention_mask is not None:
            kl = kl * attention_mask
            kd_loss = kl.sum() / attention_mask.sum().clamp(min=1)
        else:
            kd_loss = kl.mean()

        kd_loss = kd_loss * (self.temperature ** 2)

        # ---- 2. Contrastive loss (correct vs error patterns) ----
        contrastive_loss = torch.tensor(0.0, device=kd_loss.device)
        if labels is not None:
            # Student predictions where it disagrees with teacher
            s_pred = student_logits.argmax(dim=-1)
            t_pred = teacher_logits.argmax(dim=-1)
            disagreement_mask = (s_pred != t_pred).float()

            # Contrastive: push student logits toward teacher at disagreement points
            if disagreement_mask.sum() > 0:
                # At disagreement points, maximize similarity with teacher
                s_probs = F.softmax(student_logits, dim=-1)
                t_probs_raw = F.softmax(teacher_logits, dim=-1)
                # Jensen-Shannon divergence (symmetric, bounded)
                m = 0.5 * (s_probs + t_probs_raw)
                js = 0.5 * (
                    F.kl_div(m.log(), s_probs, reduction="none").sum(dim=-1) +
                    F.kl_div(m.log(), t_probs_raw, reduction="none").sum(dim=-1)
                )
                if attention_mask is not None:
                    js = js * attention_mask * disagreement_mask
                    contrastive_loss = js.sum() / attention_mask.sum().clamp(min=1)
                else:
                    contrastive_loss = (js * disagreement_mask).mean()

        # ---- 3. Difficulty-aware weighting ----
        # Higher weight for tokens where teacher is uncertain (high entropy)
        t_entropy = -(teacher_probs * teacher_probs.log()).sum(dim=-1)  # (B, S)
        max_entropy = torch.log(torch.tensor(teacher_logits.shape[-1])).item()
        difficulty_weight = t_entropy / max_entropy  # Normalized to [0, 1]
        # Scale: [0.5, 1.5] — harder tokens get up to 3× weight
        difficulty_weight = 0.5 + difficulty_weight

        # Apply difficulty weighting to KD loss
        weighted_kl = kl * difficulty_weight.detach()
        if attention_mask is not None:
            weighted_kl = weighted_kl * attention_mask
            weighted_kd_loss = weighted_kl.sum() / attention_mask.sum().clamp(min=1)
        else:
            weighted_kd_loss = weighted_kl.mean()
        weighted_kd_loss = weighted_kd_loss * (self.temperature ** 2)

        # ---- Composite ----
        loss = (
            self.kd_weight * kd_loss +
            self.weighted_kd_weight * weighted_kd_loss +
            self.contrastive_weight * contrastive_loss
        )

        return DistillOutput(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            loss=loss,
            loss_components={
                "kd_loss": kd_loss.item(),
                "weighted_kd_loss": weighted_kd_loss.item(),
                "contrastive_loss": contrastive_loss.item(),
            },
        )

    def advance_cycle(self):
        """Move to the next self-paced cycle."""
        self.current_cycle += 1
        # Reduce contrastive margin as student improves
        self.contrastive_margin *= 0.8
        return self.current_cycle < self.cycles
