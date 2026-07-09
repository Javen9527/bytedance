"""
=============================================================================
Logit-KD Distiller — Hinton-style soft-label distillation
=============================================================================

Theory:
    L = α·T²·KL(softmax(z_t/T) || softmax(z_s/T)) + (1−α)·CE(student, labels)

    - T (temperature): controls softness of teacher distribution
      - T=1: standard softmax
      - T→∞: uniform distribution
      - T=3-5: sweet spot for LLMs (exposes dark knowledge in tail probs)
    - α: balances imitation (KD) vs. ground truth (CE)
      - α=1: pure KD (no labels needed — ideal for data-limited settings)
      - α=0: pure supervised fine-tuning
      - α=0.5-0.9: typical for LLM distillation
    - T² scaling: compensates for gradient magnitude reduction at high T

Reference:
    Hinton et al., "Distilling the Knowledge in a Neural Network", 2015.
    Sanh et al., "DistilBERT", NeurIPS 2019 (applied to transformers).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from ..base import BaseDistiller, DistillOutput
from ..config import DistillConfig
from ..training.loss import KLLoss, TaskLoss


class LogitKDDistiller(BaseDistiller):
    """
    Standard logit-level knowledge distillation.

    This is the simplest and most widely-used KD method. The student model
    is trained to match the teacher's softened output distribution while
    optionally also learning from ground-truth labels.

    Works with:
        - Same-architecture students (just smaller)
        - Cross-architecture students (LLaMA → GPT, etc.)
        - Domain-specific distillation from general teacher
    """

    def __init__(self, config: DistillConfig):
        super().__init__(config)
        self.kl_loss_fn = KLLoss(temperature=config.temperature)
        self.task_loss_fn = TaskLoss()
        self.alpha = config.alpha

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> DistillOutput:
        if self.teacher is None or self.student is None:
            raise RuntimeError("Teacher and student must be registered")

        # Teacher forward (no grad)
        with torch.no_grad():
            teacher_out = self.teacher(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            teacher_logits = teacher_out.logits.detach()

        # Student forward
        student_out = self.student(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        student_logits = student_out.logits

        # KD loss
        kl_loss = self.kl_loss_fn(student_logits, teacher_logits, attention_mask)

        # Task loss (optional — use teacher predictions as labels if none provided)
        task_loss = torch.tensor(0.0, device=student_logits.device)
        if labels is None:
            # Use teacher argmax as pseudo-labels
            labels = teacher_logits.argmax(dim=-1)

        # Only compute task loss on non-padding tokens
        task_loss = self.task_loss_fn(student_logits, labels, attention_mask)

        # Composite
        loss = self.alpha * kl_loss + (1 - self.alpha) * task_loss

        return DistillOutput(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            loss=loss,
            loss_components={
                "kl_loss": kl_loss.item(),
                "task_loss": task_loss.item(),
                "total_loss": loss.item(),
            },
        )

    # ------------------------------------------------------------------
    # Top-k accuracy tracking (common quality metric)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def compute_agreement(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        k: int = 1,
    ) -> Dict[str, float]:
        """Compute top-k agreement between teacher and student."""
        self.student.eval()

        teacher_out = self.teacher(input_ids=input_ids, attention_mask=attention_mask)
        student_out = self.student(input_ids=input_ids, attention_mask=attention_mask)

        t_topk = teacher_out.logits.topk(k, dim=-1).indices
        s_topk = student_out.logits.topk(k, dim=-1).indices

        # Check if student's top-1 prediction is in teacher's top-k
        s_top1 = s_topk[..., :1]                           # (B, S, 1)
        # Expand student top-1 to compare against all k teacher top-k entries
        agreement = (s_top1 == t_topk).any(dim=-1).float()  # (B, S)

        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1)
            agreement = (agreement * mask).sum() / mask.sum().clamp(min=1)
        else:
            agreement = agreement.mean()

        self.student.train()
        return {f"top{k}_agreement": agreement.item()}
