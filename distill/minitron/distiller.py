"""
=============================================================================
Minitron Distiller — Pruning → KD recovery pipeline
=============================================================================

The Minitron pipeline (NVIDIA NeurIPS 2024/2025):
    1. Prune teacher model → smaller "student initialization"
    2. Distill: train pruned model with teacher logit supervision
    3. Recovery: only 2-3% of original training tokens needed

This distiller wraps the pruning + KD steps into a unified interface.
Key insight: self-distillation (teacher = original, student = pruned) is
data-efficient because the student starts from a good initialization.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional, Tuple

from ..base import BaseDistiller, DistillOutput, StudentInfo
from ..config import DistillConfig
from ..logit_kd.distiller import LogitKDDistiller
from ..training.loss import KLLoss, TaskLoss
from .pruner import MinitronPruner, PruningPlan
from ..utils.logger import get_logger

logger = get_logger(__name__)


class MinitronDistiller(LogitKDDistiller):
    """
    Minitron-style distillation: prune → self-distill → recover.

    This extends LogitKDDistiller with a pruning step that creates the
    student from the teacher via structured pruning, then applies
    logit-level KD for recovery.

    The key advantage over standalone KD is that the student starts from
    a pruned version of the teacher (good initialization), requiring far
    less training data for recovery.

    Pipeline:
        Teacher (7B) → [Depth Prune] → [Width Prune] → Student Init (~4B)
        Student Init → [KD: match teacher logits] → Recovered Student
    """

    def __init__(self, config: DistillConfig):
        super().__init__(config)
        self.pruner: Optional[MinitronPruner] = None
        self.plan: Optional[PruningPlan] = None
        self._pruned = False

    def prune_teacher(
        self,
        calibration_loader=None,
    ) -> nn.Module:
        """
        Create a student model by pruning the teacher.

        Parameters
        ----------
        calibration_loader : optional
            Data for importance scoring (recommended for best results).

        Returns
        -------
        student : nn.Module
            Structurally pruned version of the teacher.
        """
        if self.teacher is None:
            raise RuntimeError("Teacher must be registered before pruning")

        prune_cfg = self.config.prune_config
        if prune_cfg is None:
            raise RuntimeError("PruningConfig is required for Minitron")

        self.pruner = MinitronPruner(prune_cfg)
        student, self.plan = self.pruner.prune(self.teacher, calibration_loader)
        self.register_student(student)
        self._pruned = True

        # Log plan details
        logger.info(f"Minitron pruning plan:")
        logger.info(f"  Layers: {self.plan.num_layers_before}→{self.plan.num_layers_after}")
        if prune_cfg.target_ffn_hidden_size:
            logger.info(f"  FFN dim: reduced to {prune_cfg.target_ffn_hidden_size}")
        logger.info(f"  Compression: {self.plan.compression_ratio:.1f}×")

        # Update student info
        self.student_info.compression_ratio = self.plan.compression_ratio
        self.student_info.num_layers = self.plan.num_layers_after

        return student

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> DistillOutput:
        """
        Minitron KD loss.

        During recovery training, we use:
            L = α · KL(p_t || p_s) + (1−α) · CE(student, labels)

        The teacher is the ORIGINAL unpruned model, providing full-quality
        supervision. The student is the pruned model being recovered.

        The key difference from standard LogitKD is that the student starts
        from the pruned teacher weights (not random), enabling rapid recovery
        with only ~2-3% of original training data.
        """
        return super().compute_loss(input_ids, attention_mask, labels)

    def get_compression_summary(self) -> str:
        """Human-readable compression summary."""
        if self.plan is None:
            return "Not yet pruned"
        return (
            f"Minitron: {self.plan.params_before/1e6:.0f}M → "
            f"{self.plan.params_after/1e6:.0f}M params "
            f"({self.plan.compression_ratio:.1f}×)\n"
            f"  Layers: {self.plan.num_layers_before}→{self.plan.num_layers_after}, "
            f"FFN: {self.plan.ffn_reduction_ratio:.0%} kept, "
            f"Hidden: {self.plan.hidden_reduction_ratio:.0%} kept"
        )
