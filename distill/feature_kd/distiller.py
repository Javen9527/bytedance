"""
=============================================================================
Feature-KD Distiller — Hidden state + Attention map alignment
=============================================================================

Theory:
    Logit-KD only transfers output-level knowledge. Feature-KD additionally
    aligns intermediate representations, providing richer supervision.

    1. Hidden State KD:
       L_hidden = MSE(proj(t_hidden), s_hidden)
       The student learns to mimic the teacher's internal representations at
       corresponding layers.

    2. Attention KD:
       L_attn = KL(softmax(t_attn) || softmax(s_attn))
       The student learns where the teacher "looks" — transferring reasoning
       patterns, not just outputs.

    Layer Mapping Strategies:
       "uniform": 6→3 → match [0,2,4] or [1,3,5] (evenly spaced)
       "last":    6→3 → match last 3 layers [3,4,5]
       "first":   6→3 → match first 3 layers [0,1,2]

Key references:
    - Romero et al., "FitNets", ICLR 2015 (pioneered hidden-state KD)
    - Jiao et al., "TinyBERT", EMNLP 2020 (attention + hidden KD for BERT)
    - Wang et al., "MiniLM", NeurIPS 2020 (deeply self-attentive KD)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional, List, Tuple

from ..base import BaseDistiller, DistillOutput
from ..config import DistillConfig
from ..training.loss import (
    KLLoss, FeatureLoss, AttentionLoss, TaskLoss,
)


class FeatureKDDistiller(BaseDistiller):
    """
    Multi-level knowledge distillation with hidden state and attention alignment.

    This goes beyond logit-KD by matching the teacher's internal representations.
    Particularly useful when teacher and student have different layer counts
    (e.g., 32→24 layers for 7B→4B compression).
    """

    def __init__(self, config: DistillConfig):
        super().__init__(config)
        self.alpha = config.alpha
        self.beta = config.beta
        self.kl_loss_fn = KLLoss(temperature=config.temperature)
        self.task_loss_fn = TaskLoss()
        self.feat_loss_fn: Optional[FeatureLoss] = None
        self.attn_loss_fn: Optional[AttentionLoss] = None
        self.teacher_hidden_dim: Optional[int] = None
        self.student_hidden_dim: Optional[int] = None
        self._layer_map: Optional[List[Tuple[int, int]]] = None
        self._feat_projections: Optional[nn.ModuleList] = None

    @torch.no_grad()
    def _infer_dims(self):
        """Infer hidden dims for feature loss projection."""
        if self.student_hidden_dim is not None:
            return
        # Try to read from model config
        for model, key in [(self.teacher, "teacher"), (self.student, "student")]:
            cfg = getattr(model, "config", None)
            if cfg and hasattr(cfg, "hidden_size"):
                setattr(self, f"{key}_hidden_dim", cfg.hidden_size)
            elif cfg and hasattr(cfg, "d_model"):
                setattr(self, f"{key}_hidden_dim", cfg.d_model)

        td = self.teacher_hidden_dim or 768
        sd = self.student_hidden_dim or 768
        self.feat_loss_fn = FeatureLoss(sd, td)
        self.attn_loss_fn = AttentionLoss() if self.config.use_attention_kd else None

    def _build_layer_map(self) -> List[Tuple[int, int]]:
        """Build teacher→student layer correspondence."""
        if self._layer_map is not None:
            return self._layer_map

        t_layers = self.student_info.num_layers
        s_layers = max(1, t_layers)  # Assume same or fewer layers for student
        # Try to get actual teacher layer count
        t_config = getattr(self.teacher, "config", None)
        if t_config and hasattr(t_config, "num_hidden_layers"):
            t_layers = t_config.num_hidden_layers

        mapping = self.config.hidden_layer_mapping
        if mapping == "uniform":
            step = t_layers / s_layers
            self._layer_map = [(int(i * step), i) for i in range(s_layers)]
        elif mapping == "last":
            self._layer_map = [(t_layers - s_layers + i, i) for i in range(s_layers)]
        elif mapping == "first":
            self._layer_map = [(i, i) for i in range(s_layers)]
        else:
            self._layer_map = [(i, i) for i in range(min(t_layers, s_layers))]

        return self._layer_map

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> DistillOutput:
        if self.teacher is None or self.student is None:
            raise RuntimeError("Teacher and student must be registered")
        self._infer_dims()

        # Teacher forward with hidden states
        with torch.no_grad():
            teacher_out = self.teacher(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=self.config.use_hidden_kd,
                output_attentions=self.config.use_attention_kd,
            )
            teacher_logits = teacher_out.logits.detach()

        # Student forward with hidden states
        student_out = self.student(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=self.config.use_hidden_kd,
            output_attentions=self.config.use_attention_kd,
        )
        student_logits = student_out.logits

        loss_components = {}

        # ---- Logit KD ----
        kl_loss = self.kl_loss_fn(student_logits, teacher_logits, attention_mask)
        total = self.alpha * kl_loss
        loss_components["kl_loss"] = kl_loss.item()

        # ---- Hidden state KD ----
        if (self.config.use_hidden_kd and
            hasattr(teacher_out, "hidden_states") and
            hasattr(student_out, "hidden_states")):
            feat_loss = self._compute_hidden_loss(
                teacher_out.hidden_states,
                student_out.hidden_states,
                attention_mask,
            )
            total = total + self.beta * feat_loss
            loss_components["feature_loss"] = feat_loss.item()

        # ---- Attention KD ----
        attn_weight = self.config.gamma  # attention weight from config
        if (self.config.use_attention_kd and
            hasattr(teacher_out, "attentions") and
            hasattr(student_out, "attentions") and
            self.attn_loss_fn is not None and attn_weight > 0):
            attn_loss = self._compute_attention_loss(
                teacher_out.attentions,
                student_out.attentions,
                attention_mask,
            )
            total = total + attn_weight * attn_loss
            loss_components["attention_loss"] = attn_loss.item()

        # ---- Task loss (optional) ----
        task_weight = max(0.0, 1.0 - self.alpha - self.beta)
        if task_weight > 0 and labels is None:
            labels = teacher_logits.argmax(dim=-1)
        if task_weight > 0:
            task_loss = self.task_loss_fn(student_logits, labels, attention_mask)
            total = total + task_weight * task_loss
            loss_components["task_loss"] = task_loss.item()

        return DistillOutput(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            loss=total,
            loss_components=loss_components,
        )

    def _compute_hidden_loss(
        self,
        t_hidden: Tuple[torch.Tensor, ...],
        s_hidden: Tuple[torch.Tensor, ...],
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Align selected teacher and student hidden states."""
        layer_map = self._build_layer_map()
        loss = torch.tensor(0.0, device=s_hidden[0].device)
        count = 0

        for t_idx, s_idx in layer_map:
            if t_idx < len(t_hidden) and s_idx < len(s_hidden):
                loss = loss + self.feat_loss_fn(
                    s_hidden[s_idx], t_hidden[t_idx], attention_mask
                )
                count += 1

        return loss / max(count, 1)

    def _compute_attention_loss(
        self,
        t_attn: Tuple[torch.Tensor, ...],
        s_attn: Tuple[torch.Tensor, ...],
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Align selected teacher and student attention maps."""
        layer_map = self._build_layer_map()
        loss = torch.tensor(0.0, device=s_attn[0].device)
        count = 0

        for t_idx, s_idx in layer_map:
            if t_idx < len(t_attn) and s_idx < len(s_attn):
                loss = loss + self.attn_loss_fn(
                    s_attn[s_idx], t_attn[t_idx], attention_mask
                )
                count += 1

        return loss / max(count, 1)
