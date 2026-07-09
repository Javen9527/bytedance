"""
=============================================================================
Loss Functions for Knowledge Distillation
=============================================================================

Mathematical definitions and implementations of all loss terms used
across distillation methods.

Loss Catalogue
--------------
    KLLoss            — KL(p_t || p_s) with temperature scaling (Hinton 2015)
    FeatureLoss       — MSE(proj(h_t), h_s) with optional projection layer
    AttentionLoss     — KL(attn_t || attn_s) per head + per layer
    TaskLoss          — Cross-entropy with label smoothing
    CosineFeatureLoss — 1 − cos(h_s, h_t), magnitude-invariant alternative
    JSLoss            — Jensen-Shannon divergence (symmetric, bounded)
    CompositeLoss     — Weighted sum of above (main training loss)

Usage
-----
    >>> loss_fn = CompositeLoss(temperature=3.0, alpha=0.7, beta=0.3)
    >>> total, comps = loss_fn(s_logits, t_logits, s_hidden, t_hidden)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple


# =============================================================================
# KL Divergence (logit-level KD)
# =============================================================================
class KLLoss(nn.Module):
    """
    Temperature-scaled KL divergence for logit-level distillation.

    Mathematical Definition
    -----------------------
        L_KD = T² · KL( softmax(z_t / T) || softmax(z_s / T) )

        where:
            z_t, z_s = teacher and student logits, shape (B, S, V)
            T        = temperature (higher = softer distribution)
            T²       = gradient scaling compensation

    Gradient Property (key insight from Hinton 2015)
    -------------------------------------------------
    When T is large relative to logit magnitudes, the gradient of the
    KD loss with respect to student logits approaches:

        ∂L_KD / ∂z_s ≈ p_s − p_t

    This means the student gradient is simply the difference between
    its own softened distribution and the teacher's — the teacher
    provides a "target distribution" that encodes dark knowledge
    (relative probabilities of incorrect classes).

    The T² factor compensates for the 1/T² scaling introduced by the
    softmax temperature, keeping gradient magnitudes roughly constant
    across different T values.

    Parameters
    ----------
    temperature : float, default=3.0
        Softmax temperature. Typical range: 2.0–8.0 for LLMs.
    reduction : str, default="batchmean"
        "batchmean" | "sum" | "none"
    """

    def __init__(self, temperature: float = 3.0, reduction: str = "batchmean"):
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0; got {temperature}")
        self.temperature = temperature
        self.reduction = reduction

    def forward(
        self,
        student_logits: torch.Tensor,     # (B, S, V)
        teacher_logits: torch.Tensor,     # (B, S, V)
        attention_mask: Optional[torch.Tensor] = None,  # (B, S)
    ) -> torch.Tensor:
        """
        Compute the scaled KL divergence.

        Shape validation is performed to catch mismatched student/teacher
        vocabularies early.
        """
        if student_logits.shape != teacher_logits.shape:
            raise ValueError(
                f"Shape mismatch: student {student_logits.shape} vs "
                f"teacher {teacher_logits.shape}"
            )

        T = self.temperature

        # Softened distributions
        s_log_probs = F.log_softmax(student_logits / T, dim=-1)
        t_probs = F.softmax(teacher_logits / T, dim=-1)

        # Per-token KL divergence
        # F.kl_div(input=log_probs, target=probs) computes:
        #   target * (log(target) − input) = KL(target || exp(input))
        # With input=log(p_s), target=p_t → KL(p_t || p_s) ✓
        kl = F.kl_div(s_log_probs, t_probs, reduction="none").sum(dim=-1)  # (B, S)

        # Masked reduction
        if attention_mask is not None:
            if attention_mask.shape != kl.shape:
                raise ValueError(
                    f"attention_mask shape {attention_mask.shape} != "
                    f"KL shape {kl.shape}"
                )
            kl = kl * attention_mask.float()
            loss = kl.sum() / attention_mask.sum().clamp(min=1)
        elif self.reduction == "batchmean":
            loss = kl.sum() / kl.shape[0]
        elif self.reduction == "sum":
            loss = kl.sum()
        else:
            loss = kl  # (B, S) — per-token losses

        # T² gradient scaling
        return loss * (T ** 2)


# =============================================================================
# Feature alignment (hidden-state KD)
# =============================================================================
class FeatureLoss(nn.Module):
    """
    Hidden-state alignment via mean squared error.

    Mathematical Definition
    -----------------------
        L_feat = (1 / |S|) · Σ_{i∈S} MSE( h_s^i,  proj(h_t^i) )

    where:
        h_t^i ∈ R^{d_t}  = teacher hidden state at aligned layer i
        h_s^i ∈ R^{d_s}  = student hidden state at aligned layer i
        proj: R^{d_t} → R^{d_s}  = learnable linear projection (if dims differ)
        S = set of aligned layer pairs

    Why a Projection Layer?
    -----------------------
    When teacher and student have different hidden dimensions (e.g.,
    4096 vs 3072), a learnable linear projection maps teacher states
    into the student's space. This projection is learned jointly with
    the student during KD training.

    Parameters
    ----------
    student_dim : int
        Hidden dimension of the student model.
    teacher_dim : int
        Hidden dimension of the teacher model.
    use_projection : bool, default=True
        If True and dims differ, learn a linear projection.
    """

    def __init__(self, student_dim: int, teacher_dim: int, use_projection: bool = True):
        super().__init__()
        self.student_dim = student_dim
        self.teacher_dim = teacher_dim
        if not use_projection and student_dim != teacher_dim:
            raise ValueError(
                f"Cannot align hidden states with mismatched dimensions "
                f"(student={student_dim}, teacher={teacher_dim}) without projection. "
                f"Set use_projection=True or use identical dimensions."
            )
        self._needs_proj = use_projection and (student_dim != teacher_dim)
        if self._needs_proj:
            self.proj = nn.Linear(teacher_dim, student_dim, bias=False)
        else:
            self.proj = nn.Identity()

    def forward(
        self,
        student_hidden: torch.Tensor,     # (B, S, d_s)
        teacher_hidden: torch.Tensor,     # (B, S, d_t)
        attention_mask: Optional[torch.Tensor] = None,  # (B, S)
    ) -> torch.Tensor:
        """Compute per-token MSE between projected teacher and student states."""
        t_proj = self.proj(teacher_hidden)                            # (B, S, d_s)
        mse = ((student_hidden - t_proj) ** 2).mean(dim=-1)           # (B, S)

        if attention_mask is not None:
            mse = mse * attention_mask.float()
            return mse.sum() / attention_mask.sum().clamp(min=1)
        return mse.mean()


# =============================================================================
# Attention alignment
# =============================================================================
class AttentionLoss(nn.Module):
    """
    Attention-map alignment via KL divergence.

    Mathematical Definition
    -----------------------
        L_attn = (1 / |L|) · Σ_l  (1 / H) · Σ_h  KL( attn_t^{l,h} || attn_s^{l,h} )

    where:
        attn^{l,h} ∈ R^{S×S} = row-normalized attention weights
        for layer l and head h

    The attention map reveals WHERE the model looks when generating each
    token — transferring this knowledge helps the student internalize the
    teacher's reasoning patterns.

    Parameters
    ----------
    clamp_min : float, default=-100
        Minimum log-probability value to clamp to (prevents log(0)).
    """

    def __init__(self, clamp_min: float = -100.0):
        super().__init__()
        self.clamp_min = clamp_min

    def forward(
        self,
        student_attn,    # (B, H, S, S) or list of such tensors
        teacher_attn,    # (B, H, S, S) or list of such tensors
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Align attention maps. Accepts single tensor or list of per-layer tensors."""
        if isinstance(student_attn, (list, tuple)):
            n = len(student_attn)
            if n == 0:
                return torch.tensor(0.0)
            return sum(
                self._single_layer(s, t, attention_mask)
                for s, t in zip(student_attn, teacher_attn)
            ) / n
        return self._single_layer(student_attn, teacher_attn, attention_mask)

    def _single_layer(
        self,
        s_attn: torch.Tensor,      # (B, H, S, S)
        t_attn: torch.Tensor,      # (B, H, S, S)
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """KL divergence for one layer's attention maps."""
        if s_attn.shape != t_attn.shape:
            raise ValueError(
                f"Attention shape mismatch: student {s_attn.shape} vs "
                f"teacher {t_attn.shape}. Ensure both models use the same "
                f"sequence length and number of heads."
            )

        s_log = F.log_softmax(s_attn, dim=-1).clamp(min=self.clamp_min)
        t_prob = F.softmax(t_attn, dim=-1)
        kl = F.kl_div(s_log, t_prob, reduction="none").sum(dim=-1)  # (B, H, S)

        if mask is not None:
            mask_exp = mask.unsqueeze(1).float()  # (B, 1, S)
            kl = kl * mask_exp
            return kl.sum() / mask_exp.sum().clamp(min=1)
        return kl.mean()


# =============================================================================
# Task / ground-truth loss
# =============================================================================
class TaskLoss(nn.Module):
    """
    Standard autoregressive cross-entropy loss.

    Mathematical Definition
    -----------------------
        L_task = −(1 / |T|) · Σ_{t∈T}  log p_s(y_t | x_{<t})

    where T is the set of non-padding target positions.
    Implements the standard shift-by-one for causal LMs:
        logits[:, :-1, :] predicts labels[:, 1:]
    """

    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.label_smoothing = label_smoothing

    def forward(
        self,
        student_logits: torch.Tensor,     # (B, S, V)
        labels: torch.Tensor,             # (B, S)
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute autoregressive cross-entropy."""
        # Shift: predict token t from positions [0, t-1]
        shift_logits = student_logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
            label_smoothing=self.label_smoothing,
        ).view(shift_labels.shape)

        if attention_mask is not None:
            mask = attention_mask[..., 1:].contiguous().float()
            loss = loss * mask
            return loss.sum() / mask.sum().clamp(min=1)
        return loss.mean()


# =============================================================================
# Jensen-Shannon divergence (used in SODA contrastive)
# =============================================================================
class JSLoss(nn.Module):
    """
    Jensen-Shannon divergence — symmetric, bounded alternative to KL.

    Mathematical Definition
    -----------------------
        JS(p || q) = 0.5·KL(p || m) + 0.5·KL(q || m)
        where m = 0.5·(p + q)

    Properties:
        - Symmetric: JS(p||q) = JS(q||p)
        - Bounded:   0 ≤ JS ≤ log(2) (in natural log)
        - Smooth:    avoids KL's infinite-gradient regions

    Used in SODA for contrastive separation of correct vs error patterns.
    """

    def forward(
        self,
        student_logits: torch.Tensor,   # (B, S, V)
        teacher_logits: torch.Tensor,   # (B, S, V)
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        s_probs = F.softmax(student_logits, dim=-1).clamp(min=1e-8)
        t_probs = F.softmax(teacher_logits, dim=-1).clamp(min=1e-8)
        m = 0.5 * (s_probs + t_probs)
        log_m = m.log()

        js = 0.5 * (
            F.kl_div(log_m, s_probs, reduction="none").sum(dim=-1) +
            F.kl_div(log_m, t_probs, reduction="none").sum(dim=-1)
        )  # (B, S)

        if attention_mask is not None:
            js = js * attention_mask.float()
            return js.sum() / attention_mask.sum().clamp(min=1)
        return js.mean()


# =============================================================================
# Cosine feature loss (magnitude-invariant)
# =============================================================================
class CosineFeatureLoss(nn.Module):
    """
    Cosine-similarity-based feature alignment.

    Mathematical Definition
    -----------------------
        L_cos = 1 − cos(h_s, h_t)
              = 1 − (h_s · h_t) / (||h_s|| · ||h_t||)

    Advantages over MSE:
        - Invariant to magnitude: teacher magnitude fluctuations don't
          penalize the student.
        - Bounded: loss ∈ [0, 2], stable gradients.
        - Common in representation learning (SimCLR, BYOL).

    Recommended when teacher and student have substantially different
    activation magnitudes (e.g., after pruning).
    """

    def forward(
        self,
        student_hidden: torch.Tensor,     # (B, S, D)
        teacher_hidden: torch.Tensor,     # (B, S, D)
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        s = F.normalize(student_hidden, dim=-1)
        t = F.normalize(teacher_hidden, dim=-1)
        cos = (s * t).sum(dim=-1)          # (B, S)
        loss = 1.0 - cos

        if attention_mask is not None:
            loss = loss * attention_mask.float()
            return loss.sum() / attention_mask.sum().clamp(min=1)
        return loss.mean()


# =============================================================================
# Composite loss (weighted sum)
# =============================================================================
class CompositeLoss(nn.Module):
    """
    Weighted composite distillation loss.

    Mathematical Definition
    -----------------------
        L_total = α·L_KD + β·L_feat + γ·L_attn + δ·L_task

        where δ = max(0, 1 − α − β − γ)  (auto-balanced if not specified)

    All sub-losses are optional — only the ones with valid inputs and
    positive weights are computed.

    Parameters
    ----------
    temperature : float
        Softmax temperature for KL divergence.
    alpha : float
        KD loss weight ∈ [0, 1].
    beta : float
        Feature loss weight ∈ [0, 1].
    gamma : float
        Attention loss weight ∈ [0, 1].
    delta : float or None
        Task loss weight. If None, auto-computed as 1−α−β−γ.
    use_feature_loss : bool
        Whether to instantiate the feature loss module.
    use_attention_loss : bool
        Whether to instantiate the attention loss module.
    student_dim : int or None
        Required if use_feature_loss=True.
    teacher_dim : int or None
        Required if use_feature_loss=True.
    """

    def __init__(
        self,
        temperature: float = 3.0,
        alpha: float = 0.7,
        beta: float = 0.3,
        gamma: float = 0.0,
        delta: Optional[float] = None,
        use_feature_loss: bool = False,
        use_attention_loss: bool = False,
        student_dim: Optional[int] = None,
        teacher_dim: Optional[int] = None,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta if delta is not None else max(0.0, 1.0 - alpha - beta - gamma)

        self.kl_loss = KLLoss(temperature)

        self.feat_loss = None
        if use_feature_loss:
            sd = student_dim or 768
            td = teacher_dim or sd
            self.feat_loss = FeatureLoss(sd, td, use_projection=(sd != td))

        self.attn_loss = AttentionLoss() if use_attention_loss else None
        self.task_loss = TaskLoss() if self.delta > 0 else None

    def forward(
        self,
        student_logits: Optional[torch.Tensor] = None,
        teacher_logits: Optional[torch.Tensor] = None,
        student_hidden: Optional[torch.Tensor] = None,
        teacher_hidden: Optional[torch.Tensor] = None,
        student_attn: Optional[torch.Tensor] = None,
        teacher_attn: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute the composite distillation loss.

        Any component with a zero weight or missing input is skipped.

        Returns
        -------
        total_loss : torch.Tensor, scalar
            Weighted sum of all active loss components.
        components : Dict[str, float]
            Individual loss values (for logging).
        """
        # Determine device from available tensors
        device = None
        for t in [student_logits, student_hidden, student_attn]:
            if t is not None:
                device = t.device
                break
        if device is None:
            raise ValueError("At least one tensor input must be provided")

        total = torch.tensor(0.0, device=device)
        components: Dict[str, float] = {}

        # KL divergence
        if (self.alpha > 0 and
            student_logits is not None and
            teacher_logits is not None):
            kl = self.kl_loss(student_logits, teacher_logits, attention_mask)
            total = total + self.alpha * kl
            components["kl_loss"] = kl.item()

        # Feature alignment
        if (self.beta > 0 and
            self.feat_loss is not None and
            student_hidden is not None and
            teacher_hidden is not None):
            feat = self.feat_loss(student_hidden, teacher_hidden, attention_mask)
            total = total + self.beta * feat
            components["feature_loss"] = feat.item()

        # Attention alignment
        if (self.gamma > 0 and
            self.attn_loss is not None and
            student_attn is not None and
            teacher_attn is not None):
            attn = self.attn_loss(student_attn, teacher_attn, attention_mask)
            total = total + self.gamma * attn
            components["attention_loss"] = attn.item()

        # Task loss
        if (self.delta > 0 and
            self.task_loss is not None and
            student_logits is not None and
            labels is not None):
            task = self.task_loss(student_logits, labels, attention_mask)
            total = total + self.delta * task
            components["task_loss"] = task.item()

        return total, components
