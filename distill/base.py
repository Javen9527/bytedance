"""
=============================================================================
Base Distiller — abstract foundation for all distillation algorithms
=============================================================================

All distillers in this package follow the same lifecycle and interface,
defined by this base class. This enables plug-and-play swapping of
distillation strategies in training loops.

Lifecycle
---------
    1. __init__(config)          — configure the distiller
    2. register_teacher(model)   — attach frozen teacher (eval, no grad)
    3. register_student(model)   — attach trainable student
    4. compute_loss(batch) → output  — core method, called each step
    5. evaluate(loader) → metrics    — measure quality on held-out set
    6. get_student() → model         — retrieve the trained student

Data Flow (per training step)
-----------------------------
    input_ids ─┬─▶ teacher (frozen) ─▶ teacher_logits / hidden / attn
               │
               └─▶ student (train)  ─▶ student_logits / hidden / attn
                                          │
                    ┌─────────────────────┘
                    ▼
              compute_loss() → DistillOutput
                    │
                    ▼
              loss.backward() → optimizer.step()

Subclassing
-----------
To add a new distillation method, subclass BaseDistiller and implement:
    - compute_loss(input_ids, attention_mask, labels) → DistillOutput

Optional overrides:
    - train_step(...)  — custom backward/optimizer logic
    - evaluate(...)    — custom evaluation metrics
"""

from __future__ import annotations

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, Optional, List
from dataclasses import dataclass, field

from .config import DistillConfig
from .utils.logger import get_logger

logger = get_logger(__name__)


# =============================================================================
# Data containers
# =============================================================================
@dataclass
class StudentInfo:
    """
    Metadata about the student model during/after distillation.

    Attributes
    ----------
    model : nn.Module
        The student model instance.
    num_params : int
        Total number of trainable parameters.
    compression_ratio : float
        teacher_params / student_params. > 1 means compression.
    architecture : str
        Detected model architecture family.
    num_layers : int
        Number of transformer layers.
    hidden_size : int
        Hidden dimension size.
    """

    model: nn.Module
    num_params: int = 0
    compression_ratio: float = 1.0
    architecture: str = "unknown"
    num_layers: int = 0
    hidden_size: int = 0

    @property
    def size_millions(self) -> float:
        """Parameter count in millions."""
        return self.num_params / 1_000_000

    def __repr__(self) -> str:
        return (
            f"StudentInfo({self.size_millions:.1f}M params, "
            f"{self.num_layers} layers, h={self.hidden_size}, "
            f"{self.compression_ratio:.1f}× compressed)"
        )


@dataclass
class DistillOutput:
    """
    Container for all outputs from one distillation forward pass.

    This bundles the raw tensors needed for loss computation, logging,
    and downstream analysis. Not all fields are populated by every method —
    check the specific distiller's documentation.

    Attributes
    ----------
    student_logits : (B, S, V) tensor or None
    teacher_logits : (B, S, V) tensor or None
    student_hidden_states : list of (B, S, D) tensors or None
    teacher_hidden_states : list of (B, S, D) tensors or None
    student_attentions : list of (B, H, S, S) tensors or None
    teacher_attentions : list of (B, H, S, S) tensors or None
    loss : scalar tensor or None
        The total loss, ready for .backward().
    loss_components : dict
        Breakdown of individual loss terms, keyed by name.
    """

    student_logits: Optional[torch.Tensor] = None
    teacher_logits: Optional[torch.Tensor] = None
    student_hidden_states: Optional[List[torch.Tensor]] = None
    teacher_hidden_states: Optional[List[torch.Tensor]] = None
    student_attentions: Optional[List[torch.Tensor]] = None
    teacher_attentions: Optional[List[torch.Tensor]] = None
    loss: Optional[torch.Tensor] = None
    loss_components: Dict[str, float] = field(default_factory=dict)

    @property
    def total_loss(self) -> float:
        """Scalar loss value (safe for logging)."""
        return self.loss.item() if self.loss is not None else float("nan")


# =============================================================================
# Base class
# =============================================================================
class BaseDistiller(ABC):
    """
    Abstract base class for all knowledge distillation methods.

    Parameters
    ----------
    config : DistillConfig
        Full distillation configuration.

    Notes
    -----
    The teacher model is always frozen (eval mode, no gradients).
    The student model is trainable.

    Subclasses MUST implement:
        - compute_loss(input_ids, attention_mask, labels) → DistillOutput
    """

    def __init__(self, config: DistillConfig):
        self.config = config.freeze() or config
        self.teacher: Optional[nn.Module] = None
        self.student: Optional[nn.Module] = None
        self.student_info: Optional[StudentInfo] = None
        self._step: int = 0
        self._device: Optional[torch.device] = None

    # ------------------------------------------------------------------
    # Model registration
    # ------------------------------------------------------------------
    def register_teacher(self, model: nn.Module):
        """
        Register and freeze the teacher model.

        The teacher is set to eval mode and all parameters are marked
        as non-trainable. Teacher weights are never updated during KD.

        Parameters
        ----------
        model : nn.Module
            Pre-trained teacher model (e.g., LLaMA-7B).
        """
        self.teacher = model
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False
        # Infer device
        try:
            self._device = next(model.parameters()).device
        except StopIteration:
            self._device = torch.device("cpu")
        logger.info(
            f"Teacher registered: {sum(p.numel() for p in model.parameters())/1e6:.0f}M params, "
            f"device={self._device}"
        )

    def register_student(self, model: nn.Module):
        """
        Register the student model for training.

        Parameters
        ----------
        model : nn.Module
            Student model. Can be:
            - A smaller pre-trained model of the same family
            - A structurally pruned version of the teacher (Minitron)
            - A fresh-from-config model (randomly initialized)
        """
        self.student = model
        self.student.train()
        self.student_info = StudentInfo(
            model=model,
            num_params=sum(p.numel() for p in model.parameters()),
        )
        self._detect_architecture(model)

        # Compute compression ratio
        teacher_params = (
            sum(p.numel() for p in self.teacher.parameters())
            if self.teacher is not None else self.student_info.num_params
        )
        self.student_info.compression_ratio = (
            teacher_params / max(self.student_info.num_params, 1)
        )

        logger.info(
            f"Student registered: {self.student_info.size_millions:.1f}M params, "
            f"ratio={self.student_info.compression_ratio:.1f}×"
        )

    def _detect_architecture(self, model: nn.Module):
        """
        Best-effort architecture detection from model structure.

        Walks the module tree to find:
            - num_layers: count of transformer blocks
            - hidden_size: from any Linear layer's in_features
        """
        info = self.student_info
        layer_count = 0
        hidden_size = 0

        for _name, module in model.named_modules():
            # Count transformer blocks (heuristic)
            if isinstance(module, nn.ModuleList) and len(module) > 4:
                # Check if first element looks like a transformer block
                first = module[0]
                if isinstance(first, nn.Module):
                    # Has attention-like submodule?
                    has_attn = any(
                        "attn" in n.lower() or "attention" in n.lower()
                        for n, _ in first.named_modules()
                    )
                    if has_attn or layer_count == 0:
                        layer_count = len(module)
            # Get hidden_size from first Linear we see
            if hidden_size == 0 and isinstance(module, nn.Linear):
                hidden_size = module.in_features

        info.num_layers = layer_count
        info.hidden_size = hidden_size

        # Try config-based detection
        cfg = getattr(model, "config", None)
        if cfg is not None:
            if hasattr(cfg, "num_hidden_layers") and layer_count == 0:
                info.num_layers = cfg.num_hidden_layers
            if hasattr(cfg, "hidden_size") and hidden_size == 0:
                info.hidden_size = cfg.hidden_size
            if hasattr(cfg, "architectures"):
                info.architecture = cfg.architectures[0] if cfg.architectures else "unknown"

    # ------------------------------------------------------------------
    # Core interface (must implement)
    # ------------------------------------------------------------------
    @abstractmethod
    def compute_loss(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> DistillOutput:
        """
        Forward pass + loss computation for one batch.

        This is the ONLY method a subclass MUST implement.

        Parameters
        ----------
        input_ids : torch.LongTensor, shape (B, S)
            Token indices.
        attention_mask : torch.LongTensor, shape (B, S) or None
            1 for real tokens, 0 for padding.
        labels : torch.LongTensor, shape (B, S) or None
            Ground-truth token labels for task loss. If None, teacher
            argmax predictions are used as pseudo-labels.

        Returns
        -------
        DistillOutput
            Must have `.loss` set (scalar tensor). Other fields optional.
        """
        ...

    # ------------------------------------------------------------------
    # Training utilities (may be overridden)
    # ------------------------------------------------------------------
    def train_step(
        self,
        input_ids: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        scaler: Optional[object] = None,  # torch.cuda.amp.GradScaler
    ) -> DistillOutput:
        """
        One complete training step: forward → backward → optimizer step.

        Supports AMP via optional GradScaler. Override this if you need
        custom backward logic (e.g., gradient clipping per loss component).

        Parameters
        ----------
        input_ids : (B, S)
        optimizer : torch.optim.Optimizer
        attention_mask : (B, S) or None
        labels : (B, S) or None
        scaler : torch.cuda.amp.GradScaler or None

        Returns
        -------
        DistillOutput
        """
        optimizer.zero_grad()

        # AMP autocast if scaler is provided (device-aware)
        if scaler is not None:
            device_type = "cuda" if torch.cuda.is_available() else "cpu"
            with torch.amp.autocast(device_type):
                output = self.compute_loss(input_ids, attention_mask, labels)
            scaler.scale(output.loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.student.parameters(), self.config.max_grad_norm
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            output = self.compute_loss(input_ids, attention_mask, labels)
            if output.loss is not None:
                output.loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.student.parameters(), self.config.max_grad_norm
                )
                optimizer.step()

        self._step += 1
        return output

    @torch.no_grad()
    def evaluate(
        self,
        eval_loader,
        max_steps: int = 100,
        device: Optional[torch.device] = None,
    ) -> Dict[str, float]:
        """
        Evaluate distillation quality on a held-out dataset.

        Computes average loss, KL divergence, and task loss over up to
        `max_steps` batches.

        Parameters
        ----------
        eval_loader : DataLoader
            Yields dicts with keys "input_ids", optional "attention_mask", "labels".
        max_steps : int
            Maximum number of evaluation batches.
        device : torch.device or None
            Device to move batches to. If None, uses teacher's device.

        Returns
        -------
        dict with keys "loss", "kl_loss", "task_loss", "perplexity"
        """
        if self.student is None:
            raise RuntimeError("No student registered for evaluation")
        device = device or self._device or torch.device("cpu")

        self.student.eval()
        total_loss = 0.0
        total_kl = 0.0
        total_task = 0.0
        count = 0

        for step, batch in enumerate(eval_loader):
            if step >= max_steps:
                break

            # Move batch to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            labels = batch.get("labels")
            if labels is not None:
                labels = labels.to(device)

            output = self.compute_loss(input_ids, attention_mask, labels)
            total_loss += output.total_loss
            total_kl += output.loss_components.get("kl_loss", 0.0)
            total_task += output.loss_components.get("task_loss", 0.0)
            count += 1

        self.student.train()

        avg_loss = total_loss / max(count, 1)
        try:
            perplexity = torch.exp(torch.tensor(avg_loss)).item()
        except Exception:
            perplexity = float("inf")

        return {
            "loss": avg_loss,
            "kl_loss": total_kl / max(count, 1),
            "task_loss": total_task / max(count, 1),
            "perplexity": perplexity,
            "num_batches": count,
        }

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------
    def get_student(self) -> nn.Module:
        """
        Return the distilled student model.

        Raises
        ------
        RuntimeError
            If no student has been registered.
        """
        if self.student is None:
            raise RuntimeError(
                "No student registered. Call register_student() or "
                "prune_teacher() (for Minitron) first."
            )
        return self.student

    @property
    def device(self) -> torch.device:
        """Inferred device from teacher parameters."""
        return self._device or torch.device("cpu")

    @property
    def global_step(self) -> int:
        """Number of train_step() calls completed."""
        return self._step

    def state_dict(self) -> dict:
        """Return trainable state for checkpointing."""
        return {
            "student": self.student.state_dict() if self.student is not None else None,
            "step": self._step,
            "config": self.config.to_dict(),
        }

    def load_state_dict(self, state: dict):
        """Restore trainable state from checkpoint."""
        if self.student is not None and state.get("student") is not None:
            self.student.load_state_dict(state["student"])
        self._step = state.get("step", 0)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"method={self.config.method}, "
            f"T={self.config.temperature}, "
            f"α={self.config.alpha}, "
            f"step={self._step})"
        )
