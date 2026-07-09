"""
=============================================================================
LoRA Utilities — inject/remove LoRA adapters for memory-efficient distillation
=============================================================================

When use_lora=True in DistillConfig, LoRA adapters are injected into the
student model's target modules. Only LoRA parameters are trained; the
base model weights remain frozen.

This enables distilling a 7B teacher into a 7B student (same architecture)
with ~1% trainable parameters, or distilling with limited GPU memory.

Usage:
    >>> from bytedance_distill.training.lora_utils import inject_lora
    >>> inject_lora(student, config)
    >>> # Only LoRA params are now trainable
"""

from __future__ import annotations

import torch
import torch.nn as nn
import math
import re
from typing import List, Dict, Optional

from ..config import DistillConfig
from ..utils.logger import get_logger

logger = get_logger(__name__)


class LoRALinear(nn.Module):
    """
    LoRA-adapted Linear layer.

    Adds a low-rank bypass:  y = Wx + (α/r) · B·A·x

    where A ∈ R^{r × in_f}, B ∈ R^{out_f × r}, r ≪ min(in_f, out_f).

    During distillation, W is frozen and only A/B are trained.
    """

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 16,
        alpha: int = 32,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # Freeze base weights
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

        # LoRA parameters
        in_f, out_f = base.in_features, base.out_features
        self.lora_A = nn.Parameter(torch.zeros(rank, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Initialize: A ~ Kaiming uniform, B ~ zeros
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = (
            self.lora_dropout(x) @ self.lora_A.T @ self.lora_B.T
        ) * self.scaling
        return base_out + lora_out

    @property
    def weight(self):
        """Compatibility: expose weight attribute for saved state dicts."""
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def extra_repr(self) -> str:
        return f"rank={self.rank}, alpha={self.alpha}"


class LoRAMergedLinear(nn.Module):
    """
    LoRA adapter shared across multiple Linear layers (e.g., Q+K+V).

    Example for attention QKV: a single A matrix maps input to shared
    low-rank space, then separate B matrices produce Q, K, V deltas.

    This is memory-efficient: only one input projection for QKV triplet.
    """

    def __init__(
        self,
        bases: List[nn.Linear],
        rank: int = 16,
        alpha: int = 32,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.bases = nn.ModuleList(bases)
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        for base in self.bases:
            base.weight.requires_grad = False
            if base.bias is not None:
                base.bias.requires_grad = False

        in_f = bases[0].in_features
        total_out = sum(b.out_features for b in bases)

        self.lora_A = nn.Parameter(torch.zeros(rank, in_f))
        self.lora_B = nn.Parameter(torch.zeros(total_out, rank))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        # Register split points for B
        self._out_splits = [b.out_features for b in bases]

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        base_outs = [base(x) for base in self.bases]
        lora_hidden = self.lora_dropout(x) @ self.lora_A.T  # (B, S, r)
        lora_full = lora_hidden @ self.lora_B.T * self.scaling  # (B, S, total_out)
        lora_splits = torch.split(lora_full, self._out_splits, dim=-1)
        return [bo + ls for bo, ls in zip(base_outs, lora_splits)]


# =============================================================================
# Injection / removal
# =============================================================================
def inject_lora(
    model: nn.Module,
    config: DistillConfig,
) -> nn.Module:
    """
    Inject LoRA adapters into the student model.

    Scans the model for Linear layers matching config.lora_target_modules
    and wraps them with LoRALinear. Original weights are frozen.

    Parameters
    ----------
    model : nn.Module
        Student model (modified in-place).
    config : DistillConfig
        Must have use_lora=True.

    Returns
    -------
    nn.Module
        Same model with LoRA injected.
    """
    if not config.use_lora:
        return model

    targets = set(config.lora_target_modules)
    injected = 0

    for full_name, module in model.named_modules():
        # Only target Linear layers whose leaf name matches
        leaf = full_name.rsplit(".", 1)[-1] if "." in full_name else full_name
        if leaf not in targets:
            continue
        if not isinstance(module, nn.Linear):
            continue

        parent = _get_parent(model, full_name)
        if parent is None:
            continue

        lora_layer = LoRALinear(
            module,
            rank=config.lora_rank,
            alpha=config.lora_alpha,
            dropout=config.lora_dropout,
        )
        setattr(parent, leaf, lora_layer)
        injected += 1

    if injected == 0:
        logger.warning(
            f"No LoRA targets found. Check lora_target_modules={config.lora_target_modules}. "
            f"Available modules: {_list_linear_names(model)}"
        )
    else:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        logger.info(
            f"LoRA injected: {injected} layers, "
            f"{trainable/total*100:.1f}% params trainable "
            f"({trainable/1e6:.2f}M / {total/1e6:.0f}M)"
        )

    return model


def merge_lora(model: nn.Module) -> nn.Module:
    """
    Merge LoRA weights back into base Linear layers.

    After merging, the model becomes a standard nn.Linear model
    (no LoRA runtime overhead), suitable for deployment.

    Formula: W_merged = W_base + (α/r) · B @ A
    """
    merged = 0
    for full_name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            with torch.no_grad():
                delta = (module.lora_B @ module.lora_A) * module.scaling
                module.base.weight.data += delta

            # Replace LoRALinear with plain Linear
            parent = _get_parent(model, full_name)
            leaf = full_name.rsplit(".", 1)[-1]
            plain = nn.Linear(
                module.base.in_features,
                module.base.out_features,
                bias=module.base.bias is not None,
            )
            plain.weight.data = module.base.weight.data.clone()
            if module.base.bias is not None:
                plain.bias.data = module.base.bias.data.clone()
            setattr(parent, leaf, plain)
            merged += 1

    logger.info(f"LoRA merged: {merged} layers")
    return model


def get_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Extract only LoRA parameters for efficient checkpointing."""
    return {
        name: param.data.clone()
        for name, param in model.named_parameters()
        if "lora_" in name
    }


# =============================================================================
# Helpers
# =============================================================================
def _get_parent(model: nn.Module, name: str) -> Optional[nn.Module]:
    parts = name.rsplit(".", 1)
    if len(parts) == 1:
        return model
    for comp in parts[0].split("."):
        model = getattr(model, comp, None)
        if model is None:
            return None
    return model


def _list_linear_names(model: nn.Module) -> List[str]:
    """List all nn.Linear leaf names for debugging."""
    names = []
    for full_name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            leaf = full_name.rsplit(".", 1)[-1] if "." in full_name else full_name
            if leaf not in names:
                names.append(leaf)
    return sorted(names)
