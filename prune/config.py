"""
=============================================================================
Pruning Configuration
=============================================================================

Central configuration for all pruning methods: structured (depth/width),
unstructured (SparseGPT/Wanda), and hybrid strategies.
"""

from __future__ import annotations

import json, copy
from dataclasses import dataclass, field
from typing import Optional, Literal, Union
from pathlib import Path


@dataclass
class PruneConfig:
    """Unified pruning configuration.

    Attributes
    ----------
    method : str
        "sparse_gpt", "wanda", "depth", "width", "come", "hybrid"
    sparsity : float
        Target sparsity ratio [0, 1]. 0.5 = remove 50% of weights/structures.
    structured : bool
        True = structured pruning (layers/heads/dims), False = unstructured (weights).
    depth_pruning : bool
        Enable depth (layer-level) pruning.
    target_num_layers : int or None
        Target number of transformer layers.
    width_pruning : bool
        Enable width (dimension-level) pruning.
    target_ffn_hidden_size : int or None
    target_hidden_size : int or None
    importance_metric : str
        "l2", "wanda", "bi", "angular", "ppl"
    calibration_samples : int
    calibration_sequence_length : int
    use_recovery : bool
        Apply post-pruning recovery (self-distillation).
    recovery_steps : int
    """
    method: Literal["sparse_gpt", "wanda", "depth", "width", "come", "hybrid"] = "wanda"
    sparsity: float = 0.5
    structured: bool = True
    depth_pruning: bool = False
    target_num_layers: Optional[int] = None
    width_pruning: bool = False
    target_ffn_hidden_size: Optional[int] = None
    target_hidden_size: Optional[int] = None
    importance_metric: Literal["l2", "wanda", "bi", "angular", "ppl"] = "wanda"
    calibration_samples: int = 128
    calibration_sequence_length: int = 2048
    use_recovery: bool = True
    recovery_steps: int = 1000
    seed: int = 42
    _frozen: bool = field(default=False, repr=False, init=False)

    def __post_init__(self):
        if not 0.0 <= self.sparsity <= 1.0:
            raise ValueError(f"sparsity must be in [0, 1]; got {self.sparsity}")
        if not self.structured and self.sparsity > 0.9:
            import warnings
            warnings.warn(f"sparsity={self.sparsity} may be too aggressive for unstructured pruning")

    def freeze(self) -> "PruneConfig":
        object.__setattr__(self, "_frozen", True)
        return self

    def __setattr__(self, name, value):
        if getattr(self, "_frozen", False):
            raise RuntimeError(f"Cannot modify frozen PruneConfig")
        super().__setattr__(name, value)

    def copy(self, **overrides) -> "PruneConfig":
        cfg = copy.deepcopy(self)
        object.__setattr__(cfg, "_frozen", False)
        for k, v in overrides.items():
            object.__setattr__(cfg, k, v)
        return cfg

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "PruneConfig":
        with open(path, "r") as f:
            return cls(**json.load(f))

    def to_json(self, path: Union[str, Path]):
        with open(path, "w") as f:
            json.dump({k: v for k, v in self.__dict__.items() if not k.startswith("_")}, f, indent=2)

    def summary(self) -> str:
        return (
            f"PruneConfig(method={self.method}, sparsity={self.sparsity:.0%}, "
            f"structured={self.structured}, metric={self.importance_metric})"
        )
