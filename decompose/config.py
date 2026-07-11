"""
=============================================================================
Low-Rank Decomposition Configuration
=============================================================================
"""

from __future__ import annotations

import json, copy
from dataclasses import dataclass, field
from typing import Optional, Literal, Union
from pathlib import Path


@dataclass
class DecomposeConfig:
    """Configuration for low-rank decomposition.

    Attributes
    ----------
    method : str
        "svd" — Singular Value Decomposition
        "tucker" — Tucker tensor decomposition
    target_rank_ratio : float
        Fraction of original rank to retain [0, 1]. 0.3 = 70% compression.
    per_layer_rank : bool
        Compute optimal rank per-layer (adaptive) vs uniform ratio.
    calibration_samples : int
    use_fisher : bool
        Weight SVD by Fisher information for better accuracy.
    """
    method: Literal["svd", "tucker"] = "svd"
    target_rank_ratio: float = 0.5
    per_layer_rank: bool = True
    calibration_samples: int = 128
    use_fisher: bool = True
    _frozen: bool = field(default=False, repr=False, init=False)

    def __post_init__(self):
        if not 0.0 < self.target_rank_ratio <= 1.0:
            raise ValueError(f"target_rank_ratio must be in (0, 1]; got {self.target_rank_ratio}")

    def freeze(self) -> "DecomposeConfig":
        object.__setattr__(self, "_frozen", True)
        return self

    def __setattr__(self, name, value):
        if getattr(self, "_frozen", False):
            raise RuntimeError(f"Cannot modify frozen DecomposeConfig")
        super().__setattr__(name, value)

    def copy(self, **overrides) -> "DecomposeConfig":
        cfg = copy.deepcopy(self)
        object.__setattr__(cfg, "_frozen", False)
        for k, v in overrides.items():
            object.__setattr__(cfg, k, v)
        return cfg

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "DecomposeConfig":
        with open(path, "r") as f:
            return cls(**json.load(f))

    def to_json(self, path: Union[str, Path]):
        with open(path, "w") as f:
            json.dump({k: v for k, v in self.__dict__.items() if not k.startswith("_")}, f, indent=2)

    def summary(self) -> str:
        return (
            f"DecomposeConfig(method={self.method}, rank_ratio={self.target_rank_ratio:.0%}, "
            f"adaptive={self.per_layer_rank})"
        )
