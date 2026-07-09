"""
=============================================================================
Distillation Configuration
=============================================================================

Central configuration for all knowledge distillation methods. This module
provides type-safe, validated configuration objects for:

    - logit_kd    — Hinton-style soft-label distillation (KL divergence)
    - feature_kd  — Intermediate representation alignment (hidden + attention)
    - minitron    — Structured pruning + logit KD recovery (NVIDIA NeurIPS 2025)
    - dadpo       — Distribution-aware DPO distillation (ACL 2025 Findings)
    - soda        — Self-paced corrective KD with contrastive learning (FSE 2025)
    - hybrid      — Combines logit + feature + attention KD

Hardware-Targeted Configs
-------------------------
Use `DistillConfig.for_target_size()` to auto-configure for common
7B→4B, 13B→7B, etc. compression targets:

    >>> cfg = DistillConfig.for_target_size("7B_to_4B", method="minitron")

Serialization
-------------
Configs can be serialized to/from JSON for reproducibility:

    >>> cfg.to_json("distill_config.json")
    >>> cfg2 = DistillConfig.from_json("distill_config.json")
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Optional, Dict, Literal, Union, List
from pathlib import Path

# =============================================================================
# Compression target presets (7B → 4B context)
# =============================================================================
COMPRESSION_TARGETS: Dict[str, dict] = {
    "7B_to_4B": {
        "description": "LLaMA-7B-class → ~4B student",
        "prune_target_num_layers": 24,         # 32 → 24
        "prune_target_ffn_hidden_size": 5504,  # 11008 → 5504
        "prune_target_hidden_size": 3072,      # 4096 → 3072
        "recovery_data_ratio": 0.05,
    },
    "13B_to_7B": {
        "description": "LLaMA-13B-class → ~7B student",
        "prune_target_num_layers": 32,         # 40 → 32
        "prune_target_ffn_hidden_size": 11008,
        "prune_target_hidden_size": 4096,
        "recovery_data_ratio": 0.05,
    },
    "7B_to_1B": {
        "description": "LLaMA-7B-class → ~1B student (aggressive)",
        "prune_target_num_layers": 16,
        "prune_target_ffn_hidden_size": 2752,
        "prune_target_hidden_size": 2048,
        "recovery_data_ratio": 0.10,
    },
    "balanced": {
        "description": "~50% compression with moderate quality loss",
        "prune_target_num_layers": None,       # auto-select
        "prune_target_ffn_hidden_size": None,
        "recovery_data_ratio": 0.03,
    },
}


# =============================================================================
# Pruning sub-config
# =============================================================================
@dataclass
class PruningConfig:
    """
    Structured pruning configuration for Minitron-style distillation.

    Depth Pruning
    -------------
    Removes entire transformer layers. The student model retains a contiguous
    subset of the teacher's layers (the most important ones).

    Example: LLaMA-7B (32 layers) → target 24 layers
        → Remove 8 least-important layers → 25% depth reduction

    Width Pruning
    -------------
    Reduces internal dimensions (MLP intermediate, hidden size, attention
    heads). Weight matrices are truncated to the new dimensions:

        FFN gate/up:  (old_ffn, hidden) → (new_ffn, hidden)
        FFN down:     (hidden, old_ffn) → (hidden, new_ffn)
        Q/K/V projs:  (hidden, old_hidden) → (hidden, new_hidden)
        O proj:       (old_hidden, hidden) → (new_hidden, hidden)
    """

    # ---- Depth pruning ----
    depth_pruning: bool = True
    target_num_layers: Optional[int] = None      # e.g., 36 → 24
    layer_importance_metric: Literal["bi", "angular", "ppl"] = "bi"

    # ---- Width pruning ----
    width_pruning: bool = True
    target_ffn_hidden_size: Optional[int] = None  # e.g., 11008 → 5504
    target_hidden_size: Optional[int] = None       # e.g., 4096 → 3072
    target_num_attention_heads: Optional[int] = None
    width_importance_metric: Literal["l2", "wanda", "magnitude"] = "wanda"

    # ---- Recovery ----
    recovery_data_ratio: float = 0.05              # Fraction of original training data needed
    recovery_steps: int = 1000                     # Fine-tuning steps after pruning

    def validate(self):
        if not self.depth_pruning and not self.width_pruning:
            raise ValueError(
                "At least one of depth_pruning or width_pruning must be enabled. "
                "Set both to False is equivalent to no pruning — use a different method."
            )
        if self.recovery_data_ratio <= 0 or self.recovery_data_ratio > 1:
            raise ValueError(
                f"recovery_data_ratio must be in (0, 1]; got {self.recovery_data_ratio}"
            )


# =============================================================================
# Main DistillConfig
# =============================================================================
@dataclass
class DistillConfig:
    """
    Unified configuration for all knowledge distillation methods.

    Theory of Operation
    -------------------
    Knowledge distillation trains a smaller "student" model to mimic a larger
    "teacher" model. The total loss is a weighted sum of:

        L_total = α·L_KD + β·L_feat + γ·L_attn + (1−α−β−γ)·L_task

    where:
        L_KD   = T² · KL(softmax(z_t/T) || softmax(z_s/T))   [logit-level]
        L_feat = MSE(proj(h_t), h_s)                          [hidden-state]
        L_attn = KL(attn_t || attn_s)                         [attention-map]
        L_task = CrossEntropy(student(x), y)                   [ground-truth]

    The temperature T controls the "softness" of the teacher's distribution:
        - T=1: standard softmax
        - T=3-5: sweet spot for LLMs (exposes dark knowledge in tail probabilities)
        - T→∞:  uniform distribution (useless)
        - T² scaling: compensates for gradient magnitude reduction at high T

    Parameters
    ----------
    method : str
        "logit_kd" | "feature_kd" | "minitron" | "dadpo" | "soda" | "hybrid"
    temperature : float
        Softmax temperature for KD (≥ 1.0). Typical: 2.0–5.0.
    alpha : float
        KD loss weight in [0, 1]. α=1 = pure KD, α=0 = pure task loss.
    beta : float
        Feature-level loss weight (hidden states + attention), in [0, 1].
    use_hidden_kd : bool
        Whether to align hidden states between teacher and student.
    use_attention_kd : bool
        Whether to align attention maps between teacher and student.
    hidden_layer_mapping : str
        Strategy for pairing teacher→student layers: "uniform" | "last" | "first".
    max_training_steps : int
        Total distillation training steps.
    batch_size : int
        Per-device batch size (in sequences).
    sequence_length : int
        Training sequence length in tokens.
    gradient_accumulation_steps : int
        Number of forward passes before one optimizer step.
    learning_rate : float
        Peak learning rate.
    lr_scheduler : str
        "cosine" | "linear" | "constant".
    warmup_steps : int
        Linear warmup steps.
    max_grad_norm : float
        Gradient clipping threshold.
    weight_decay : float
        AdamW weight decay (applied only to non-bias, non-norm params).
    use_lora : bool
        Use LoRA adapters for memory-efficient student training.
    lora_rank : int
        LoRA rank (only used if use_lora=True).
    lora_alpha : int
        LoRA α scaling factor.
    lora_target_modules : List[str]
        Module name patterns to attach LoRA adapters to.
    prune_config : PruningConfig or None
        Pruning configuration for Minitron-style distillation.
    dpo_beta : float
        DPO temperature for daDPO method.
    soda_cycles : int
        Number of self-paced cycles for SODA method.
    student_model_id : str or None
        Pre-existing HF student model ID (skips pruning/fresh init).
    output_dir : str
        Directory for model checkpoints and final output.
    seed : int
        Random seed for reproducibility.
    """

    # ---- Core ----
    method: Literal["logit_kd", "feature_kd", "minitron", "dadpo", "soda", "hybrid"] = "logit_kd"
    temperature: float = 3.0
    alpha: float = 0.7
    beta: float = 0.2     # Feature weight (hidden state alignment)

    # ---- Feature KD ----
    use_attention_kd: bool = False
    use_hidden_kd: bool = True
    hidden_layer_mapping: Literal["uniform", "last", "first"] = "uniform"
    gamma: float = 0.1                  # Attention KD weight (for feature_kd / hybrid)
    padding_id: Optional[int] = None

    # ---- Training ----
    max_training_steps: int = 5000
    batch_size: int = 4
    sequence_length: int = 2048
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1e-4
    lr_scheduler: Literal["cosine", "linear", "constant"] = "cosine"
    warmup_steps: int = 100
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    dataloader_num_workers: int = 4

    # ---- LoRA ----
    use_lora: bool = False
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"])

    # ---- Pruning (Minitron) ----
    prune_config: Optional[PruningConfig] = None

    # ---- Advanced ----
    dpo_beta: float = 0.1
    soda_cycles: int = 3
    student_model_id: Optional[str] = None

    # ---- Data & Output ----
    calibration_dataset: str = "wikitext2"
    num_calibration_samples: int = 10000
    output_dir: str = "./distilled_model"
    dtype: str = "float16"
    seed: int = 42

    # ---- Internal ----
    _frozen: bool = field(default=False, repr=False, init=False)

    # ==================================================================
    # Validation
    # ==================================================================
    def __post_init__(self):
        errors = []

        if self.method not in ("logit_kd", "feature_kd", "minitron", "dadpo", "soda", "hybrid"):
            errors.append(f"Unknown method: '{self.method}'")

        if self.temperature <= 0:
            errors.append(f"temperature must be > 0; got {self.temperature}")

        if not (0.0 <= self.alpha <= 1.0):
            errors.append(f"alpha must be in [0, 1]; got {self.alpha}")

        if not (0.0 <= self.beta <= 1.0):
            errors.append(f"beta must be in [0, 1]; got {self.beta}")

        if not (0.0 <= self.gamma <= 1.0):
            errors.append(f"gamma must be in [0, 1]; got {self.gamma}")

        if self.alpha + self.beta + self.gamma > 1.0:
            errors.append(
                f"alpha + beta + gamma = {self.alpha + self.beta + self.gamma} > 1.0. "
                f"Weights would sum to > 1.0 (task_loss gets {1.0 - self.alpha - self.beta - self.gamma:.2f})"
            )

        if self.use_lora and self.lora_rank <= 0:
            errors.append(f"lora_rank must be > 0 when use_lora=True; got {self.lora_rank}")

        if self.max_training_steps < 1:
            errors.append(f"max_training_steps must be ≥ 1; got {self.max_training_steps}")

        if self.batch_size < 1:
            errors.append(f"batch_size must be ≥ 1; got {self.batch_size}")

        # Auto-create pruning config for minitron
        if self.method == "minitron" and self.prune_config is None:
            self.prune_config = PruningConfig()

        if self.prune_config is not None:
            try:
                self.prune_config.validate()
            except ValueError as e:
                errors.append(str(e))

        if errors:
            raise ValueError("DistillConfig validation failed:\n  - " + "\n  - ".join(errors))

    # ==================================================================
    # Immutability
    # ==================================================================
    def freeze(self):
        """Prevent further modifications. Call before passing to a distiller."""
        object.__setattr__(self, "_frozen", True)
        return self

    def __setattr__(self, name, value):
        if getattr(self, "_frozen", False):
            raise RuntimeError(
                f"Cannot modify frozen DistillConfig. "
                f"Use config.copy({name}={value!r}) to create a new config."
            )
        super().__setattr__(name, value)

    def copy(self, **overrides) -> "DistillConfig":
        """
        Create a deep copy with optional field overrides.

        Example:
            >>> base = DistillConfig(method="logit_kd", temperature=3.0)
            >>> warm = base.copy(temperature=8.0, alpha=0.9)
        """
        cfg = copy.deepcopy(self)
        object.__setattr__(cfg, "_frozen", False)
        for k, v in overrides.items():
            if not hasattr(cfg, k):
                raise AttributeError(f"DistillConfig has no field '{k}'")
            object.__setattr__(cfg, k, v)
        return cfg

    # ==================================================================
    # Factory methods
    # ==================================================================
    @classmethod
    def for_target_size(cls, target: str, method: str = "minitron", **overrides) -> "DistillConfig":
        """
        Create a config optimized for a specific compression target.

        Parameters
        ----------
        target : str
            One of: "7B_to_4B", "13B_to_7B", "7B_to_1B", "balanced"
        method : str
            Distillation method.
        **overrides
            Additional field overrides.

        Returns
        -------
        DistillConfig
        """
        if target not in COMPRESSION_TARGETS:
            available = list(COMPRESSION_TARGETS.keys())
            raise ValueError(f"Unknown target '{target}'. Available: {available}")

        t = COMPRESSION_TARGETS[target]
        pc = PruningConfig(
            target_num_layers=t.get("prune_target_num_layers"),
            target_ffn_hidden_size=t.get("prune_target_ffn_hidden_size"),
            target_hidden_size=t.get("prune_target_hidden_size"),
            recovery_data_ratio=t.get("recovery_data_ratio", 0.05),
        )
        cfg = cls(method=method, prune_config=pc, **overrides)
        return cfg

    # ==================================================================
    # Serialization
    # ==================================================================
    def to_dict(self) -> dict:
        """Serialize to a plain dict (safe for JSON)."""
        d = {}
        for f in self.__dataclass_fields__:
            if f.startswith("_"):
                continue
            v = getattr(self, f)
            if isinstance(v, PruningConfig):
                v = {ff: getattr(v, ff) for ff in v.__dataclass_fields__}
            d[f] = v
        return d

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "DistillConfig":
        """Load configuration from a JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        # Reconstruct PruningConfig if present
        if "prune_config" in data and isinstance(data["prune_config"], dict):
            data["prune_config"] = PruningConfig(**data["prune_config"])
        return cls(**data)

    def to_json(self, path: Union[str, Path]):
        """Save configuration to a JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    # ==================================================================
    # Display
    # ==================================================================
    def summary(self) -> str:
        """Human-readable configuration summary."""
        lines = [
            f"DistillConfig(method={self.method}, T={self.temperature}, "
            f"α={self.alpha}, β={self.beta})",
            f"  Training: {self.max_training_steps} steps × {self.batch_size} batch, "
            f"lr={self.learning_rate}, scheduler={self.lr_scheduler}",
            f"  Data:    {self.calibration_dataset}, {self.num_calibration_samples} samples",
        ]
        if self.method in ("feature_kd", "hybrid"):
            lines.append(
                f"  Feat KD: hidden={self.use_hidden_kd}, attn={self.use_attention_kd}, "
                f"mapping={self.hidden_layer_mapping}"
            )
        if self.method == "minitron" and self.prune_config:
            pc = self.prune_config
            lines.append(
                f"  Minitron: depth={pc.depth_pruning}, width={pc.width_pruning}, "
                f"recovery_data={pc.recovery_data_ratio*100:.0f}%"
            )
        if self.use_lora:
            lines.append(f"  LoRA:    rank={self.lora_rank}, α={self.lora_alpha}")
        if self.student_model_id:
            lines.append(f"  Student: {self.student_model_id}")
        return "\n".join(lines)
