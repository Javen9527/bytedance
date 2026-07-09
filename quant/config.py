"""
=============================================================================
Quantization Configuration
=============================================================================

Central configuration for all quantization methods. Validates inputs and
provides sensible defaults for different hardware targets.

Target Hardware Profiles:
    - "orion_nano":  Jetson Orin Nano 8GB (INT4, group=128)
    - "snapdragon":  Qualcomm Snapdragon NPU (INT4, group=32)
    - "ryzen_ai":    AMD Ryzen AI NPU+iGPU (INT8/FP8)
    - "generic_cpu": x86/ARM CPU (Q4_K_M via llama.cpp)
"""

from __future__ import annotations

import json
import copy
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Literal, List, Union
from pathlib import Path

# ---------------------------------------------------------------------------
# Hardware profiles — tuned for common edge-AI platforms
# ---------------------------------------------------------------------------
HARDWARE_PROFILES: Dict[str, dict] = {
    "orion_nano": {
        "bits": 4, "group_size": 128, "sym": True,
        "desc": "NVIDIA Jetson Orin Nano 8GB — GPU INT4 via TensorRT-LLM",
    },
    "snapdragon": {
        "bits": 4, "group_size": 32, "sym": True,
        "desc": "Qualcomm Snapdragon 8 Gen 3 — Hexagon NPU via QNN",
    },
    "ryzen_ai": {
        "bits": 4, "group_size": 128, "sym": True,
        "desc": "AMD Ryzen AI — NPU+iGPU hybrid via ONNX Runtime",
    },
    "apple_ane": {
        "bits": 4, "group_size": 64, "sym": True,
        "desc": "Apple Neural Engine — Core ML INT4",
    },
    "generic_cpu": {
        "bits": 4, "group_size": 128, "sym": True,
        "desc": "General-purpose CPU — llama.cpp GGUF Q4_K_M",
    },
    "max_quality": {
        "bits": 8, "group_size": 64, "sym": False,
        "desc": "Maximum quality (INT8) — for accuracy-critical deployments",
    },
}


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def _check_bits(v: int) -> int:
    if v not in (2, 3, 4, 8):
        raise ValueError(f"bits must be 2,3,4,8; got {v}")
    return v


def _check_group_size(v: int, bits: int) -> int:
    if v not in (16, 32, 64, 128, 256, -1):
        raise ValueError(f"group_size must be 16|32|64|128|256|-1; got {v}")
    if bits <= 2 and v > 64:
        raise ValueError(f"group_size > 64 is not recommended for {bits}-bit quantization")
    return v


def _check_positive(v: float, name: str) -> float:
    if v <= 0:
        raise ValueError(f"{name} must be positive; got {v}")
    return v


# ---------------------------------------------------------------------------
# Main config
# ---------------------------------------------------------------------------
@dataclass
class QuantConfig:
    """
    Unified quantization configuration.

    Parameters
    ----------
    method : "gptq" | "awq" | "auto"
        Quantization algorithm. "auto" picks based on model architecture.
    bits : 2 | 3 | 4 | 8
        Weight bit-width. 4 is the sweet spot for 7B→4B edge deployment.
    group_size : int
        Number of weights sharing one scale & zero-point.
        Smaller = better accuracy, larger = better compression.
        -1 = per-channel (one scale per output channel).
    sym : bool
        Symmetric quantization (zero_point=0). Required by most edge NPUs.
    desc_act : bool
        Act-order / descending activation ordering (GPTQ). Slight accuracy
        gain for free; enable unless targeting a kernel that forbids it.
    true_sequential : bool
        Quantize layers one-at-a-time using *updated* activations after each
        layer is quantized (GPTQ). Highest quality but slowest.
    percdamp : float
        Hessian diagonal damping factor (GPTQ). Prevents singular matrices.
    blocksize : int
        GPTQ block size for lazy batch updates.
    static_groups : bool
        Use the same group partitioning across all rows (required by some
        inference kernels like GPTQ Marlin).
    num_grid_points : int
        AWQ alpha grid-search granularity.
    use_auto_clip : bool
        AWQ auto-clip for quantization range optimization.
    fold_scales : bool
        AWQ scale folding into layer norm / previous layer.
    calibration_samples : int
        Number of calibration sequences.
    calibration_sequence_length : int
        Token length per calibration sample.
    hardware_profile : str or None
        Pre-defined hardware profile key. Overrides individual settings.
    dtype : str
        Compute dtype during quantization ("float32" or "float16").
    keep_cpu_offload : bool
        Keep original FP32 weights on CPU during quantization to save GPU RAM.
    """

    # ---- Core settings ----
    method: Literal["gptq", "awq", "auto"] = "auto"
    bits: int = 4
    group_size: int = 128
    sym: bool = True

    # ---- GPTQ-specific ----
    desc_act: bool = True
    true_sequential: bool = False
    percdamp: float = 0.01
    blocksize: int = 128
    static_groups: bool = False

    # ---- AWQ-specific ----
    num_grid_points: int = 20
    use_auto_clip: bool = True
    fold_scales: bool = True

    # ---- Calibration ----
    calibration_samples: int = 128
    calibration_sequence_length: int = 2048
    calibration_dataset: str = "wikitext2"

    # ---- Runtime ----
    hardware_profile: Optional[str] = None
    dtype: Literal["float32", "float16"] = "float32"
    keep_cpu_offload: bool = False

    # ---- Advanced ----
    _frozen: bool = field(default=False, repr=False, init=False)

    def __post_init__(self):
        """Validate and apply hardware profile."""
        # Apply hardware profile first
        if self.hardware_profile is not None:
            profile = HARDWARE_PROFILES.get(self.hardware_profile)
            if profile is None:
                available = list(HARDWARE_PROFILES.keys())
                raise ValueError(
                    f"Unknown hardware_profile '{self.hardware_profile}'. "
                    f"Available: {available}"
                )
            # Apply profile settings that aren't explicitly set
            for k, v in profile.items():
                if k == "desc" or not hasattr(self, k):
                    continue
                setattr(self, k, v)

        # Validate method
        if self.method not in ("gptq", "awq", "auto"):
            raise ValueError(f"method must be 'gptq'|'awq'|'auto'; got {self.method}")

        # Validate numeric settings
        self.bits = _check_bits(self.bits)
        self.group_size = _check_group_size(self.group_size, self.bits)
        self.percdamp = _check_positive(self.percdamp, "percdamp")
        self.blocksize = _check_positive(self.blocksize, "blocksize")
        self.num_grid_points = _check_positive(self.num_grid_points, "num_grid_points")
        self.calibration_samples = _check_positive(self.calibration_samples, "calibration_samples")
        self.calibration_sequence_length = _check_positive(
            self.calibration_sequence_length, "calibration_sequence_length"
        )

        # Warn on known-bad combinations
        if self.bits <= 2 and self.method == "awq":
            import warnings
            warnings.warn("AWQ is primarily designed for 4-bit. For 2-bit, prefer GPTQ.", UserWarning)
        if self.group_size == -1 and self.bits <= 2:
            import warnings
            warnings.warn("Per-channel quantization with ≤2 bits may have high error.", UserWarning)

    def freeze(self):
        """Prevent further modifications (useful before passing to quantizer)."""
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name, value):
        if getattr(self, "_frozen", False):
            raise RuntimeError(f"Cannot modify frozen QuantConfig (tried to set {name})")
        super().__setattr__(name, value)

    def copy(self, **overrides) -> "QuantConfig":
        """Return a deep copy with optional overrides."""
        cfg = copy.deepcopy(self)
        object.__setattr__(cfg, "_frozen", False)
        for k, v in overrides.items():
            object.__setattr__(cfg, k, v)
        return cfg

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "QuantConfig":
        """Load configuration from a JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        return cls(**data)

    def to_json(self, path: Union[str, Path]):
        """Save configuration to a JSON file."""
        data = {k: v for k, v in asdict(self).items() if not k.startswith("_")}
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def for_hardware(cls, profile: str, **overrides) -> "QuantConfig":
        """Create a config optimized for a specific hardware platform."""
        return cls(hardware_profile=profile, **overrides)

    @property
    def maxq(self) -> int:
        """Maximum quantized integer value."""
        return 2 ** self.bits - 1

    @property
    def qmin(self) -> int:
        """Minimum quantized integer value (signed symmetric)."""
        return -(2 ** (self.bits - 1)) if self.sym else 0

    @property
    def qmax(self) -> int:
        """Maximum quantized integer value (signed symmetric)."""
        return 2 ** (self.bits - 1) - 1 if self.sym else 2 ** self.bits - 1

    def summary(self) -> str:
        """Human-readable configuration summary."""
        lines = [
            f"QuantConfig(method={self.method}, bits={self.bits}, "
            f"group_size={self.group_size}, sym={self.sym})",
            f"  Calibration: {self.calibration_samples} samples × "
            f"{self.calibration_sequence_length} tokens",
            f"  Hardware: {self.hardware_profile or 'custom'}",
        ]
        if self.method in ("gptq", "auto"):
            lines.append(
                f"  GPTQ: desc_act={self.desc_act}, true_sequential={self.true_sequential}, "
                f"blocksize={self.blocksize}, percdamp={self.percdamp}"
            )
        if self.method in ("awq", "auto"):
            lines.append(
                f"  AWQ: grid_points={self.num_grid_points}, "
                f"auto_clip={self.use_auto_clip}, fold_scales={self.fold_scales}"
            )
        return "\n".join(lines)


