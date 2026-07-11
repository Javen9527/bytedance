"""
=============================================================================
SmoothQuant Quantizer — W8A8 Weight + Activation Quantization
=============================================================================

Quantizes BOTH weights (INT8) and activations (INT8) for true integer
matrix multiplication, achieving ~2x speedup over FP16 on supported hardware.

Reference:
    Xiao et al., "SmoothQuant: Accurate and Efficient Post-Training
    Quantization for Large Language Models", ICML 2023.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

from ..config import QuantConfig
from ..quantizer import BaseQuantizer, QuantizedWeight, LayerInfo
from ..utils.tensor_ops import quantize_symmetric, dequantize_symmetric
from ..utils.logger import get_logger

logger = get_logger(__name__)


class SmoothQuantQuantizer(BaseQuantizer):
    """
    SmoothQuant W8A8 quantization.

    Smooths activation outliers by migrating quantization difficulty
    from activations to weights via a per-channel scaling factor.

    Pipeline
    --------
    1. calibrate: Collect activation statistics (per-channel max)
    2. compute_scales: s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha)
    3. smooth: Apply scales to weights and preceding layer
    4. quantize: INT8 quantize weights + INT8 quantize activations (runtime)

    Usage
    -----
    >>> sq = SmoothQuantQuantizer(QuantConfig(bits=8, method="smoothquant"))
    >>> sq.register_layers(model)
    >>> for batch in calib_data:
    ...     sq.add_batch(name, activation_tensor)
    >>> sq.finalize()  # computes smoothing scales
    >>> results = sq.quantize()  # returns INT8 quantized weights
    """

    def __init__(self, config: QuantConfig):
        super().__init__(config)
        if config.bits != 8:
            logger.warning(
                f"SmoothQuant is designed for W8A8. Got bits={config.bits}. "
                f"Setting to 8."
            )
            object.__setattr__(config, "bits", 8)

        # Per-layer activation statistics: max(|X|) per input channel
        self._act_max: Dict[str, torch.Tensor] = {}
        # Smoothing scales per layer
        self._scales: Dict[str, torch.Tensor] = {}
        # Migration strength
        self._alpha: float = 0.5  # 0.5 = balance between activation and weight

    def add_batch(self, name: str, inp: torch.Tensor):
        """Accumulate per-channel max activation magnitude.

        For each input channel j: max(|X_j|) across all calibration samples.
        """
        if inp.dim() == 3:
            inp = inp.reshape(-1, inp.shape[-1])

        # Per-channel max absolute value
        ch_max = inp.float().abs().max(dim=0)[0]  # (in_features,)

        if name not in self._act_max:
            self._act_max[name] = ch_max
        else:
            self._act_max[name] = torch.max(self._act_max[name], ch_max)

        self._num_samples += 1

    def finalize(self):
        """Compute smoothing scales for all registered layers.

        For each layer: s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha)

        s_j > 1 → activation channel j is "difficult" → scale down activation,
                  scale up weight → activation becomes easier to quantize
        s_j < 1 → weight channel j is "difficult" → scale up activation,
                  scale down weight → weight becomes easier to quantize
        """
        for name, info in self._named_layers.items():
            if name not in self._act_max:
                logger.warning(f"No activation stats for {name}, skipping.")
                continue

            act_max = self._act_max[name]  # (in_features,)
            w_max = info.module.weight.data.float().abs().max(dim=0)[0]  # (in_features,)

            # SmoothQuant scale: balance activation and weight difficulty
            # s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha)
            act_pow = act_max.clamp(min=1e-8).pow(self._alpha)
            w_pow = w_max.clamp(min=1e-8).pow(1.0 - self._alpha)
            scales = act_pow / w_pow.clamp(min=1e-8)

            self._scales[name] = scales

        self._calibrated = True
        logger.info(
            f"SmoothQuant finalized: {len(self._scales)} layers with smoothing scales"
        )

    def quantize(self) -> Dict[str, QuantizedWeight]:
        """Apply smoothing + INT8 quantization to all registered layers.

        For each linear layer:
            1. Apply smoothing: W_smooth = W @ diag(s)  (scale weights up)
            2. INT8 quantize: Q(W_smooth)
            3. Activation at runtime: X_smooth = X @ diag(1/s) (scale activations down)
            4. Y = Q(W_smooth) @ Q(X_smooth)  → true INT8 matmul
        """
        if not self._calibrated:
            raise RuntimeError("Must call finalize() before quantize().")

        results: Dict[str, QuantizedWeight] = {}

        for name, info in self._named_layers.items():
            if name not in self._scales:
                continue

            W = info.module.weight.data.float()
            scales = self._scales[name].to(W.device)
            out_f, in_f = W.shape

            # Apply smoothing to weights: W_smooth = W @ diag(s)
            W_smooth = W * scales.unsqueeze(0)  # (out_f, in_f)

            # INT8 quantize the smoothed weights
            q_int, q_scales = quantize_symmetric(W_smooth, bits=8, group_size=self.config.group_size)

            # Store the INT8 weights; runtime will handle activation scaling
            results[name] = QuantizedWeight(
                q_weight=q_int,
                scales=q_scales,
                zeros=None,
                g_idx=None,
                scale_type="group" if self.config.group_size > 0 else "channel",
            )

            # Also store the smoothing scale for runtime activation processing
            # (attached to the layer as an attribute)
            info.module.register_buffer("_sq_scale", scales.half(), persistent=False)

        self._quantized = True
        return results

    def set_alpha(self, alpha: float):
        """Set the migration strength parameter.

        alpha = 0.0: All difficulty → weights (standard weight-only quantization)
        alpha = 0.5: Balanced (default, recommended)
        alpha = 1.0: All difficulty → activations
        """
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1]; got {alpha}")
        self._alpha = alpha

    # ------------------------------------------------------------------
    # Runtime: Apply activation smoothing during inference
    # ------------------------------------------------------------------
    @staticmethod
    @torch.no_grad()
    def smooth_activation(
        x: torch.Tensor,
        layer: nn.Linear,
    ) -> torch.Tensor:
        """Apply activation smoothing at inference time: x_smooth = x / s_j.

        This should be called before the INT8 matmul for W8A8 inference.
        The smoothing scale `s_j` is stored on the module as `_sq_scale`.
        """
        if hasattr(layer, "_sq_scale"):
            scale = layer._sq_scale.to(x.device)
            return x / scale.clamp(min=1e-8)
        return x

    @property
    def alpha(self) -> float:
        return self._alpha

    def stats(self) -> dict:
        return {
            "method": "smoothquant",
            "bits": self.config.bits,
            "alpha": self._alpha,
            "num_layers": len(self._scales),
            "calibrated": self._calibrated,
            "quantized": self._quantized,
        }

    def __repr__(self) -> str:
        return (
            f"SmoothQuantQuantizer(alpha={self._alpha}, "
            f"layers={len(self._scales)}, "
            f"calibrated={self._calibrated})"
        )
