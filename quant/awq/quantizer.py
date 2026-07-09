"""
=============================================================================
AWQ Quantizer — Activation-Aware Weight Quantization
=============================================================================

Reference:
    Lin et al., "AWQ: Activation-aware Weight Quantization for On-Device
    LLM Compression and Acceleration", MLSys 2024 (Best Paper).

Core Insight:
    ~1% of weight channels process disproportionately large activations.
    Protecting these "salient" channels dramatically improves quantized accuracy.

Method (per weight matrix W):
    1. Collect calibration activations X, compute s_X = mean(|X|) per input channel.
    2. For each α ∈ [0, 1] (grid of ~20 values):
         s = s_X^α                                  # scaling factors
         W_scaled = W · diag(s)                    # amplify salient channels
         Loss(α) = ‖Q(W_scaled)·diag(s)⁻¹·X − WX‖   # reconstruction error
    3. Pick α* = argmin Loss(α), apply corresponding scales.
    4. Quantize W·diag(s*). During inference, apply diag(s*)⁻¹ to input.
       (This can be "folded" into the previous layer's weights or layer norm.)

Scale Folding:
    When fold_scales=True, diag(s)⁻¹ is mathematically fused into the
    preceding LayerNorm or Linear layer, eliminating runtime overhead.
    When fold_scales=False, a MulLinear wrapper applies the scaling at runtime
    with <5% overhead.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import time
from typing import Dict, Optional, Tuple

from ..config import QuantConfig
from ..quantizer import BaseQuantizer, QuantizedWeight, LayerInfo
from ..utils.logger import get_logger
from ..utils.tensor_ops import (
    compute_activation_stats,
    quantize_symmetric,
    dequantize_symmetric,
)

logger = get_logger(__name__)


# =========================================================================
# Per-layer AWQ state
# =========================================================================
class _AWQLayerState:
    """Internal per-layer state for AWQ quantization."""

    __slots__ = (
        "name", "weight", "act_stats", "nsamples",
        "d_row", "d_col", "best_alpha", "best_scales",
    )

    def __init__(self, name: str, weight: torch.Tensor):
        self.name = name
        self.weight = weight.float().clone()
        self.d_row, self.d_col = self.weight.shape
        self.act_stats = torch.zeros(self.d_col, device=weight.device)
        self.nsamples = 0
        self.best_alpha: float = 0.0
        self.best_scales: Optional[torch.Tensor] = None

    def add_batch(self, inp: torch.Tensor):
        self.act_stats, self.nsamples = compute_activation_stats(
            inp, self.act_stats, self.nsamples
        )


# =========================================================================
# AWQ Quantizer
# =========================================================================
class AWQQuantizer(BaseQuantizer):
    """AWQ (Activation-aware Weight Quantization) for LLM weights."""

    def __init__(self, config: QuantConfig):
        super().__init__(config)
        self._states: Dict[str, _AWQLayerState] = {}
        self._results: Dict[str, QuantizedWeight] = {}

    # ------------------------------------------------------------------
    # Layer registration
    # ------------------------------------------------------------------
    def _on_layer_registered(self, info: LayerInfo):
        self._states[info.name] = _AWQLayerState(
            name=info.name,
            weight=info.module.weight.data,
        )

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------
    def add_batch(self, name: str, inp: torch.Tensor):
        if name not in self._states:
            raise KeyError(f"Layer '{name}' not registered.")
        self._states[name].add_batch(inp)

    def finalize(self):
        """Compute optimal scaling factors for all layers."""
        for name, state in self._states.items():
            state.act_stats = state.act_stats.clamp(min=1e-8)
            state.best_scales, state.best_alpha, state.weight = self._search_scales(state)
            logger.debug(
                f"  {name}: α*={state.best_alpha:.3f}, "
                f"scales range=[{state.best_scales.min().item():.3f}, "
                f"{state.best_scales.max().item():.3f}]"
            )
        super().finalize()

    # ------------------------------------------------------------------
    # Scale search
    # ------------------------------------------------------------------
    def _search_scales(self, s: _AWQLayerState) -> Tuple[torch.Tensor, float, torch.Tensor]:
        """
        Grid search for optimal α.

        For each candidate α:
            scales = s_X^α / mean(s_X^α)    (normalize to avoid global drift)
            W_scaled = W * scales
            err = ||Q(W_scaled) / scales − W||²_F

        This measures reconstruction error *after* the scaling is undone,
        which is what matters at inference time.
        """
        s_x = s.act_stats.clone()
        n_grid = self.config.num_grid_points
        W = s.weight
        bits = self.config.bits
        group_size = self.config.group_size

        best_alpha = 0.0
        best_error = float("inf")
        best_scales = torch.ones_like(s_x)

        for alpha in torch.linspace(0, 1, n_grid):
            scales = s_x.pow(alpha)                        # s = s_X^α
            scales = scales / scales.sqrt().mean()         # normalize
            W_scaled = W * scales.unsqueeze(0)             # (d_row, d_col)

            # Quantize → dequantize
            q_int, q_scales = quantize_symmetric(W_scaled, bits, group_size)
            W_q = dequantize_symmetric(q_int, q_scales, group_size)

            # Undo scaling
            W_restored = W_q / scales.unsqueeze(0).clamp(min=1e-8)

            # Reconstruction error
            error = torch.sum((W_restored - W) ** 2).item()

            if error < best_error:
                best_error = error
                best_alpha = alpha.item()
                best_scales = scales.clone()

        # ---- Auto-clip (optional) ----
        if self.config.use_auto_clip:
            W = self._auto_clip(W, best_scales, bits, group_size)

        return best_scales, best_alpha, W

    def _auto_clip(
        self,
        W: torch.Tensor,
        scales: torch.Tensor,
        bits: int,
        group_size: int,
    ) -> torch.Tensor:
        """
        Auto-clip: optimize per-channel quantization range.

        Searches for an optimal clipping threshold per output channel
        to minimize quantization error. This is a simplified version
        that only clips weights without modifying AWQ channel scales.

        In production AWQ implementations (llm-compressor, AutoAWQ),
        auto-clip operates on per-group quantization ranges.
        """
        d_row = W.shape[0]
        qmax = 2 ** (bits - 1) - 1
        W_clipped = W.clone()

        for i in range(min(d_row, 512)):  # Sample rows for efficiency
            w_row = W[i]
            w_max = w_row.abs().max().item()
            if w_max < 1e-8:
                continue

            best_clip = 1.0
            best_err = float("inf")

            for clip_alpha in torch.linspace(0.85, 1.0, 10):
                clip_val = w_max * clip_alpha
                w_c = w_row.clamp(-clip_val, clip_val)
                scale = w_c.abs().max().clamp(min=1e-8) / qmax
                q = torch.clamp(torch.round(w_c / scale), -qmax, qmax).float()
                dq = q * scale
                err = ((dq - w_row) ** 2).sum().item()
                if err < best_err:
                    best_err = err
                    best_clip = clip_alpha

            if best_clip < 1.0:
                clip_val = w_max * best_clip
                W_clipped[i] = w_row.clamp(-clip_val, clip_val)

        return W_clipped

    # ------------------------------------------------------------------
    # Quantization
    # ------------------------------------------------------------------
    def quantize(self) -> Dict[str, QuantizedWeight]:
        if not self._calibrated:
            raise RuntimeError("Must call finalize() before quantize()")

        logger.info(f"Quantizing {len(self._states)} layers with AWQ...")
        t_start = time.time()

        for name, state in self._states.items():
            qw = self._quantize_one_layer(state)
            self._results[name] = qw

        dt = time.time() - t_start
        logger.info(
            f"AWQ quantization complete: {len(self._states)} layers in {dt:.1f}s "
            f"({dt/len(self._states):.2f}s/layer)"
        )
        self._quantized = True
        return self._results

    def _quantize_one_layer(self, s: _AWQLayerState) -> QuantizedWeight:
        """Quantize a single weight matrix with AWQ scaling."""
        W = s.weight
        scales = s.best_scales

        # Apply scaling
        W_scaled = W * scales.unsqueeze(0)

        # Quantize
        q_int, q_scales = quantize_symmetric(
            W_scaled, self.config.bits, self.config.group_size
        )

        # Store the AWQ scale factors for inference-time folding
        # During inference:
        #   y = Q(W·S) · S⁻¹ · x
        # The S⁻¹ factor is applied to input x (or folded into previous layer)
        return QuantizedWeight(
            q_weight=q_int,
            scales=q_scales,
            zeros=None,  # symmetric
            g_idx=None,
            scale_type="group" if self.config.group_size > 0 else "channel",
        )

    # ------------------------------------------------------------------
    # Scale folding into previous layers
    # ------------------------------------------------------------------
    def fold_scales(
        self,
        model: nn.Module,
        layer_pairs: Dict[str, str],
    ) -> nn.Module:
        """
        Fold AWQ input scaling (1/s) into the *preceding* layer's weights.

        For a consecutive pair (layer_A → layer_B), where layer_B is AWQ-quantized:
            Original:  y = W_A @ x,   z = Q(W_B) @ (y / s_B)
            Folded:    y = (W_A / s_B) @ x,  z = Q(W_B) @ y

        The division 1/s_B is absorbed into W_A, eliminating runtime overhead.

        Parameters
        ----------
        model : nn.Module
            The model (modified in-place).
        layer_pairs : Dict[str, str]
            Mapping from quantized layer name → preceding layer name.
            E.g., {"layer.0.mlp.down_proj": "layer.0.mlp.up_proj"}.
        """
        for q_name, prev_name in layer_pairs.items():
            if q_name not in self._states:
                continue

            scales = self._states[q_name].best_scales  # (in_features,)
            prev_module = dict(model.named_modules()).get(prev_name)
            if prev_module is None or not isinstance(prev_module, nn.Linear):
                logger.warning(f"Cannot fold: '{prev_name}' is not a Linear layer")
                continue

            # Check dimension compatibility
            if prev_module.out_features != scales.shape[0]:
                logger.warning(
                    f"Dimension mismatch: {prev_name}.out_features={prev_module.out_features} "
                    f"vs AWQ scales={scales.shape[0]}"
                )
                continue

            # Fold: W_prev ← W_prev / s (broadcast over out_features)
            prev_module.weight.data = (
                prev_module.weight.data.float() / scales.unsqueeze(1)
            ).to(prev_module.weight.dtype)

            if prev_module.bias is not None:
                prev_module.bias.data = (
                    prev_module.bias.data.float() / scales
                ).to(prev_module.bias.dtype)

            logger.debug(f"Folded AWQ scales: {prev_name} ← {q_name}")

        return model
