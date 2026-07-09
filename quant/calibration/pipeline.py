"""
=============================================================================
Calibration Pipeline — multi-layer coordinated calibration
=============================================================================

The calibration pipeline orchestrates:
    1. Forward passes through the (still-FP32) model
    2. Hook-based activation capture for each quantizable layer
    3. Streaming statistics accumulation (Hessian for GPTQ, act stats for AWQ)
    4. Optional true-sequential mode: after quantizing layer k, recompute
       activations for layers k+1..N to account for quantization drift.

Architecture
------------
    ┌──────────────┐
    │ Calib Dataset │
    └──────┬───────┘
           ▼
    ┌──────────────┐    ┌──────────────────┐
    │  FP32 Model  │───▶│ Hook Capture     │
    │  (forward)   │    │ (per-layer inp)  │
    └──────────────┘    └──────┬───────────┘
                               ▼
                    ┌──────────────────────┐
                    │ Quantizer.add_batch() │
                    │ (streaming stats)     │
                    └──────────────────────┘
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Iterator
from contextlib import contextmanager

from ..config import QuantConfig
from ..quantizer import BaseQuantizer
from ..utils.logger import get_logger, ProgressBar
from ..utils.exceptions import CalibrationError

logger = get_logger(__name__)


class CalibrationPipeline:
    """
    End-to-end calibration pipeline.

    Parameters
    ----------
    model : nn.Module
        The FP32 model to calibrate.
    quantizer : BaseQuantizer
        GPTQ or AWQ quantizer instance.
    config : QuantConfig
    device : torch.device
    """

    def __init__(
        self,
        model: nn.Module,
        quantizer: BaseQuantizer,
        config: QuantConfig,
        device: torch.device = None,
    ):
        self.model = model
        self.quantizer = quantizer
        self.config = config
        self.device = device or torch.device("cpu")
        self._hooks = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def calibrate(
        self,
        data: torch.Tensor,                    # (nsamples, seqlen)
        progress: bool = True,
    ) -> BaseQuantizer:
        """
        Run the full calibration pipeline.

        Parameters
        ----------
        data : torch.Tensor (int64)
            Tokenized calibration sequences.
        progress : bool
            Show progress bar.

        Returns
        -------
        BaseQuantizer
            The quantizer with accumulated statistics, ready for finalize().
        """
        nsamples = data.shape[0]
        if nsamples < 4:
            raise CalibrationError(
                f"Need at least 4 calibration samples, got {nsamples}"
            )

        # 1. Discover quantizable layers
        layers = list(BaseQuantizer.find_quantizable_layers(self.model))
        if not layers:
            raise CalibrationError("No quantizable Linear layers found in model")
        self.quantizer.register_layers(layers)

        # 2. Register forward hooks
        self._register_hooks()

        # 3. Feed calibration data through the model
        self.model.eval()
        pbar = ProgressBar(nsamples, desc="Calibrating", logger=None) if progress else None

        with torch.no_grad():
            for i in range(nsamples):
                inp = data[i:i + 1].to(self.device)  # (1, seqlen)
                _ = self.model(inp)
                if pbar:
                    pbar.update(1)

        if pbar:
            pbar.close()

        # 4. Cleanup
        self._remove_hooks()

        # 5. Finalize (compute Hessian inverses, AWQ scales, etc.)
        self.quantizer.finalize()

        return self.quantizer

    def calibrate_streaming(
        self,
        data_stream: Iterator[torch.Tensor],
        total: int,
    ):
        """Calibrate from a streaming data source (infinite / large dataset)."""
        layers = list(BaseQuantizer.find_quantizable_layers(self.model))
        self.quantizer.register_layers(layers)
        self._register_hooks()

        self.model.eval()
        with torch.no_grad():
            for i, batch in enumerate(data_stream):
                if i >= total:
                    break
                _ = self.model(batch.to(self.device))

        self._remove_hooks()
        self.quantizer.finalize()
        return self.quantizer

    # ------------------------------------------------------------------
    # Hook management
    # ------------------------------------------------------------------
    def _register_hooks(self):
        """Register forward hooks to capture layer inputs."""
        layer_names = set(
            name for name, _ in BaseQuantizer.find_quantizable_layers(self.model)
        )

        def _make_hook(name: str):
            def hook(module, inp, out):
                # inp[0] is the activation that feeds the weight matrix:
                # output = inp @ weight^T
                try:
                    self.quantizer.add_batch(name, inp[0].detach())
                except Exception as e:
                    logger.error(f"Error in hook for '{name}': {e}")
            return hook

        for full_name, module in self.model.named_modules():
            if full_name in layer_names:
                h = module.register_forward_hook(_make_hook(full_name))
                self._hooks.append(h)

    def _remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
