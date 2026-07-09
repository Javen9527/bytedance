"""
=============================================================================
Base Quantizer — abstract interface for all quantization methods
=============================================================================
"""

from __future__ import annotations

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Tuple, Dict, Optional, Iterator, NamedTuple
from dataclasses import dataclass

from .config import QuantConfig
from .utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
class QuantizedWeight(NamedTuple):
    """Packed quantized weight representation ready for inference.

    Attributes
    ----------
    q_weight : torch.Tensor
        Packed INT4 weights (uint8 with two INT4 per byte).
        Shape: (out_features, in_features // 2) for GPTQ-style packing,
        or (out_features // 8, in_features) for AWQ-style packing.
    scales : torch.Tensor
        Per-group FP16 scales.
        Shape: (out_features, in_features // group_size).
    zeros : torch.Tensor
        Per-group INT4 zero-points packed the same way as q_weight.
        Shape: same as q_weight. None if symmetric.
    g_idx : torch.Tensor or None
        Group index for act-order reordering (GPTQ only).
        Shape: (in_features,) or None.
    scale_type : str
        "tensor" | "channel" | "group".
    """

    q_weight: torch.Tensor
    scales: torch.Tensor
    zeros: Optional[torch.Tensor]
    g_idx: Optional[torch.Tensor] = None
    scale_type: str = "group"


@dataclass
class LayerInfo:
    """Metadata for one linear layer during quantization."""
    name: str
    module: nn.Linear
    in_features: int
    out_features: int
    weight_shape: Tuple[int, int]
    is_attention: bool = False
    is_mlp: bool = False


# ---------------------------------------------------------------------------
# Base quantizer
# ---------------------------------------------------------------------------
class BaseQuantizer(ABC):
    """
    Abstract base for all weight quantizers.

    Lifecycle
    ---------
    1. __init__  — attach to model, register hooks
    2. add_batch — stream calibration activations (may be called many times)
    3. finalize  — compute quantization parameters (Hessian, scales, ...)
    4. quantize  — produce QuantizedWeight for each layer
    5. pack      — produce deployment-ready packed tensors
    """

    def __init__(self, config: QuantConfig):
        self.config = config.freeze() or config
        self._named_layers: Dict[str, LayerInfo] = {}
        self._hook_handles = []
        self._calibrated = False
        self._quantized = False
        self._num_samples = 0

    # ------------------------------------------------------------------
    # Layer registration
    # ------------------------------------------------------------------
    def register_layers(self, layers: Iterator[Tuple[str, nn.Linear]]):
        """Register linear layers for quantization.

        Parameters
        ----------
        layers : iterator of (name, nn.Linear)
        """
        for name, module in layers:
            info = LayerInfo(
                name=name,
                module=module,
                in_features=module.in_features,
                out_features=module.out_features,
                weight_shape=(module.out_features, module.in_features),
                is_attention=("attn" in name.lower() or "attention" in name.lower()),
                is_mlp=("mlp" in name.lower() or "ffn" in name.lower()),
            )
            self._named_layers[name] = info
            self._on_layer_registered(info)
        logger.info(f"Registered {len(self._named_layers)} layers for quantization")

    def _on_layer_registered(self, info: LayerInfo):
        """Hook called for each registered layer. Override to set up per-layer state."""
        pass

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------
    @abstractmethod
    def add_batch(self, name: str, inp: torch.Tensor):
        """Accumulate calibration statistics for one layer.

        Called once per layer per calibration batch. The input `inp` is the
        activation tensor that feeds into this layer's weight matrix:
        Y = X @ W^T  →  inp = X, shape (batch*seq_len, in_features).

        Parameters
        ----------
        name : str
            Layer name as registered.
        inp : torch.Tensor
            Input activations, shape (N, in_features) or (batch, seq, in_features).
        """
        ...

    def finalize(self):
        """Called after all calibration batches have been added.

        Compute derived quantities (Hessian inverse, AWQ scales, etc.)
        that depend on the full calibration set.
        """
        self._calibrated = True
        logger.info("Calibration finalized")

    # ------------------------------------------------------------------
    # Quantization
    # ------------------------------------------------------------------
    @abstractmethod
    def quantize(self) -> Dict[str, QuantizedWeight]:
        """Execute quantization for all registered layers.

        Returns
        -------
        Dict[str, QuantizedWeight]
            Quantized weight tensors keyed by layer name.
        """
        ...

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    @staticmethod
    def find_quantizable_layers(
        model: nn.Module,
        include_patterns: Optional[list] = None,
        exclude_patterns: Optional[list] = None,
    ) -> Iterator[Tuple[str, nn.Linear]]:
        """Discover quantizable Linear layers in a model.

        Parameters
        ----------
        model : nn.Module
        include_patterns : list of str, optional
            Only include layers whose name contains any of these patterns.
        exclude_patterns : list of str, optional
            Skip layers whose name contains any of these patterns.
            Default: ['lm_head', 'embed'].

        Yields
        ------
        (name, module) for each quantizable nn.Linear.
        """
        if exclude_patterns is None:
            exclude_patterns = ["lm_head", "embed", "rotary", "norm", "ln_"]

        for full_name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue

            # Skip excluded patterns
            if any(p in full_name.lower() for p in exclude_patterns):
                continue

            # Apply include filter if specified
            if include_patterns is not None:
                if not any(p in full_name.lower() for p in include_patterns):
                    continue

            yield full_name, module

    @property
    def num_layers(self) -> int:
        return len(self._named_layers)

    @property
    def num_samples(self) -> int:
        return self._num_samples

    def remove_hooks(self):
        """Clean up forward hooks."""
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"layers={self.num_layers}, "
            f"method={self.config.method}, "
            f"bits={self.config.bits}, "
            f"group_size={self.config.group_size}, "
            f"calibrated={self._calibrated})"
        )
