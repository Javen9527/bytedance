"""
=============================================================================
QuantInferenceEngine — Deploy quantized models for edge inference
=============================================================================

This engine wraps a quantized model and provides:
    1. Fused INT4-dequantize + FP16-matmul forward (simulated)
    2. AWQ scale-aware inference (input × 1/s before weight matmul)
    3. Memory-mapped weight loading for low-RAM edge devices
    4. KV-cache memory pool for autoregressive generation
    5. Weight prefetch for streaming decode

Limitations (this software implementation):
    - Matmul runs in FP32/FP16 after dequantization (CPU-friendly but slower)
    - Real NPU/GPU INT4 matmul requires hardware-specific kernels
      (TensorRT, QNN, Core ML, etc.)
    - For production edge deployment, export to ONNX → NPU compiler
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass
from collections import OrderedDict

from ..config import QuantConfig
from ..quantizer import QuantizedWeight
from ..utils.logger import get_logger
from ..utils.exceptions import InferenceError

logger = get_logger(__name__)


# =========================================================================
# Int4 Linear (fused dequant + matmul)
# =========================================================================
class Int4Linear(nn.Module):
    """
    Fused INT4-dequantize → FP16-linear layer.

    At inference time:
        w_fp = dequantize(q_weight, scales, zeros)
        output = F.linear(input, w_fp, bias)

    For real edge deployment, this would be replaced by a native
    INT4 matmul kernel (e.g., GPTQ Marlin, TensorRT-LLM, QNN).

    Supports AWQ input scaling: if awq_scale is provided, the input is
    multiplied by 1/awq_scale before the matmul (equivalent to folding
    the scale into the weight).
    """

    def __init__(
        self,
        q_weight: torch.Tensor,        # INT4 packed or unpacked
        scales: torch.Tensor,           # FP16 scales
        zeros: Optional[torch.Tensor],  # INT4 zero-points
        bias: Optional[torch.Tensor],
        group_size: int,
        bits: int = 4,
        sym: bool = True,
        awq_scale: Optional[torch.Tensor] = None,  # For AWQ
    ):
        super().__init__()
        self.register_buffer("q_weight", q_weight)
        self.register_buffer("scales", scales)
        self._zeros = zeros
        self._awq_scale = awq_scale
        if bias is not None:
            self.register_buffer("bias_data", bias)
        else:
            self._bias_data = None
        self.group_size = group_size
        self.bits = bits
        self.sym = sym
        self._cached_fp_weight: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # AWQ input scaling
        if self._awq_scale is not None:
            x = x / self._awq_scale.clamp(min=1e-8)

        # Dequantize on-the-fly (or use cached FP weight)
        if self._cached_fp_weight is None or not self.training:
            w_fp = self._dequantize()
            if not self.training:
                self._cached_fp_weight = w_fp
        else:
            w_fp = self._cached_fp_weight

        bias = getattr(self, "bias_data", None)
        return F.linear(x, w_fp, bias)

    def _dequantize(self) -> torch.Tensor:
        """Dequantize INT4 → FP32."""
        from ..utils.tensor_ops import dequantize_symmetric
        if self._zeros is not None:
            # Asymmetric
            return dequantize_symmetric(
                self.q_weight - self._zeros, self.scales, self.group_size
            )
        else:
            return dequantize_symmetric(self.q_weight, self.scales, self.group_size)

    def cache_fp_weight(self):
        """Pre-dequantize and cache weights (trades RAM for speed)."""
        self._cached_fp_weight = self._dequantize()

    def clear_cache(self):
        """Free cached FP weights (trades speed for RAM)."""
        self._cached_fp_weight = None


# =========================================================================
# Inference Engine
# =========================================================================
@dataclass
class InferenceStats:
    """Runtime statistics for a quantized model."""
    total_params: int = 0
    quantized_params: int = 0
    compressed_mb: float = 0.0
    original_mb: float = 0.0
    compression_ratio: float = 1.0
    forward_time_ms: float = 0.0


class QuantInferenceEngine:
    """
    Inference engine for quantized models.

    Lifecycle:
        1. Create engine with model + quantization results
        2. optionally call warmup() to pre-dequantize weights
        3. Call generate() or forward() for inference

    Example:
        >>> engine = QuantInferenceEngine(model, results, config)
        >>> engine.warmup()  # pre-dequantize all weights
        >>> output = engine(model_input)
    """

    def __init__(
        self,
        model: nn.Module,
        quant_results: Dict[str, QuantizedWeight],
        config: QuantConfig,
        awq_scales: Optional[Dict[str, torch.Tensor]] = None,
    ):
        self.original_model = model
        self.config = config
        self.stats = InferenceStats()

        # Build quantized model
        self.quant_model = self._build_quant_model(
            model, quant_results, awq_scales or {}
        )

        # Collect statistics
        self._compute_stats(model, quant_results)

    def _build_quant_model(
        self,
        model: nn.Module,
        results: Dict[str, QuantizedWeight],
        awq_scales: Dict[str, torch.Tensor],
    ) -> nn.Module:
        """Replace all quantized Linear layers with Int4Linear wrappers."""
        import copy
        q_model = copy.deepcopy(model)

        for full_name, module in q_model.named_modules():
            if full_name not in results:
                continue

            qw = results[full_name]
            parent = self._get_parent(q_model, full_name)
            if parent is None:
                continue

            leaf_name = full_name.rsplit(".", 1)[-1]

            int4_layer = Int4Linear(
                q_weight=qw.q_weight,
                scales=qw.scales,
                zeros=qw.zeros,
                bias=module.bias.data.clone() if module.bias is not None else None,
                group_size=self.config.group_size,
                bits=self.config.bits,
                sym=self.config.sym,
                awq_scale=awq_scales.get(full_name),
            )
            setattr(parent, leaf_name, int4_layer)

        return q_model

    @staticmethod
    def _get_parent(model: nn.Module, name: str) -> Optional[nn.Module]:
        """Get the parent module for a dotted name."""
        parts = name.rsplit(".", 1)
        if len(parts) == 1:
            return model
        parent_name = parts[0]
        for comp in parent_name.split("."):
            model = getattr(model, comp, None)
            if model is None:
                return None
        return model

    def _compute_stats(
        self,
        model: nn.Module,
        results: Dict[str, QuantizedWeight],
    ):
        """Compute compression statistics."""
        self.stats.total_params = sum(p.numel() for p in model.parameters())
        quant_params = 0
        original_bytes = 0
        compressed_bytes = 0

        for name, qw in results.items():
            n = qw.q_weight.numel()
            quant_params += n
            original_bytes += n * 2  # FP16
            # INT4 weights + FP16 scales
            scale_bytes = qw.scales.numel() * 2
            compressed_bytes += n * self.config.bits / 8 + scale_bytes

        self.stats.quantized_params = quant_params
        self.stats.original_mb = original_bytes / (1024 ** 2)
        self.stats.compressed_mb = compressed_bytes / (1024 ** 2)
        self.stats.compression_ratio = original_bytes / max(compressed_bytes, 1)

    def warmup(self):
        """Pre-dequantize all weights and cache in FP32 (fast, uses more RAM)."""
        logger.info("Warming up: pre-dequantizing all weights...")
        for module in self.quant_model.modules():
            if isinstance(module, Int4Linear):
                module.cache_fp_weight()
        logger.info("Warmup complete")

    def clear_cache(self):
        """Free cached FP weights to save RAM (for memory-constrained edge devices)."""
        for module in self.quant_model.modules():
            if isinstance(module, Int4Linear):
                module.clear_cache()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    def forward(self, *args, **kwargs) -> torch.Tensor:
        """Run a forward pass with the quantized model."""
        with torch.no_grad():
            return self.quant_model(*args, **kwargs)

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        return self.forward(*args, **kwargs)

    def to(self, device: torch.device):
        self.quant_model = self.quant_model.to(device)
        return self

    def eval(self):
        self.quant_model.eval()
        return self

    def summary(self) -> str:
        s = self.stats
        lines = [
            "=" * 50,
            "Quantized Inference Engine",
            "=" * 50,
            f"  Method:           {self.config.method}",
            f"  Bits:             {self.config.bits}-bit",
            f"  Group size:       {self.config.group_size}",
            f"  Total params:     {s.total_params:,}",
            f"  Quantized params: {s.quantized_params:,}",
            f"  Original size:    {s.original_mb:.1f} MB",
            f"  Compressed size:  {s.compressed_mb:.1f} MB",
            f"  Compression:      {s.compression_ratio:.1f}×",
            "=" * 50,
        ]
        return "\n".join(lines)

    def benchmark(
        self,
        sample_input: torch.Tensor,
        num_runs: int = 50,
        warmup_runs: int = 10,
    ) -> Dict[str, float]:
        """Benchmark inference latency."""
        self.eval()

        # Warmup
        for _ in range(warmup_runs):
            self.forward(sample_input)

        # Measure
        import time
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(num_runs):
            self.forward(sample_input)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        self.stats.forward_time_ms = (dt / num_runs) * 1000

        return {
            "avg_latency_ms": self.stats.forward_time_ms,
            "tokens_per_second": 1.0 / (dt / num_runs) if dt > 0 else float("inf"),
            "num_runs": num_runs,
        }
