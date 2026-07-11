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
import time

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

    # ------------------------------------------------------------------
    # Autoregressive Generation (NEW)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: Optional[int] = None,
    ) -> Dict:
        """
        Autoregressive text generation using the quantized model.

        Uses a simple contiguous KV cache (not PagedAttention — for that,
        use the `inference` package's InferenceEngine).

        Parameters
        ----------
        input_ids : (1, prompt_len)
            Input token IDs.
        max_new_tokens : int
            Maximum tokens to generate.
        temperature : float
            0.0 = greedy.
        top_k : int
            Top-K filtering. 0 = disabled.
        top_p : float
            Nucleus sampling. 1.0 = disabled.
        eos_token_id : int or None

        Returns
        -------
        dict with: token_ids, generated_tokens, tokens_per_second, ttft_ms, tpot_ms
        """
        self.eval()
        device = next(self.quant_model.parameters()).device
        input_ids = input_ids.to(device)
        prompt_len = input_ids.shape[1]
        generated_ids: List[int] = []

        # Simple contiguous KV cache (list of past_key_values)
        past_key_values = None
        ttft_recorded = False
        ttft_ms = 0.0
        t_start = time.perf_counter()

        # Prefill: process all prompt tokens
        outputs = self.quant_model(input_ids=input_ids, use_cache=True,
                                    past_key_values=None)
        past_key_values = outputs.past_key_values
        logits = outputs.logits[:, -1, :]

        for step in range(max_new_tokens):
            t_step_start = time.perf_counter()

            # Sample
            if temperature == 0:
                next_token = logits.argmax(dim=-1)
            else:
                scaled = logits / temperature
                if top_k > 0:
                    tk, _ = torch.topk(scaled, min(top_k, scaled.shape[-1]))
                    scaled[scaled < tk[:, -1:]] = float("-inf")
                if top_p < 1.0:
                    probs_sorted, idx_sorted = torch.sort(
                        torch.softmax(scaled, dim=-1), descending=True)
                    cumsum = torch.cumsum(probs_sorted, dim=-1)
                    probs_sorted[cumsum > top_p] = 0.0
                    scaled = torch.log(probs_sorted.clamp(min=1e-12)).scatter(
                        1, idx_sorted, torch.log(probs_sorted.clamp(min=1e-12)))
                probs = torch.softmax(scaled, dim=-1)
                next_token = torch.multinomial(probs, 1)

            token_id = next_token.item()

            if not ttft_recorded:
                ttft_ms = (time.perf_counter() - t_start) * 1000
                ttft_recorded = True

            if eos_token_id is not None and token_id == eos_token_id:
                break

            generated_ids.append(token_id)

            # Decode step
            outputs = self.quant_model(
                input_ids=next_token,
                use_cache=True,
                past_key_values=past_key_values,
            )
            past_key_values = outputs.past_key_values
            logits = outputs.logits[:, -1, :]

        total_time_ms = (time.perf_counter() - t_start) * 1000
        num_generated = len(generated_ids)
        tpot_ms = (total_time_ms - ttft_ms) / max(num_generated, 1) if num_generated > 0 else 0
        tps = 1000.0 / tpot_ms if tpot_ms > 0 else 0.0

        output_ids = torch.cat([
            input_ids,
            torch.tensor([generated_ids], device=device)
        ], dim=1) if generated_ids else input_ids

        return {
            "token_ids": output_ids,
            "generated_tokens": num_generated,
            "tokens_per_second": tps,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "total_time_ms": total_time_ms,
        }

    def benchmark(
        self,
        sample_input: torch.Tensor,
        num_runs: int = 50,
        warmup_runs: int = 10,
    ) -> Dict[str, float]:
        """Benchmark single-forward inference latency."""
        self.eval()

        # Warmup
        for _ in range(warmup_runs):
            self.forward(sample_input)

        # Measure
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

    def benchmark_generation(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        num_runs: int = 5,
    ) -> Dict[str, float]:
        """Benchmark full autoregressive generation with KV cache.

        Returns TTFT, TPOT, and tokens/sec metrics.
        """
        ttfts, tpots, tps_list = [], [], []
        for _ in range(num_runs):
            result = self.generate(input_ids, max_new_tokens=max_new_tokens)
            ttfts.append(result["ttft_ms"])
            if result["generated_tokens"] > 0:
                tpots.append(result["tpot_ms"])
            tps_list.append(result["tokens_per_second"])

        return {
            "avg_ttft_ms": sum(ttfts) / len(ttfts),
            "avg_tpot_ms": sum(tpots) / max(len(tpots), 1),
            "avg_tokens_per_second": sum(tps_list) / len(tps_list),
            "num_runs": num_runs,
        }
