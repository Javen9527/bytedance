"""
=============================================================================
ONNX Runtime Backend — Cross-Platform Inference
=============================================================================

Reference:
    ONNX Runtime: https://onnxruntime.ai/

Targets: CPU (default), CUDA, OpenVINO (Intel), QNN (Qualcomm NPU),
         Core ML (Apple), TensorRT (NVIDIA).

Features:
    - Hardware abstraction via Execution Providers (EPs)
    - Graph optimization: constant folding, node fusion, layout optimization
    - INT8/FP16 quantization via ONNX quantization tools
    - Supported EPs: CPU, CUDA, TensorRT, OpenVINO, QNN, CoreML
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict, Optional, List
import os
import json
import warnings

from .base import InferenceBackend, BackendConfig

ONNX_BACKEND_CONFIG = BackendConfig(
    name="onnx",
    device="cpu",
    fp16_support=True,
    int8_support=True,
    int4_support=False,
    flash_attn_support=False,
    paged_attention_support=False,
    max_batch_size=8,
    max_seq_len=4096,
)


class ONNXBackend(InferenceBackend):
    """ONNX Runtime inference backend.

    Supports multiple Execution Providers for cross-platform deployment.

    Usage
    -----
    >>> backend = ONNXBackend()
    >>> backend.compile(model, export_path="./model.onnx")
    >>> output = backend.infer(input_ids)
    """

    def __init__(self, config: BackendConfig = None):
        super().__init__(config or ONNX_BACKEND_CONFIG)
        self._onnx_available = self._check_onnx()
        self._session = None
        self._export_path: Optional[str] = None

    @staticmethod
    def _check_onnx() -> bool:
        try:
            import onnxruntime
            return True
        except ImportError:
            return False

    def is_available(self) -> bool:
        return self._onnx_available

    def compile(
        self,
        model: nn.Module,
        export_path: Optional[str] = None,
        execution_providers: Optional[List[str]] = None,
        **kwargs,
    ) -> nn.Module:
        """Export model to ONNX and create inference session.

        Parameters
        ----------
        model : nn.Module
        export_path : str or None
            Path to save the ONNX model.
        execution_providers : list of str or None
            EPs to use. Default: ["CPUExecutionProvider"].
            Options: "CUDAExecutionProvider", "TensorrtExecutionProvider",
            "OpenVINOExecutionProvider", "QNNExecutionProvider",
            "CoreMLExecutionProvider".
        """
        if not self._onnx_available:
            warnings.warn(
                "ONNX Runtime not installed. Using fallback PyTorch mode. "
                "Install with: pip install onnxruntime onnx"
            )
            self._model = model
            self._compiled = True
            return model

        try:
            import onnx
            import onnxruntime as ort
        except ImportError:
            self._model = model
            self._compiled = True
            return model

        self._export_path = export_path or "model.onnx"

        # Export to ONNX
        model.eval()
        dummy_input = torch.randint(0, 1000, (1, 64), device="cpu")

        try:
            torch.onnx.export(
                model,
                dummy_input,
                self._export_path,
                input_names=["input_ids"],
                output_names=["logits"],
                dynamic_axes={
                    "input_ids": {0: "batch", 1: "sequence"},
                    "logits": {0: "batch", 1: "sequence"},
                },
                opset_version=17,
                do_constant_folding=True,
            )
        except Exception as e:
            warnings.warn(f"ONNX export failed ({e}), using PyTorch fallback.")
            self._model = model
            self._compiled = True
            return model

        # Create inference session
        providers = execution_providers or ["CPUExecutionProvider"]
        available_providers = ort.get_available_providers()
        effective_providers = [p for p in providers if p in available_providers]

        if not effective_providers:
            effective_providers = ["CPUExecutionProvider"]

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        sess_options.enable_mem_pattern = True
        sess_options.enable_cpu_mem_arena = True

        try:
            self._session = ort.InferenceSession(
                self._export_path,
                sess_options=sess_options,
                providers=effective_providers,
            )
        except Exception as e:
            warnings.warn(f"ONNX session creation failed ({e}), using PyTorch fallback.")
            self._model = model

        self._model = model
        self._compiled = True
        return model

    def infer(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        **kwargs,
    ) -> torch.Tensor:
        """Run inference via ONNX Runtime session."""
        if not self._compiled:
            raise RuntimeError("Call compile() first.")

        if self._session is not None:
            # ONNX Runtime inference
            ort_inputs = {
                "input_ids": input_ids.cpu().numpy(),
            }
            outputs = self._session.run(None, ort_inputs)
            return torch.from_numpy(outputs[0])

        # Fallback
        if self._model is not None:
            with torch.no_grad():
                output = self._model(input_ids)
                return output.logits if hasattr(output, "logits") else output

        return input_ids

    def export(self, path: str, **kwargs):
        """The ONNX model is already exported during compile()."""
        os.makedirs(path, exist_ok=True)
        config_path = os.path.join(path, "onnx_config.json")
        with open(config_path, "w") as f:
            json.dump({
                "export_path": self._export_path,
                "backend": "onnx",
            }, f, indent=2)
        print(f"  [ONNX] Config saved to {path}")

    def benchmark(
        self,
        sample_input: torch.Tensor,
        num_runs: int = 50,
    ) -> Dict[str, float]:
        result = super().benchmark(sample_input, num_runs)
        result["backend"] = "onnx"
        result["onnx_available"] = self._onnx_available
        return result

    def summary(self) -> str:
        base = super().summary()
        return f"{base}, onnx_available={self._onnx_available}"
