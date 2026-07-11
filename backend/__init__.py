"""
=============================================================================
ByteDance Backend — Hardware-Specific Inference Backends
=============================================================================

Provides abstract and concrete backends for different deployment targets:
    - torch:   Pure PyTorch (CPU/CUDA) with all acceleration techniques
    - tensorrt: NVIDIA TensorRT-LLM — Jetson/GPU optimized
    - onnx:    ONNX Runtime — cross-platform (CPU, CUDA, OpenVINO, QNN, CoreML)
"""

from .base import InferenceBackend, BackendConfig
from .torch_backend import TorchBackend, TORCH_BACKEND_CONFIG
from .tensorrt import TensorRTBackend, TRT_BACKEND_CONFIG
from .onnx import ONNXBackend, ONNX_BACKEND_CONFIG

__all__ = [
    "InferenceBackend", "BackendConfig",
    "TorchBackend", "TORCH_BACKEND_CONFIG",
    "TensorRTBackend", "TRT_BACKEND_CONFIG",
    "ONNXBackend", "ONNX_BACKEND_CONFIG",
]
