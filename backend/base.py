"""
=============================================================================
Backend Abstraction — Hardware-Specific Inference Backends
=============================================================================

Abstract base class for hardware backend implementations, providing
a uniform interface across different deployment targets.

Supported Backends:
    - torch:   Pure PyTorch (CPU/CUDA) — reference implementation
    - tensorrt: NVIDIA TensorRT-LLM — Jetson/GPU optimized
    - onnx:    ONNX Runtime — cross-platform (CPU, CUDA, OpenVINO, QNN)
    - llama_cpp: llama.cpp GGUF — CPU/NPU optimized
"""

from __future__ import annotations

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple, Any
from dataclasses import dataclass
import time


@dataclass
class BackendConfig:
    """Hardware backend configuration.

    Attributes
    ----------
    name : str
        Backend identifier.
    device : str
        PyTorch device string.
    fp16_support : bool
    int8_support : bool
    int4_support : bool
    flash_attn_support : bool
    paged_attention_support : bool
    max_batch_size : int
    max_seq_len : int
    """
    name: str
    device: str = "cpu"
    fp16_support: bool = False
    int8_support: bool = False
    int4_support: bool = False
    flash_attn_support: bool = False
    paged_attention_support: bool = False
    max_batch_size: int = 1
    max_seq_len: int = 2048


class InferenceBackend(ABC):
    """Abstract interface for hardware inference backends.

    Lifecycle
    ---------
    1. __init__(config)
    2. compile(model)   — optimize and compile model for target hardware
    3. warmup()         — pre-allocate, warm up kernels
    4. infer(inputs)    — run inference
    5. benchmark()      — measure performance
    6. export(path)     — export for deployment
    """

    def __init__(self, config: BackendConfig):
        self.config = config
        self._model: Optional[nn.Module] = None
        self._compiled: bool = False

    @abstractmethod
    def compile(self, model: nn.Module, **kwargs) -> nn.Module:
        """Optimize and compile model for this backend."""
        ...

    @abstractmethod
    def infer(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        **kwargs,
    ) -> torch.Tensor:
        """Run inference on compiled model."""
        ...

    @abstractmethod
    def export(self, path: str, **kwargs):
        """Export compiled model for deployment."""
        ...

    def warmup(self, sample_input: torch.Tensor):
        """Warm up the backend with a sample input."""
        self.infer(sample_input, max_new_tokens=1)

    def benchmark(
        self,
        sample_input: torch.Tensor,
        num_runs: int = 50,
    ) -> Dict[str, float]:
        """Benchmark inference latency."""
        # Warmup
        for _ in range(5):
            self.infer(sample_input, max_new_tokens=1)

        # Measure
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(num_runs):
            self.infer(sample_input, max_new_tokens=1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        dt = (time.perf_counter() - t0) / num_runs * 1000
        return {"avg_latency_ms": dt, "num_runs": num_runs}

    def summary(self) -> str:
        return (
            f"{self.__class__.__name__}(device={self.config.device}, "
            f"fp16={self.config.fp16_support}, int4={self.config.int4_support})"
        )

    def __repr__(self) -> str:
        return self.summary()
