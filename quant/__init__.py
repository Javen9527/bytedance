"""
=============================================================================
ByteDance Quant — Industrial-Grade LLM Weight-Only Quantization Toolkit
=============================================================================

Target:    Compress 7B LLMs → ~4B chips with minimal accuracy loss
Methods:   GPTQ (Hessian-based) + AWQ (Activation-aware)
Formats:   INT4 weight-only with group-wise quantization
Pipeline:  Calibrate → Quantize → Pack → Infer

Quick Start:
    >>> from bytedance_quant import QuantConfig, quantize_model
    >>> config = QuantConfig(method="gptq", bits=4, group_size=128)
    >>> model = quantize_model("meta-llama/Llama-2-7b-hf", config)
    >>> output = model.generate("Hello, world!")
"""

from .config import QuantConfig
from .quantizer import BaseQuantizer
from .gptq.quantizer import GPTQQuantizer
from .awq.quantizer import AWQQuantizer
from .inference.engine import QuantInferenceEngine
from .integration.hf_loader import (
    load_calibration_model,
    quantize_hf_model,
    save_quantized_model,
    load_quantized_model,
)
from .utils.logger import setup_logger, get_logger

__version__ = "1.0.0"
__all__ = [
    "QuantConfig",
    "BaseQuantizer",
    "GPTQQuantizer",
    "AWQQuantizer",
    "QuantInferenceEngine",
    "load_calibration_model",
    "quantize_hf_model",
    "save_quantized_model",
    "load_quantized_model",
    "setup_logger",
    "get_logger",
]


def quantize_model(model_path: str, config: "QuantConfig", **kwargs):
    """One-shot model quantization entry point."""
    return quantize_hf_model(model_path, config, **kwargs)
