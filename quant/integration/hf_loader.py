"""
=============================================================================
HuggingFace Integration — load, quantize, save, and deploy HF models
=============================================================================

Supported model families:
    - LLaMA / LLaMA 2/3/4
    - Mistral
    - Qwen / Qwen2 / Qwen3
    - Phi-3 / Phi-4
    - Gemma / Gemma 2
    - Any model using nn.Linear for attention and MLP projections

Workflow:
    load_calibration_model()   → model + tokenizer
    quantize_hf_model()        → quantized model + results dict
    save_quantized_model()     → safetensors with quant config
    load_quantized_model()     → ready for inference
"""

from __future__ import annotations

import torch
import torch.nn as nn
import json
import os
from typing import Dict, Optional, Tuple, List, Union
from pathlib import Path
from dataclasses import asdict

from ..config import QuantConfig
from ..quantizer import BaseQuantizer, QuantizedWeight
from ..gptq.quantizer import GPTQQuantizer
from ..awq.quantizer import AWQQuantizer
from ..calibration.dataset import load_calibration_data
from ..calibration.pipeline import CalibrationPipeline
from ..inference.engine import QuantInferenceEngine
from ..utils.logger import get_logger
from ..utils.exceptions import ModelNotSupportedError, QuantizationError

logger = get_logger(__name__)

# Registry of supported model architectures and their Linear layer patterns
SUPPORTED_ARCHITECTURES = {
    "llama": {"include": ["proj", "gate", "up", "down", "q_proj", "k_proj", "v_proj", "o_proj"]},
    "mistral": {"include": ["proj", "gate", "up", "down", "q_proj", "k_proj", "v_proj", "o_proj"]},
    "qwen": {"include": ["proj", "gate", "up", "down", "q_proj", "k_proj", "v_proj", "o_proj"]},
    "phi": {"include": ["proj", "fc", "qkv", "gate", "up", "down"]},
    "gemma": {"include": ["proj", "gate", "up", "down", "q_proj", "k_proj", "v_proj", "o_proj"]},
    "nemotron": {"include": ["proj", "gate", "up", "down", "q_proj", "k_proj", "v_proj", "o_proj"]},
}


# =========================================================================
# Model loading
# =========================================================================
def load_calibration_model(
    model_id: str,
    device_map: str = "auto",
    torch_dtype: torch.dtype = torch.float16,
    attn_implementation: str = "eager",
) -> Tuple[nn.Module, object]:
    """
    Load a HuggingFace model and tokenizer for calibration.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID (e.g., "meta-llama/Llama-2-7b-hf").
    device_map : str
        "auto" for multi-GPU, "cpu" for CPU-only calibration.
    torch_dtype : torch.dtype
        Model dtype (float16 recommended for GPU, float32 for CPU).
    attn_implementation : str
        "eager" (needed for hook-based calibration), "sdpa", "flash_attention_2".

    Returns
    -------
    model : nn.Module
    tokenizer : PreTrainedTokenizer
    """
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        raise ImportError("pip install transformers to use HF integration")

    logger.info(f"Loading model: {model_id}")

    # Detect architecture
    config = _get_model_config(model_id)
    arch = getattr(config, "model_type", "unknown")
    if arch not in SUPPORTED_ARCHITECTURES:
        logger.warning(
            f"Architecture '{arch}' not in tested list. "
            f"Will attempt to quantize all Linear layers."
        )

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map=device_map,
        torch_dtype=torch_dtype,
        attn_implementation=attn_implementation,
        trust_remote_code=True,
    )
    model.eval()

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Estimate model size
    total_params = sum(p.numel() for p in model.parameters())
    total_gb = total_params * torch_dtype.itemsize / (1024 ** 3)
    logger.info(f"Model loaded: {total_params/1e9:.1f}B params, ~{total_gb:.1f} GB")

    return model, tokenizer


def _get_model_config(model_id: str):
    """Get model config without loading weights."""
    try:
        from transformers import AutoConfig
        return AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    except Exception:
        return type("Config", (), {"model_type": "unknown"})()


# =========================================================================
# Quantize
# =========================================================================
def quantize_hf_model(
    model_or_id: Union[str, nn.Module],
    config: QuantConfig = None,
    tokenizer=None,
    device: torch.device = None,
    save_path: Optional[str] = None,
) -> Dict:
    """
    End-to-end quantization of a HuggingFace model.

    This is the main entry point. It handles:
        1. Model/tokenizer loading (if a string ID is passed)
        2. Auto method selection (GPTQ vs AWQ)
        3. Calibration
        4. Quantization
        5. Optional saving

    Parameters
    ----------
    model_or_id : str or nn.Module
        HuggingFace model ID or pre-loaded model.
    config : QuantConfig
        Quantization configuration.
    tokenizer : optional
        Required if model_or_id is an nn.Module.
    device : torch.device, optional
    save_path : str, optional
        If provided, save the quantized model to disk.

    Returns
    -------
    dict with keys:
        - "model": quantized nn.Module
        - "results": Dict[str, QuantizedWeight]
        - "engine": QuantInferenceEngine
        - "config": QuantConfig
        - "error_report": dict
    """
    if config is None:
        config = QuantConfig()

    # Resolve model
    if isinstance(model_or_id, str):
        model, tokenizer = load_calibration_model(model_or_id)
        model_id = model_or_id
    else:
        model = model_or_id
        model_id = "custom"
        if tokenizer is None:
            raise ValueError("tokenizer is required when passing a pre-loaded model")

    if device is not None:
        model = model.to(device)

    # Auto-select method based on config and model size
    if config.method == "auto":
        config = _auto_select_method(model, config)

    logger.info(config.summary())

    # Load calibration data
    calib_data = load_calibration_data(config, tokenizer)

    # Create quantizer
    quantizer = _create_quantizer(config)

    # Calibrate
    pipeline = CalibrationPipeline(model, quantizer, config, device)
    quantizer = pipeline.calibrate(calib_data, progress=True)

    # Quantize
    results = quantizer.quantize()

    # Build inference engine
    awq_scales = {}
    if isinstance(quantizer, AWQQuantizer) and not config.fold_scales:
        for name, state in quantizer._states.items():
            awq_scales[name] = state.best_scales

    engine = QuantInferenceEngine(model, results, config, awq_scales)

    # AWQ scale folding (if enabled)
    if isinstance(quantizer, AWQQuantizer) and config.fold_scales:
        _try_auto_fold(quantizer, model)

    # Compute error report
    error_report = _compute_error_report(model, engine, calib_data[:4])

    # Save if requested
    if save_path is not None:
        save_quantized_model(save_path, results, config, model_id)

    logger.info("Quantization complete!")
    logger.info(engine.summary())

    return {
        "model": engine.quant_model,
        "results": results,
        "engine": engine,
        "config": config,
        "error_report": error_report,
    }


def _auto_select_method(model: nn.Module, config: QuantConfig) -> QuantConfig:
    """Auto-select between GPTQ and AWQ based on model characteristics."""
    total_params = sum(p.numel() for p in model.parameters())
    # For very small models (< 1B), AWQ is often sufficient and faster
    # For larger models, GPTQ's Hessian approach may be worth the cost
    if total_params > 2_000_000_000:  # > 2B
        logger.info("Auto-selecting GPTQ (model > 2B params)")
        return config.copy(method="gptq")
    else:
        logger.info("Auto-selecting AWQ (model ≤ 2B params)")
        return config.copy(method="awq")


def _create_quantizer(config: QuantConfig) -> BaseQuantizer:
    """Factory: create the appropriate quantizer instance."""
    if config.method == "gptq":
        return GPTQQuantizer(config)
    elif config.method == "awq":
        return AWQQuantizer(config)
    else:
        raise QuantizationError(f"Unknown method: {config.method}")


def _try_auto_fold(quantizer: AWQQuantizer, model: nn.Module):
    """Attempt automatic scale folding for AWQ."""
    # Auto-detect consecutive layer pairs
    layer_pairs = {}
    linear_layers = list(BaseQuantizer.find_quantizable_layers(model))
    for i in range(len(linear_layers) - 1):
        cur_name = linear_layers[i][0]
        next_name = linear_layers[i + 1][0]
        cur_linear = linear_layers[i][1]
        # If current layer's out_features matches next layer's in_features, fold
        if cur_linear.out_features == linear_layers[i + 1][1].in_features:
            layer_pairs[next_name] = cur_name

    if layer_pairs:
        logger.info(f"Auto-folding AWQ scales: {len(layer_pairs)} pairs")
        quantizer.fold_scales(model, layer_pairs)


def _compute_error_report(
    model: nn.Module,
    engine: QuantInferenceEngine,
    calib_data: torch.Tensor,
) -> Dict:
    """Compute per-layer and end-to-end reconstruction errors."""
    report = {"per_layer": {}, "end_to_end": {}}
    with torch.no_grad():
        for i in range(min(calib_data.shape[0], 4)):
            inp = calib_data[i:i + 1]
            out_orig = model(inp)
            out_quant = engine(inp)
            mae = (out_quant - out_orig).abs().mean().item()
            cos = torch.nn.functional.cosine_similarity(
                out_orig.flatten().float(),
                out_quant.flatten().float(),
                dim=0,
            ).item()
            report["end_to_end"][f"sample_{i}"] = {"mae": mae, "cosine_sim": cos}
    return report


# =========================================================================
# Save / Load
# =========================================================================
def save_quantized_model(
    save_dir: str,
    results: Dict[str, QuantizedWeight],
    config: QuantConfig,
    model_id: str = "unknown",
):
    """
    Save quantized weights in safetensors format.

    Directory structure:
        save_dir/
        ├── model.safetensors        # Packed INT4 weights + scales
        ├── quant_config.json        # Quantization parameters
        └── model_info.json          # Source model metadata
    """
    os.makedirs(save_dir, exist_ok=True)

    # Collect tensors
    state_dict = {}
    for name, qw in results.items():
        safe_name = name.replace(".", "_")
        state_dict[f"{safe_name}.qweight"] = qw.q_weight
        state_dict[f"{safe_name}.scales"] = qw.scales
        if qw.zeros is not None:
            state_dict[f"{safe_name}.zeros"] = qw.zeros
        if qw.g_idx is not None:
            state_dict[f"{safe_name}.g_idx"] = qw.g_idx

    # Save weights
    try:
        from safetensors.torch import save_file
        save_file(state_dict, os.path.join(save_dir, "model.safetensors"))
    except ImportError:
        logger.warning("safetensors not available, falling back to torch.save")
        torch.save(state_dict, os.path.join(save_dir, "model.pt"))

    # Save config
    config_json = {
        "bits": config.bits,
        "group_size": config.group_size,
        "sym": config.sym,
        "method": config.method,
        "desc_act": config.desc_act,
    }
    with open(os.path.join(save_dir, "quant_config.json"), "w") as f:
        json.dump(config_json, f, indent=2)

    # Save model info
    with open(os.path.join(save_dir, "model_info.json"), "w") as f:
        json.dump({
            "source_model": model_id,
            "quantizer_version": "bytedance_quant v1.0.0",
            "num_layers": len(results),
        }, f, indent=2)

    logger.info(f"Quantized model saved to {save_dir}")


def load_quantized_model(
    load_dir: str,
    original_model_id: str = None,
    device: torch.device = None,
) -> Tuple[nn.Module, Dict[str, QuantizedWeight], QuantConfig]:
    """
    Load a previously saved quantized model.

    Parameters
    ----------
    load_dir : str
        Directory containing model.safetensors and quant_config.json.
    original_model_id : str, optional
        HuggingFace model ID for the original architecture.
        Required if you want to reconstruct the full model for inference.
    device : torch.device, optional

    Returns
    -------
    model : nn.Module or None
        The quantized model ready for inference (if original_model_id provided).
    results : Dict[str, QuantizedWeight]
        Quantized weight tensors.
    config : QuantConfig
        Quantization configuration.
    """
    # Load config
    with open(os.path.join(load_dir, "quant_config.json"), "r") as f:
        cfg_json = json.load(f)
    config = QuantConfig(**cfg_json)

    # Load weights
    weights_path = os.path.join(load_dir, "model.safetensors")
    if os.path.exists(weights_path):
        try:
            from safetensors.torch import load_file
            state_dict = load_file(weights_path)
        except ImportError:
            state_dict = torch.load(weights_path, map_location="cpu")
    else:
        state_dict = torch.load(
            os.path.join(load_dir, "model.pt"), map_location="cpu"
        )

    # Reconstruct QuantizedWeight objects
    results = {}
    layer_names = set()
    for key in state_dict:
        base = key.rsplit(".", 1)[0]
        layer_names.add(base)

    for name in sorted(layer_names):
        safe_name = name.replace("_", ".")
        results[safe_name] = QuantizedWeight(
            q_weight=state_dict[f"{name}.qweight"],
            scales=state_dict[f"{name}.scales"],
            zeros=state_dict.get(f"{name}.zeros"),
            g_idx=state_dict.get(f"{name}.g_idx"),
        )

    # Rebuild model if original architecture is provided
    model = None
    if original_model_id is not None:
        orig_model, _ = load_calibration_model(original_model_id, device_map="cpu")
        engine = QuantInferenceEngine(orig_model, results, config)
        model = engine.quant_model
        if device is not None:
            model = model.to(device)

    logger.info(f"Loaded {len(results)} quantized layers from {load_dir}")
    return model, results, config
