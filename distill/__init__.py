"""
=============================================================================
ByteDance Distill — Industrial-Grade LLM Knowledge Distillation Toolkit
=============================================================================

Target:    Compress 7B LLMs → ~4B student models via knowledge distillation
Methods:   Logit-KD, Feature-KD, Minitron (prune+distill), daDPO, SODA
Pipeline:  Calibrate → Prune → Distill → Evaluate

Core Techniques:
    Logit-KD    — KL divergence on output logits (Hinton et al., 2015)
    Feature-KD  — Hidden state + attention map alignment (various)
    Minitron    — Structured pruning + logit distillation (NVIDIA, NeurIPS 2025)
    daDPO       — Distribution-aware DPO distillation (ACL 2025)
    SODA        — Self-paced corrective KD (FSE 2025)

Quick Start:
    >>> from bytedance_distill import DistillConfig, distill_model
    >>> config = DistillConfig(method="logit_kd", temperature=3.0, alpha=0.7)
    >>> student = distill_model("meta-llama/Llama-2-7b-hf", config)
"""

from .config import DistillConfig
from .base import BaseDistiller, StudentInfo, DistillOutput
from .logit_kd.distiller import LogitKDDistiller
from .feature_kd.distiller import FeatureKDDistiller
from .minitron.pruner import MinitronPruner, PruningConfig
from .minitron.distiller import MinitronDistiller
from .advanced.dadpo import daDPODistiller
from .advanced.soda import SODADistiller
from .training.trainer import DistillTrainer
from .training.loss import CompositeLoss, KLLoss, FeatureLoss, AttentionLoss
from .training.lora_utils import inject_lora, merge_lora, get_lora_state_dict
from .integration.hf_loader import (
    load_teacher_student,
    save_distilled_model,
    load_distilled_model,
)
from .utils.logger import setup_logger, get_logger

__version__ = "1.1.0"
__all__ = [
    "DistillConfig", "BaseDistiller", "StudentInfo", "DistillOutput",
    "LogitKDDistiller", "FeatureKDDistiller",
    "MinitronPruner", "PruningConfig", "MinitronDistiller",
    "daDPODistiller", "SODADistiller",
    "DistillTrainer", "CompositeLoss", "KLLoss", "FeatureLoss", "AttentionLoss",
    "inject_lora", "merge_lora", "get_lora_state_dict",
    "load_teacher_student", "save_distilled_model", "load_distilled_model",
    "distill_model",
    "setup_logger", "get_logger",
]


def distill_model(teacher_id: str, config: "DistillConfig", **kwargs):
    """One-shot model distillation entry point.

    Parameters
    ----------
    teacher_id : str
        HuggingFace model ID for the teacher (e.g., "meta-llama/Llama-2-7b-hf").
    config : DistillConfig
        Full distillation configuration.
    **kwargs
        Passed to distill_hf_model: train_data, eval_data, device.

    Returns
    -------
    dict with keys: student, distiller, trainer, config, metrics.
    """
    from .integration.hf_loader import distill_hf_model
    return distill_hf_model(teacher_id, config, **kwargs)
