"""
=============================================================================
HuggingFace Integration — Teacher/Student loading, KD, save/load
=============================================================================
"""

from __future__ import annotations

import torch
import torch.nn as nn
import os
import json
from typing import Dict, Optional, Tuple, Union
from pathlib import Path

from ..config import DistillConfig
from ..logit_kd.distiller import LogitKDDistiller
from ..feature_kd.distiller import FeatureKDDistiller
from ..minitron.distiller import MinitronDistiller
from ..advanced.dadpo import daDPODistiller
from ..advanced.soda import SODADistiller
from ..training.trainer import DistillTrainer
from ..utils.logger import get_logger, ProgressBar

logger = get_logger(__name__)


def load_teacher_student(
    teacher_id: str,
    config: DistillConfig,
    device_map: str = "auto",
) -> Tuple[nn.Module, nn.Module, object]:
    """
    Load teacher and student models from HuggingFace.

    The student is either:
        - A pre-existing smaller model (config.student_model_id)
        - A structurally pruned version of the teacher (Minitron)
        - A fresh small model with the same architecture
    """
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
    except ImportError:
        raise ImportError("pip install transformers to use HF integration")

    # Resolve dtype from config
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    torch_dtype = dtype_map.get(config.dtype, torch.float16)

    logger.info(f"Loading teacher: {teacher_id}")
    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_id,
        device_map=device_map,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    )

    # Load/create student
    if config.student_model_id:
        logger.info(f"Loading student: {config.student_model_id}")
        student = AutoModelForCausalLM.from_pretrained(
            config.student_model_id,
            device_map=device_map,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
        )
    elif config.method == "minitron":
        # Student will be created by pruning teacher
        student = None
        logger.info("Student will be created by pruning the teacher (Minitron)")
    else:
        # Create a fresh student with reduced dimensions
        teacher_cfg = teacher.config
        student_cfg = AutoConfig.from_pretrained(teacher_id, trust_remote_code=True)
        # Reduce dimensions for student
        if hasattr(student_cfg, "num_hidden_layers"):
            student_cfg.num_hidden_layers = max(4, student_cfg.num_hidden_layers * 2 // 3)
        if hasattr(student_cfg, "intermediate_size"):
            student_cfg.intermediate_size = student_cfg.intermediate_size // 2
        if hasattr(student_cfg, "hidden_size"):
            student_cfg.hidden_size = max(256, int(student_cfg.hidden_size * 0.75))
        # Round to nearest 64 (minimum 64 to avoid zero)
        for attr in ["hidden_size", "intermediate_size"]:
            if hasattr(student_cfg, attr):
                val = getattr(student_cfg, attr)
                setattr(student_cfg, attr, max(64, (val // 64) * 64))

        logger.info(f"Creating fresh student with config: {student_cfg}")
        student = AutoModelForCausalLM.from_config(
            student_cfg, trust_remote_code=True
        )

    tokenizer = AutoTokenizer.from_pretrained(teacher_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return teacher, student, tokenizer


def distill_hf_model(
    teacher_id: str,
    config: DistillConfig = None,
    train_data: Optional[torch.Tensor] = None,
    eval_data: Optional[torch.Tensor] = None,
    device: torch.device = None,
) -> Dict:
    """
    End-to-end distillation of a HuggingFace model.

    Returns
    -------
    dict with keys: "student", "distiller", "trainer", "config", "metrics"
    """
    if config is None:
        config = DistillConfig()

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(config.summary())

    # Load models
    teacher, student, tokenizer = load_teacher_student(teacher_id, config)

    # Create distiller
    distiller = _create_distiller(config)
    distiller.register_teacher(teacher)
    if student is not None:
        distiller.register_student(student)

    # For Minitron: prune teacher to create student
    if config.method == "minitron" and student is None:
        # Create minimal calibration loader
        calib_data = _make_calib_data(train_data, tokenizer, config, 32)
        calib_loader = DistillTrainer.make_dataloader(calib_data, config)
        distiller.prune_teacher(calib_loader)

    # Prepare data
    if train_data is None:
        train_data = _make_calib_data(None, tokenizer, config, config.num_calibration_samples)
    if eval_data is None:
        eval_data = _make_calib_data(None, tokenizer, config, config.num_calibration_samples // 10)

    train_loader = DistillTrainer.make_dataloader(
        train_data, config,
        attention_mask=_make_mask(train_data, tokenizer),
        labels=train_data.clone(),
    )
    eval_loader = DistillTrainer.make_dataloader(
        eval_data, config,
        attention_mask=_make_mask(eval_data, tokenizer),
        labels=eval_data.clone(),
    )

    # Train
    trainer = DistillTrainer(distiller, config, device)
    metrics = trainer.train(
        train_loader, eval_loader,
        num_steps=config.max_training_steps,
        checkpoint_dir=config.output_dir,
    )

    # Save
    save_distilled_model(
        distiller.get_student(), tokenizer, config,
        os.path.join(config.output_dir, "final"),
    )

    return {
        "student": distiller.get_student(),
        "distiller": distiller,
        "trainer": trainer,
        "config": config,
        "metrics": metrics,
    }


def _create_distiller(config: DistillConfig):
    """Factory for distiller instances."""
    registry = {
        "logit_kd": LogitKDDistiller,
        "feature_kd": FeatureKDDistiller,
        "minitron": MinitronDistiller,
        "dadpo": daDPODistiller,
        "soda": SODADistiller,
        "hybrid": FeatureKDDistiller,  # Most comprehensive
    }
    cls = registry.get(config.method, LogitKDDistiller)
    return cls(config)


def _make_calib_data(
    data: Optional[torch.Tensor],
    tokenizer,
    config: DistillConfig,
    nsamples: int,
) -> torch.Tensor:
    """Create or reuse calibration data."""
    if data is not None:
        return data[:nsamples]
    # Generate random data for testing
    logger.warning(
        "No calibration data provided — using RANDOM token sequences. "
        "This is suitable for benchmarking only. For actual distillation, "
        "provide real text data (e.g., from load_calibration_data())."
    )
    vocab_size = tokenizer.vocab_size if tokenizer else 32000
    return torch.randint(1, min(vocab_size, 50000), (nsamples, config.sequence_length))


def _make_mask(input_ids: torch.Tensor, tokenizer) -> torch.Tensor:
    """Create attention mask (non-padding tokens = 1)."""
    if tokenizer and tokenizer.pad_token_id is not None:
        return (input_ids != tokenizer.pad_token_id).long()
    return torch.ones_like(input_ids)


def save_distilled_model(
    student: nn.Module,
    tokenizer,
    config: DistillConfig,
    output_dir: str,
):
    """Save the distilled student model."""
    os.makedirs(output_dir, exist_ok=True)

    # Save model weights
    try:
        student.save_pretrained(output_dir)
    except AttributeError:
        torch.save(student.state_dict(), os.path.join(output_dir, "pytorch_model.bin"))

    # Save tokenizer
    if tokenizer is not None:
        try:
            tokenizer.save_pretrained(output_dir)
        except AttributeError:
            pass

    # Save full config
    config_dict = config.to_dict()
    with open(os.path.join(output_dir, "distill_config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)

    logger.info(f"Distilled model saved to {output_dir}")


def load_distilled_model(
    load_dir: str,
    device: torch.device = None,
) -> nn.Module:
    """Load a previously distilled student model."""
    try:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(load_dir, trust_remote_code=True)
    except Exception:
        model = torch.load(
            os.path.join(load_dir, "pytorch_model.bin"),
            map_location=device or "cpu",
        )
    if device is not None:
        model = model.to(device)
    return model
