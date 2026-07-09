"""
=============================================================================
DistillTrainer — Pluggable training loop for knowledge distillation
=============================================================================

Handles:
    - Data loading & batching
    - LR scheduling (cosine, linear, constant with warmup)
    - Gradient accumulation
    - Mixed-precision training (AMP)
    - Early stopping
    - Checkpointing (with full optimizer/scheduler state restore)
    - Progress tracking (loss, agreement, throughput)
    - daDPO preference pair pass-through
    - SODA cycle management
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typing import Optional, Dict, Callable
from pathlib import Path
import time
import math

from ..base import BaseDistiller
from ..config import DistillConfig
from ..utils.logger import get_logger, ProgressBar

logger = get_logger(__name__)


class DistillTrainer:
    """
    Training loop for knowledge distillation.

    Supports all five distiller types:
        - LogitKDDistiller  (standard KL)
        - FeatureKDDistiller (hidden + attention alignment)
        - MinitronDistiller  (prune → self-distill)
        - daDPODistiller    (preference pairs auto-detected)
        - SODADistiller     (cycle advancement auto-managed)

    Usage:
        >>> trainer = DistillTrainer(distiller, config)
        >>> trainer.train(train_loader, eval_loader)
        >>> trainer.save_checkpoint("output/checkpoint.pt")
    """

    def __init__(
        self,
        distiller: BaseDistiller,
        config: DistillConfig,
        device: torch.device = None,
    ):
        self.distiller = distiller
        self.config = config
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.global_step = 0
        self.best_loss = float("inf")
        self.best_step = 0
        self.patience_counter = 0
        self.metrics_history: list = []

        # Move models to device
        if distiller.teacher is not None:
            distiller.teacher = distiller.teacher.to(self.device)
        if distiller.student is not None:
            distiller.student = distiller.student.to(self.device)

    # ------------------------------------------------------------------
    # Optimizer & Scheduler
    # ------------------------------------------------------------------
    def create_optimizer(self) -> torch.optim.Optimizer:
        """Create optimizer with weight decay (exclude biases and norms)."""
        student = self.distiller.student
        if student is None:
            raise RuntimeError("Student model not registered")
        decay_params = []
        no_decay_params = []
        for name, param in student.named_parameters():
            if not param.requires_grad:
                continue
            if "bias" in name or "layernorm" in name or "norm" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        param_groups = []
        if decay_params:
            param_groups.append({"params": decay_params, "weight_decay": self.config.weight_decay})
        if no_decay_params:
            param_groups.append({"params": no_decay_params, "weight_decay": 0.0})
        if not param_groups:
            raise RuntimeError("No trainable parameters found in student model")

        return torch.optim.AdamW(
            param_groups,
            lr=self.config.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
        )

    def create_scheduler(
        self, optimizer: torch.optim.Optimizer, num_training_steps: int
    ):
        """Create LR scheduler with warmup."""
        warmup = self.config.warmup_steps
        total = num_training_steps

        def lr_lambda(step):
            if step < warmup:
                return step / max(1, warmup)
            progress = (step - warmup) / max(1, total - warmup)
            if self.config.lr_scheduler == "cosine":
                return 0.5 * (1.0 + math.cos(math.pi * progress))
            elif self.config.lr_scheduler == "linear":
                return 1.0 - progress
            else:
                return 1.0

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(
        self,
        train_loader: DataLoader,
        eval_loader: Optional[DataLoader] = None,
        num_steps: Optional[int] = None,
        log_every: int = 50,
        eval_every: int = 500,
        save_every: int = 1000,
        checkpoint_dir: Optional[str] = None,
        use_amp: bool = True,
        early_stopping_patience: int = 0,     # 0 = disabled
        chosen_rejected: bool = False,         # True for daDPO preference pairs
    ) -> Dict[str, list]:
        """
        Run the full distillation training loop.

        Parameters
        ----------
        train_loader : DataLoader
            Yields dict with "input_ids", optional "attention_mask", "labels",
            "chosen_ids", "rejected_ids" (for daDPO).
        eval_loader : DataLoader, optional
        num_steps : int, optional
            Override config max_training_steps.
        log_every : int
            Log metrics every N steps.
        eval_every : int
            Run evaluation every N steps.
        save_every : int
            Save checkpoint every N steps.
        checkpoint_dir : str, optional
            Directory for saving checkpoints.
        use_amp : bool
            Enable automatic mixed precision (CUDA only).
        early_stopping_patience : int
            Stop training if eval loss doesn't improve for N evaluations.
            0 = disabled.
        chosen_rejected : bool
            If True, the loader yields "chosen_ids" and "rejected_ids"
            for daDPO preference-based distillation.

        Returns
        -------
        dict with key "metrics" (list of per-log-step metric dicts).
        """
        num_steps = num_steps or self.config.max_training_steps
        accum_steps = max(1, self.config.gradient_accumulation_steps)
        effective_batch = self.config.batch_size * accum_steps

        optimizer = self.create_optimizer()
        scheduler = self.create_scheduler(optimizer, num_steps)
        scaler = torch.amp.GradScaler("cuda") if (
            use_amp and torch.cuda.is_available()
        ) else None

        logger.info(f"Starting distillation training: {num_steps} steps")
        logger.info(
            f"  Device: {self.device}, AMP: {scaler is not None}, "
            f"GradAccum: {accum_steps} (effective batch={effective_batch})"
        )
        self.distiller.student.train()
        self.distiller.teacher.eval()

        total_loss = 0.0
        total_kl = 0.0
        accum_counter = 0
        start_time = time.time()
        pbar = ProgressBar(num_steps, desc="Distilling")
        data_iter = self._infinite_iter(train_loader)

        for step in range(num_steps):
            batch = next(data_iter)
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)
            labels = batch.get("labels")
            if labels is not None:
                labels = labels.to(self.device)

            # ---- daDPO preference pair pass-through ----
            chosen_ids = None
            rejected_ids = None
            if chosen_rejected:
                chosen_ids = batch.get("chosen_ids")
                rejected_ids = batch.get("rejected_ids")
                if chosen_ids is not None:
                    chosen_ids = chosen_ids.to(self.device)
                if rejected_ids is not None:
                    rejected_ids = rejected_ids.to(self.device)

            # ---- Forward + backward ----
            if scaler is not None:
                with torch.amp.autocast("cuda"):
                    output = _compute_loss_with_extras(
                        self.distiller, input_ids, attention_mask,
                        labels, chosen_ids, rejected_ids,
                    )
                _scaler_backward(scaler, output, optimizer, self.distiller, self.config)
            else:
                output = _compute_loss_with_extras(
                    self.distiller, input_ids, attention_mask,
                    labels, chosen_ids, rejected_ids,
                )
                if output.loss is not None:
                    output.loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.distiller.student.parameters(), self.config.max_grad_norm
                    )

            # ---- Gradient accumulation ----
            accum_counter += 1
            if accum_counter >= accum_steps:
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
                accum_counter = 0
                self.global_step += 1

            # ---- Track metrics ----
            loss_val = output.total_loss if output.loss is not None else float("nan")
            kl_val = output.loss_components.get("kl_loss", output.loss_components.get("kd_loss", 0.0))
            total_loss += loss_val
            total_kl += kl_val

            pbar.update(1, extra=f"loss={loss_val:.4f}")

            # ---- Logging ----
            if (step + 1) % log_every == 0:
                n = max(log_every, 1)
                avg_loss = total_loss / n
                avg_kl = total_kl / n
                lr = scheduler.get_last_lr()[0]
                elapsed = time.time() - start_time
                self.metrics_history.append({
                    "step": step + 1,
                    "loss": avg_loss,
                    "kl_loss": avg_kl,
                    "lr": lr,
                    "elapsed": elapsed,
                })
                total_loss = 0.0
                total_kl = 0.0

            # ---- Evaluation ----
            if eval_loader is not None and (step + 1) % eval_every == 0:
                eval_metrics = self.distiller.evaluate(eval_loader, device=self.device)
                eval_loss = eval_metrics["loss"]
                logger.info(
                    f"  Eval @ step {step+1}: loss={eval_loss:.4f}, "
                    f"kl={eval_metrics['kl_loss']:.4f}"
                )
                if self.metrics_history:
                    self.metrics_history[-1].update(
                        {f"eval_{k}": v for k, v in eval_metrics.items()}
                    )

                # ---- Early stopping ----
                if early_stopping_patience > 0:
                    if eval_loss < self.best_loss:
                        self.best_loss = eval_loss
                        self.best_step = step + 1
                        self.patience_counter = 0
                    else:
                        self.patience_counter += 1
                        if self.patience_counter >= early_stopping_patience:
                            logger.info(
                                f"Early stopping at step {step+1}: "
                                f"eval loss {eval_loss:.4f} > best {self.best_loss:.4f} "
                                f"for {early_stopping_patience} evaluations"
                            )
                            break

            # ---- Checkpoint ----
            if checkpoint_dir and (step + 1) % save_every == 0:
                self.save_checkpoint(
                    Path(checkpoint_dir) / f"step_{step+1}.pt",
                    optimizer, scheduler, step + 1,
                )

            # ---- SODA cycle advance ----
            from ..advanced.soda import SODADistiller
            if isinstance(self.distiller, SODADistiller):
                # Advance cycle at eval boundaries (coarse-grained)
                if (step + 1) % eval_every == 0 and eval_loader is not None:
                    if self.distiller.advance_cycle():
                        logger.info(
                            f"SODA cycle {self.distiller.current_cycle}/{self.distiller.cycles}"
                        )

        pbar.close()

        # Final save
        if checkpoint_dir:
            self.save_checkpoint(
                Path(checkpoint_dir) / "final.pt",
                optimizer, scheduler, num_steps,
            )

        total_time = time.time() - start_time
        logger.info(
            f"Training complete: {num_steps} steps in {total_time:.0f}s "
            f"({num_steps/total_time:.1f} steps/s), "
            f"best eval loss: {self.best_loss:.4f} @ step {self.best_step}"
        )

        return {"metrics": self.metrics_history}

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------
    def save_checkpoint(
        self,
        path: str,
        optimizer: torch.optim.Optimizer = None,
        scheduler=None,
        step: int = 0,
    ):
        """Save training checkpoint (model + optimizer + scheduler + metrics)."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "student_state_dict": self.distiller.student.state_dict(),
            "global_step": step,
            "config": self.config,
            "metrics_history": self.metrics_history,
        }
        if optimizer is not None:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()
        if scheduler is not None:
            checkpoint["scheduler_state_dict"] = scheduler.state_dict()
        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved to {path}")

    def load_checkpoint(
        self,
        path: str,
        optimizer: torch.optim.Optimizer = None,
        scheduler=None,
    ) -> int:
        """
        Load training checkpoint, optionally restoring optimizer and scheduler state.

        Parameters
        ----------
        path : str
            Checkpoint file path.
        optimizer : torch.optim.Optimizer, optional
            If provided, restores optimizer state (momentum, etc.).
        scheduler : optional
            If provided, restores LR scheduler state.

        Returns
        -------
        int
            Global step at which the checkpoint was saved.
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.distiller.student.load_state_dict(checkpoint["student_state_dict"])
        self.metrics_history = checkpoint.get("metrics_history", [])

        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        step = checkpoint.get("global_step", 0)
        self.global_step = step
        logger.info(f"Checkpoint loaded: step {step} (optimizer={'yes' if optimizer else 'no'})")
        return step

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    @staticmethod
    def make_dataloader(
        input_ids: torch.Tensor,
        config: DistillConfig,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        chosen_ids: Optional[torch.Tensor] = None,
        rejected_ids: Optional[torch.Tensor] = None,
        shuffle: bool = True,
    ) -> DataLoader:
        """Create a DataLoader from tensors, with optional preference pairs."""
        tensors = [input_ids]
        has = {"attention_mask": attention_mask is not None,
               "labels": labels is not None,
               "chosen_ids": chosen_ids is not None,
               "rejected_ids": rejected_ids is not None}

        if attention_mask is not None:
            tensors.append(attention_mask)
        if labels is not None:
            tensors.append(labels)
        if chosen_ids is not None:
            tensors.append(chosen_ids)
        if rejected_ids is not None:
            tensors.append(rejected_ids)

        dataset = TensorDataset(*tensors)

        def collate(batch):
            idx = 0
            result = {"input_ids": torch.stack([b[idx] for b in batch])}
            idx += 1
            if has["attention_mask"]:
                result["attention_mask"] = torch.stack([b[idx] for b in batch])
                idx += 1
            if has["labels"]:
                result["labels"] = torch.stack([b[idx] for b in batch])
                idx += 1
            if has["chosen_ids"]:
                result["chosen_ids"] = torch.stack([b[idx] for b in batch])
                idx += 1
            if has["rejected_ids"]:
                result["rejected_ids"] = torch.stack([b[idx] for b in batch])
            return result

        return DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=shuffle,
            collate_fn=collate,
            num_workers=config.dataloader_num_workers,
            pin_memory=(torch.cuda.is_available()),
        )

    @staticmethod
    def _infinite_iter(loader: DataLoader):
        """Create an infinite iterator over a DataLoader."""
        if len(loader) == 0:
            raise ValueError("DataLoader is empty — cannot create infinite iterator")
        while True:
            for batch in loader:
                yield batch


# =============================================================================
# Training helpers (module-level to avoid pickling issues)
# =============================================================================
def _compute_loss_with_extras(distiller, input_ids, attention_mask, labels,
                               chosen_ids, rejected_ids):
    """Dispatch compute_loss, passing extras if the distiller accepts them."""
    from ..advanced.dadpo import daDPODistiller
    if isinstance(distiller, daDPODistiller) and chosen_ids is not None:
        return distiller.compute_loss(
            input_ids, attention_mask, labels,
            chosen_ids=chosen_ids, rejected_ids=rejected_ids,
        )
    return distiller.compute_loss(input_ids, attention_mask, labels)


def _scaler_backward(scaler, output, optimizer, distiller, config):
    """AMP backward with gradient clipping."""
    scaler.scale(output.loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(
        distiller.student.parameters(), config.max_grad_norm
    )
