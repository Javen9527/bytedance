"""
=============================================================================
Depth Pruning — ShortGPT-Style Layer Removal
=============================================================================

Reference:
    Men et al., "ShortGPT: Layers in Large Language Models are More
    Redundant Than You Expect", 2024.

Core Idea
---------
Not all transformer layers are equally important. ShortGPT showed that
removing layers based on Block Influence (BI) scores — which measure how
much a layer changes the hidden representation — preserves 95%+ of model
performance with only 5% of original training data for recovery.

BI_i = 1 - E[cos(h_{i-1}, h_i)]

Layers with BI ≈ 0 are nearly "identity" transformations and can be
safely removed with minimal impact.

This module also implements:
    - Angular distance scoring (weight norm based, no data needed)
    - PPL-based scoring (perplexity increase when layer skipped)
    - BI scoring (requires calibration data, most accurate)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import copy

from ..config import PruneConfig


class DepthPruner:
    """
    Structured depth pruner: removes entire transformer layers.

    Usage
    -----
    >>> pruner = DepthPruner(PruneConfig(depth_pruning=True, target_num_layers=24))
    >>> pruner.analyze(model, dataloader)
    >>> pruned_model, plan = pruner.prune(model)
    """

    def __init__(self, config: PruneConfig):
        self.config = config
        self._layer_importance: Optional[torch.Tensor] = None
        self._num_layers: int = 0

    @torch.no_grad()
    def analyze(
        self,
        model: nn.Module,
        calibration_loader=None,
    ) -> torch.Tensor:
        """Compute per-layer importance scores.

        Returns (num_layers,) tensor where higher = more important = keep.
        """
        layers = self._get_transformer_layers(model)
        self._num_layers = len(layers)
        if self._num_layers == 0:
            return torch.tensor([])

        metric = self.config.importance_metric

        if metric == "bi" and calibration_loader is not None:
            scores = self._bi_score(model, layers, calibration_loader)
        elif metric == "angular":
            scores = self._angular_score(layers)
        elif metric == "ppl" and calibration_loader is not None:
            scores = self._ppl_score(model, layers, calibration_loader)
        else:
            # Fallback: angular score
            scores = self._angular_score(layers)

        self._layer_importance = scores
        return scores

    def prune(
        self,
        model: nn.Module,
        target_num_layers: Optional[int] = None,
    ) -> Tuple[nn.Module, List[int]]:
        """Remove least important layers.

        Parameters
        ----------
        model : nn.Module
        target_num_layers : int or None
            If None, uses config.target_num_layers or auto-selects.

        Returns
        -------
        pruned_model : nn.Module
        removed_indices : List[int]
            Indices of removed layers (0-indexed, in original layer list).
        """
        if self._layer_importance is None:
            self.analyze(model)

        target = target_num_layers or self.config.target_num_layers
        if target is None:
            # Auto-select: remove layers with below-median importance
            median = self._layer_importance.median()
            to_remove = sorted([
                i for i in range(self._num_layers)
                if self._layer_importance[i] < median
            ])
        elif target >= self._num_layers:
            to_remove = []
        else:
            num_remove = self._num_layers - target
            _, indices = torch.sort(self._layer_importance)
            to_remove = sorted(indices[:num_remove].tolist())

        # Remove layers from the model (highest index first)
        layers = self._get_transformer_layers(model)
        for idx in sorted(to_remove, reverse=True):
            layers.pop(idx)

        return model, to_remove

    # ------------------------------------------------------------------
    # Importance Metrics
    # ------------------------------------------------------------------
    def _bi_score(
        self,
        model: nn.Module,
        layers: List[nn.Module],
        loader,
    ) -> torch.Tensor:
        """Block Influence: 1 - mean(cos(h_{i-1}, h_i))."""
        num_layers = len(layers)
        cos_diffs = torch.zeros(num_layers)
        count = 0
        device = next(model.parameters()).device
        model.eval()

        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"] if isinstance(batch, dict) else batch
                if isinstance(input_ids, (list, tuple)):
                    input_ids = input_ids[0]
                input_ids = input_ids[:1].to(device)

                try:
                    out = model(input_ids=input_ids, output_hidden_states=True)
                    hidden = out.hidden_states
                except (TypeError, AttributeError):
                    # Fall back to angular
                    return self._angular_score(layers)

                for i in range(min(num_layers, len(hidden) - 1)):
                    cos_diffs[i] += (
                        1.0 - F.cosine_similarity(
                            hidden[i].flatten(1), hidden[i + 1].flatten(1), dim=-1
                        )
                    ).item()

                count += 1
                if count >= 10:
                    break

        cos_diffs /= max(count, 1)
        importance = cos_diffs / cos_diffs.max().clamp(min=1e-8)
        return importance

    def _angular_score(self, layers: List[nn.Module]) -> torch.Tensor:
        """L2-norm based importance (no calibration data needed)."""
        scores = torch.zeros(len(layers))
        for i, layer in enumerate(layers):
            total_norm = 0.0
            for p in layer.parameters():
                total_norm += p.data.norm().item() ** 2
            scores[i] = total_norm ** 0.5
        return scores / scores.sum().clamp(min=1e-8)

    def _ppl_score(
        self,
        model: nn.Module,
        layers: List[nn.Module],
        loader,
    ) -> torch.Tensor:
        """Perplexity increase when a layer is skipped."""
        num_layers = len(layers)
        ppl_increases = torch.zeros(num_layers)
        count = 0
        device = next(model.parameters()).device
        model.eval()

        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"] if isinstance(batch, dict) else batch
                if isinstance(input_ids, (list, tuple)):
                    input_ids = input_ids[0]
                input_ids = input_ids[:1].to(device)
                labels = input_ids.clone()

                # Baseline PPL
                out = model(input_ids=input_ids, labels=labels)
                base_loss = out.loss.item() if out.loss is not None else 0.0

                for i in range(num_layers):
                    # Skip layer i by patching its forward
                    def make_patch(layer_idx):
                        orig_forward = layers[layer_idx].forward

                        def skip_forward(self, hidden_states, *args, **kwargs):
                            if hasattr(self, '_orig_forward'):
                                return self._orig_forward(hidden_states, *args, **kwargs)
                            return (hidden_states,) if isinstance(
                                orig_forward(hidden_states, *args, **kwargs), tuple
                            ) else hidden_states

                        return skip_forward

                    try:
                        layers[i]._orig_forward = layers[i].forward
                        layers[i].forward = make_patch(i).__get__(layers[i])

                        out_i = model(input_ids=input_ids, labels=labels)
                        skip_loss = out_i.loss.item() if out_i.loss is not None else base_loss
                        ppl_increases[i] += max(0, skip_loss - base_loss)
                    finally:
                        if hasattr(layers[i], '_orig_forward'):
                            layers[i].forward = layers[i]._orig_forward
                            del layers[i]._orig_forward

                count += 1
                if count >= 3:
                    break

        ppl_increases /= max(count, 1)
        # Lower PPL increase = less important (can be removed)
        importance = 1.0 - (ppl_increases / ppl_increases.max().clamp(min=1e-8))
        return importance.clamp(min=0)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _get_transformer_layers(self, model: nn.Module) -> List[nn.Module]:
        """Extract transformer decoder layers from the model."""
        for attr in ["model.layers", "transformer.h", "model.decoder.layers", "layers"]:
            parts = attr.split(".")
            obj = model
            try:
                for p in parts:
                    obj = getattr(obj, p)
                if isinstance(obj, (nn.ModuleList, list)):
                    return list(obj)
            except (AttributeError, TypeError):
                continue
        best = []
        for name, module in model.named_modules():
            if isinstance(module, nn.ModuleList) and len(module) > 2:
                if len(module) > len(best):
                    best = list(module)
        return best

    def stats(self) -> dict:
        return {
            "method": "depth_pruning",
            "num_layers": self._num_layers,
            "metric": self.config.importance_metric,
        }
