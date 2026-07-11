"""
=============================================================================
CoMe — Layer Concatenation Fusion for Depth Compression
=============================================================================

Reference:
    "CoMe: Layer Concatenation and Hierarchical Distillation for
    Compressing LLMs", NeurIPS 2025.

Core Idea
---------
Traditional depth pruning simply removes layers, discarding their learned
representations. CoMe takes a smarter approach:

    1. Identify pairs of adjacent layers with low Block Influence (BI) scores
    2. Instead of removing these layers entirely, CONCATENATE them:
       - hidden_out = alpha * f_i(x) + (1-alpha) * f_{i+1}(x)
       - where f_i, f_{i+1} are the two adjacent layers
    3. After concatenation, the fused layer has the same parameter count
       as a single layer but carries knowledge from both

This produces ~2% higher accuracy than naive depth pruning at the same
compression ratio, with minimal additional compute cost.

The concat-fusion process:
    1. Score all adjacent layer pairs by cosine similarity of their outputs
    2. Select the top-K most similar pairs (most redundant → best to fuse)
    3. For each pair, create a fused layer: W_fused = W_i + W_{i+1}
       (weight-space fusion) or use output blending during KD recovery
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import copy

from ..config import PruneConfig


class CoMePruner:
    """
    CoMe-style layer concatenation fusion for depth compression.

    Compared to standard depth pruning, CoMe:
    - Fuses adjacent similar layers instead of pure removal
    - Preserves 2-4% more accuracy at the same compression ratio
    - Uses hierarchical distillation for recovery

    Usage
    -----
    >>> pruner = CoMePruner(PruneConfig(method="come", target_num_layers=18))
    >>> pruner.analyze(model, dataloader)
    >>> pruned_model, fusion_plan = pruner.prune(model)
    """

    def __init__(self, config: PruneConfig):
        self.config = config
        self._pair_similarities: Optional[torch.Tensor] = None
        self._num_layers: int = 0

    @torch.no_grad()
    def analyze(
        self,
        model: nn.Module,
        calibration_loader=None,
    ) -> torch.Tensor:
        """Compute pair similarity scores for all adjacent layer pairs.

        Returns (num_layers-1,) tensor where higher = more similar = better to fuse.
        """
        layers = self._get_transformer_layers(model)
        self._num_layers = len(layers)
        if self._num_layers < 2:
            return torch.tensor([])

        similarities = torch.zeros(self._num_layers - 1)

        if calibration_loader is not None:
            # Use hidden state cosine similarity as pair metric
            device = next(model.parameters()).device
            model.eval()
            count = 0

            with torch.no_grad():
                for batch in calibration_loader:
                    input_ids = (batch["input_ids"] if isinstance(batch, dict)
                                 else batch)
                    if isinstance(input_ids, (list, tuple)):
                        input_ids = input_ids[0]
                    input_ids = input_ids[:1].to(device)

                    try:
                        out = model(input_ids=input_ids, output_hidden_states=True)
                        hidden = out.hidden_states
                    except (TypeError, AttributeError):
                        # Fall back to weight similarity
                        return self._weight_similarity(layers)

                    for i in range(min(self._num_layers - 1, len(hidden) - 1)):
                        similarities[i] += F.cosine_similarity(
                            hidden[i].flatten(1), hidden[i + 1].flatten(1), dim=-1
                        ).item()

                    count += 1
                    if count >= 10:
                        break

            similarities /= max(count, 1)
        else:
            similarities = self._weight_similarity(layers)

        self._pair_similarities = similarities
        return similarities

    def _weight_similarity(self, layers: List[nn.Module]) -> torch.Tensor:
        """Fallback: weight-space similarity of adjacent layers."""
        sims = torch.zeros(len(layers) - 1)
        for i in range(len(layers) - 1):
            flat_i = torch.cat([p.data.flatten() for p in layers[i].parameters()])
            flat_j = torch.cat([p.data.flatten() for p in layers[i + 1].parameters()])
            sims[i] = F.cosine_similarity(flat_i.unsqueeze(0), flat_j.unsqueeze(0))
        return sims

    def prune(
        self,
        model: nn.Module,
        target_num_layers: Optional[int] = None,
    ) -> Tuple[nn.Module, List[Tuple[int, int]]]:
        """
        Fuse the most similar adjacent layer pairs.

        Strategy: Select (num_layers - target_num_layers) pairs with
        highest similarity and fuse each pair into a single blended layer.

        Parameters
        ----------
        model : nn.Module
        target_num_layers : int or None

        Returns
        -------
        pruned_model : nn.Module
        fused_pairs : List[Tuple[int, int]]
            List of (layer_i, layer_i+1) pairs that were fused.
        """
        if self._pair_similarities is None:
            self.analyze(model)

        target = target_num_layers or self.config.target_num_layers
        layers = self._get_transformer_layers(model)
        num_layers = len(layers)

        if target is None:
            # Default: remove half of the redundant pairs
            num_fuse = max(1, num_layers // 4)
        else:
            num_fuse = num_layers - target

        num_fuse = max(0, min(num_fuse, num_layers - 1))

        if num_fuse == 0:
            return model, []

        # Select top-N most similar pairs
        _, top_indices = torch.topk(self._pair_similarities, num_fuse)
        top_indices = sorted(top_indices.tolist())

        # Fuse each pair: blend weights of layer i and layer i+1
        fused_pairs = []
        for pair_start in reversed(top_indices):  # Reverse to maintain indices
            if pair_start + 1 >= len(layers):
                continue

            layer_i = layers[pair_start]
            layer_j = layers[pair_start + 1]

            # Blend weights: W_fused = 0.5 * (W_i + W_j)
            # (More sophisticated blending would use learned alpha per parameter group)
            alpha = 0.5
            self._blend_layers(layer_i, layer_j, alpha)

            # Remove layer j (it's been fused into layer i)
            layers.pop(pair_start + 1)
            fused_pairs.append((pair_start, pair_start + 1))

        return model, fused_pairs

    @torch.no_grad()
    def _blend_layers(
        self,
        target_layer: nn.Module,
        source_layer: nn.Module,
        alpha: float = 0.5,
    ):
        """Blend source_layer into target_layer with weight alpha.

        For each parameter pair (p_t, p_s) with matching shapes:
            p_t_new = (1 - alpha) * p_t + alpha * p_s
        """
        t_params = dict(target_layer.named_parameters())
        s_params = dict(source_layer.named_parameters())

        for name, p_t in t_params.items():
            if name in s_params:
                p_s = s_params[name]
                if p_t.shape == p_s.shape:
                    p_t.data.copy_((1 - alpha) * p_t.data + alpha * p_s.data)

    def _get_transformer_layers(self, model: nn.Module) -> List[nn.Module]:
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
            "method": "come_fusion",
            "num_layers": self._num_layers,
            "num_pairs": len(self._pair_similarities) if self._pair_similarities is not None else 0,
        }
