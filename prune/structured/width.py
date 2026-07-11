"""
=============================================================================
Width Pruning — Attention Head & FFN Neuron Pruning
=============================================================================

Reference:
    Ma et al., "LLM-Pruner: On the Structural Pruning of Large Language
    Models", NeurIPS 2023.

    NVIDIA, "Compact Language Models via Pruning and Knowledge Distillation"
    (Minitron), NeurIPS 2024.

Core Idea
---------
Width pruning reduces internal model dimensions while keeping the full
depth. This is often more effective than depth pruning alone:
    - Remove low-importance attention heads (head pruning)
    - Remove low-importance FFN intermediate neurons (FFN pruning)
    - Reduce hidden dimension (embedding/hidden size reduction)

Unlike unstructured pruning, width pruning produces regular, dense
subnetworks that run efficiently on standard hardware without sparsity support.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple

from ..config import PruneConfig


class WidthPruner:
    """Structured width pruner: removes attention heads and FFN neurons.

    Usage
    -----
    >>> pruner = WidthPruner(PruneConfig(
    ...     width_pruning=True,
    ...     target_ffn_hidden_size=5504,
    ...     target_hidden_size=3072,
    ... ))
    >>> pruner.analyze(model, dataloader)
    >>> pruned_model, plan = pruner.prune(model)
    """

    def __init__(self, config: PruneConfig):
        self.config = config
        self._head_importance: Optional[torch.Tensor] = None
        self._ffn_importance: Optional[torch.Tensor] = None

    @torch.no_grad()
    def analyze(self, model: nn.Module, calibration_loader=None) -> Dict[str, torch.Tensor]:
        """Compute per-head and per-FFN-neuron importance scores.

        Returns dict with:
            "head_importance": (num_layers, num_heads) — higher = keep
            "ffn_importance": (num_layers, ffn_dim) — higher = keep
        """
        layers = self._get_transformer_layers(model)
        num_layers = len(layers)

        head_scores = []
        ffn_scores = []

        for layer in layers:
            # Head importance from output projection weight columns
            attn = (getattr(layer, "self_attn", None) or
                    getattr(layer, "attention", None))
            if attn and hasattr(attn, "o_proj"):
                w = attn.o_proj.weight.data  # (hidden, hidden)
                num_heads = self._infer_num_heads(model, w.shape[0])
                head_dim = w.shape[0] // num_heads
                hs = torch.zeros(num_heads)
                for h in range(num_heads):
                    hs[h] = w[:, h * head_dim:(h + 1) * head_dim].norm().item()
                head_scores.append(hs)
            else:
                head_scores.append(torch.ones(8))

            # FFN importance from gate projection weight rows
            mlp = (getattr(layer, "mlp", None) or
                   getattr(layer, "feed_forward", None))
            if mlp:
                gate = (getattr(mlp, "gate_proj", None) or
                        getattr(mlp, "w1", None))
                if gate is not None:
                    ffn_scores.append(gate.weight.data.norm(dim=1))
                else:
                    ffn_scores.append(torch.ones(1024))
            else:
                ffn_scores.append(torch.ones(1024))

        # Pad to uniform shape
        max_heads = max(h.shape[0] for h in head_scores)
        head_out = torch.stack([
            torch.cat([h, torch.zeros(max_heads - h.shape[0])])
            for h in head_scores
        ])

        max_ffn = max(f.shape[0] for f in ffn_scores)
        ffn_out = torch.stack([
            torch.cat([f, torch.zeros(max_ffn - f.shape[0])])
            for f in ffn_scores
        ])

        result = {"head_importance": head_out, "ffn_importance": ffn_out}
        self._head_importance = head_out
        self._ffn_importance = ffn_out
        return result

    def prune(
        self,
        model: nn.Module,
        target_ffn_hidden_size: Optional[int] = None,
        target_hidden_size: Optional[int] = None,
    ) -> nn.Module:
        """Apply width pruning to the model.

        Truncates weight matrices to new dimensions, keeping the most
        important heads and neurons.
        """
        if self._head_importance is None:
            self.analyze(model)

        target_ffn = target_ffn_hidden_size or self.config.target_ffn_hidden_size
        target_hidden = target_hidden_size or self.config.target_hidden_size

        layers = self._get_transformer_layers(model)

        for layer_idx, layer in enumerate(layers):
            attn = (getattr(layer, "self_attn", None) or
                    getattr(layer, "attention", None))
            mlp = (getattr(layer, "mlp", None) or
                   getattr(layer, "feed_forward", None))

            # FFN width reduction
            if mlp and target_ffn:
                gate = (getattr(mlp, "gate_proj", None) or
                        getattr(mlp, "w1", None))
                up = (getattr(mlp, "up_proj", None) or
                      getattr(mlp, "w3", None))
                down = (getattr(mlp, "down_proj", None) or
                        getattr(mlp, "w2", None))

                if gate is not None:
                    old_ffn = gate.out_features
                    new_ffn = min(target_ffn, old_ffn)
                    if new_ffn < old_ffn:
                        # Use importance if available
                        if (self._ffn_importance is not None and
                            layer_idx < self._ffn_importance.shape[0]):
                            scores = self._ffn_importance[layer_idx][:old_ffn]
                            _, keep = torch.topk(scores, new_ffn)
                            keep = keep.sort().values
                        else:
                            keep = torch.arange(new_ffn)

                        gate.weight.data = gate.weight.data[keep, :].clone()
                        gate.out_features = new_ffn
                        if up is not None:
                            up.weight.data = up.weight.data[keep, :].clone()
                            up.out_features = new_ffn
                        if down is not None:
                            down.weight.data = down.weight.data[:, keep].clone()
                            down.in_features = new_ffn

            # Hidden size reduction
            if target_hidden and attn is not None:
                q_proj = getattr(attn, "q_proj", None)
                if q_proj is not None:
                    old_hidden = q_proj.in_features
                    new_hidden = min(target_hidden, old_hidden)
                    if new_hidden < old_hidden:
                        keep = torch.arange(new_hidden)

                        for proj_name in ["q_proj", "k_proj", "v_proj"]:
                            proj = getattr(attn, proj_name, None)
                            if proj is not None:
                                proj.weight.data = proj.weight.data[:, keep].clone()
                                proj.in_features = new_hidden
                        o_proj = getattr(attn, "o_proj", None)
                        if o_proj is not None:
                            o_proj.weight.data = o_proj.weight.data[keep, :].clone()
                            o_proj.out_features = new_hidden

        return model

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

    def _infer_num_heads(self, model: nn.Module, hidden_size: int) -> int:
        cfg = getattr(model, "config", None)
        if cfg is not None:
            return getattr(cfg, "num_attention_heads", 32)
        return 32

    def stats(self) -> dict:
        return {
            "method": "width_pruning",
            "has_head_scores": self._head_importance is not None,
            "has_ffn_scores": self._ffn_importance is not None,
        }
