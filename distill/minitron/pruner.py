"""
=============================================================================
Minitron Pruner — Structured pruning for 7B→4B compression
=============================================================================

Reference:
    NVIDIA, "Minitron-SSM: Efficient Hybrid Language Model Compression
    through Group-Aware SSM Pruning", NeurIPS 2025.
    NVIDIA, "Compact Language Models via Pruning and Knowledge Distillation",
    NeurIPS 2024 (original Minitron).

Pruning Strategies:
    Depth Pruning:
        - Removes entire transformer layers
        - Importance: Block Influence (BI) score, angular distance, or PPL impact
        - Example: LLaMA-7B (32 layers) → 24 layers (25% depth reduction)

    Width Pruning:
        - Reduces MLP intermediate dim: e.g., 11008 → 5504
        - Reduces hidden dim: e.g., 4096 → 3072
        - Reduces attention heads: e.g., 32 → 24
        - Importance: Wanda (weight × activation), L2 norm, or magnitude

    Combined (Minitron):
        - Depth first (remove layers, then KD recovery)
        - Width second (slim components, then KD recovery)
        - Together: 7B → ~4B with ~2-3% of original training tokens
"""

from __future__ import annotations

import os
import torch
import torch.nn as nn
import copy
import gc
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from ..config import PruningConfig
from ..utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class PruningPlan:
    """Describes which layers/components to prune."""
    layers_to_remove: List[int] = field(default_factory=list)          # indices
    ffn_reduction_ratio: float = 1.0   # keep_ratio for FFN intermediate dim
    hidden_reduction_ratio: float = 1.0
    head_reduction_ratio: float = 1.0
    num_layers_before: int = 0
    num_layers_after: int = 0
    params_before: int = 0
    params_after: int = 0
    compression_ratio: float = 1.0


class MinitronPruner:
    """
    Structured model pruner for Minitron-style compression.

    Two-phase approach:
        1. Analyze → compute importance scores for layers and components
        2. Prune   → remove low-importance components, return pruned model

    The pruned model serves as the *student initialization* for distillation.
    """

    def __init__(self, config: PruningConfig):
        self.config = config
        self._importance_scores: Dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------
    @torch.no_grad()
    def analyze(
        self,
        model: nn.Module,
        calibration_loader=None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute importance scores for all prunable components.

        Returns
        -------
        scores : dict
            - "layer_importance": (num_layers,) — higher = more important
            - "head_importance": (num_layers, num_heads) — per-head importance
            - "ffn_neuron_importance": (num_layers, ffn_dim) — per-neuron
            - "hidden_dim_importance": (hidden_dim,) — per hidden dimension
        """
        logger.info("Analyzing model for pruning...")
        scores = {}
        layers = self._get_transformer_layers(model)

        # Layer importance
        if self.config.depth_pruning:
            scores["layer_importance"] = self._compute_layer_importance(
                model, layers, calibration_loader
            )

        # Width importance
        if self.config.width_pruning:
            head_scores, ffn_scores = self._compute_width_importance(model, layers)
            scores["head_importance"] = head_scores
            scores["ffn_neuron_importance"] = ffn_scores

        self._importance_scores = scores
        logger.info(
            f"Analysis complete: "
            + ", ".join(f"{k}: {v.shape}" for k, v in scores.items())
        )
        return scores

    def _get_transformer_layers(self, model: nn.Module) -> List[nn.Module]:
        """Extract transformer decoder layers from the model."""
        # Try common HuggingFace naming conventions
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
        # Fallback: find ModuleList with most Linear-like submodules
        best = []
        for name, module in model.named_modules():
            if isinstance(module, nn.ModuleList) and len(module) > 2:
                if len(module) > len(best):
                    best = list(module)
        return best

    def _compute_layer_importance(
        self,
        model: nn.Module,
        layers: List[nn.Module],
        calibration_loader=None,
    ) -> torch.Tensor:
        """
        Compute layer importance scores.

        Block Influence (BI) metric (ShortGPT):
            BI_i = 1 − E[cos(h_{i-1}, h_i)]
        where h_i is the hidden state after layer i. If layer i doesn't
        change the representation much (cos ≈ 1), it can be removed.

        Alternative metrics:
            - Angular distance between input/output
            - Perplexity increase when layer skipped
        """
        num_layers = len(layers)
        metric = self.config.layer_importance_metric

        # BI metric: requires calibration data
        if metric == "bi":
            if calibration_loader is not None:
                return self._compute_bi_scores(model, layers, calibration_loader)
            else:
                logger.warning(
                    "BI metric requires calibration_loader. "
                    "Falling back to angular (weight-norm) metric."
                )
                metric = "angular"  # fall through

        # Angular metric: use weight L2 norms
        if metric == "angular":
            scores = torch.zeros(num_layers)
            for i, layer in enumerate(layers):
                total_norm = 0.0
                for p in layer.parameters():
                    total_norm += p.data.norm().item() ** 2
                scores[i] = total_norm ** 0.5
            return scores / scores.sum().clamp(min=1e-8)

        # PPL metric: placeholder
        if metric == "ppl":
            logger.warning("PPL metric not yet implemented; falling back to uniform.")
            return torch.ones(num_layers) / num_layers

        # Default: uniform importance
        return torch.ones(num_layers) / num_layers

    def _compute_bi_scores(
        self,
        model: nn.Module,
        layers: List[nn.Module],
        loader,
    ) -> torch.Tensor:
        """Compute Block Influence scores with calibration data.

        BI_i = 1 − E[cos(h_{i-1}, h_i)]

        A high BI means the layer significantly changes the representation
        (important → keep). A low BI means the layer is redundant (→ candidate
        for removal).

        Requires the model to support the `output_hidden_states` keyword argument.
        Falls back to angular (weight-norm-based) scoring if not supported.
        """
        import torch.nn.functional as F
        num_layers = len(layers)
        cos_diffs = torch.zeros(num_layers)

        model.eval()
        count = 0
        device = next(model.parameters()).device
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"] if isinstance(batch, dict) else batch
                if isinstance(input_ids, (list, tuple)):
                    input_ids = input_ids[0]
                input_ids = input_ids[:1].to(device)

                try:
                    out = model(input_ids=input_ids, output_hidden_states=True)
                    hidden = out.hidden_states  # tuple of (B, S, D)
                except (TypeError, AttributeError):
                    # Model doesn't support output_hidden_states; fall back to angular
                    return self._compute_layer_importance(
                        model, layers, calibration_loader=None
                    )

                for i in range(min(num_layers, len(hidden) - 1)):
                    h_prev = hidden[i].flatten(1)
                    h_curr = hidden[i + 1].flatten(1)
                    cos_diffs[i] += (
                        1.0 - F.cosine_similarity(h_prev, h_curr, dim=-1)
                    ).item()

                count += 1
                if count >= 10:
                    break

        cos_diffs = cos_diffs / max(count, 1)
        # Higher cos_diff = more representation change = more important = KEEP
        # Normalize to [0, 1] where 1 = most important
        importance = cos_diffs / cos_diffs.max().clamp(min=1e-8)
        return importance

    def _compute_width_importance(
        self, model: nn.Module, layers: List[nn.Module]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute width pruning importance.

        For heads: use L2 norm of QKV output projection weights
        For FFN:   use L2 norm of intermediate neuron weights
        """
        num_layers = len(layers)
        head_scores = []
        ffn_scores = []

        for layer in layers:
            # Try to find attention and FFN modules
            attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
            mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)

            if attn and hasattr(attn, "o_proj"):
                w = attn.o_proj.weight.data  # (hidden, hidden)
                d = w.shape[1]
                # Assume num_heads divides hidden_size
                num_heads = getattr(
                    getattr(model, "config", None), "num_attention_heads", None
                ) or 8
                head_dim = d // num_heads
                head_score = torch.zeros(num_heads)
                for h in range(num_heads):
                    head_score[h] = w[:, h * head_dim:(h + 1) * head_dim].norm().item()
                head_scores.append(head_score)
            else:
                head_scores.append(torch.ones(8))

            if mlp:
                # FFN importance from gate + up projections
                gate = getattr(mlp, "gate_proj", None) or getattr(mlp, "w1", None)
                if gate is not None:
                    w = gate.weight.data  # (ffn_dim, hidden)
                    ffn_score = w.norm(dim=1)  # (ffn_dim,)
                    ffn_scores.append(ffn_score)
                else:
                    ffn_scores.append(torch.ones(1024))

        # Pad variable-length tensors to uniform size (for models with varying head counts)
        if head_scores:
            max_heads = max(h.shape[0] for h in head_scores)
            padded_heads = []
            for h in head_scores:
                if h.shape[0] < max_heads:
                    h = torch.cat([h, torch.zeros(max_heads - h.shape[0])])
                padded_heads.append(h)
            head_out = torch.stack(padded_heads)
        else:
            head_out = torch.ones(num_layers, 8)

        if ffn_scores:
            max_ffn = max(f.shape[0] for f in ffn_scores)
            padded_ffns = []
            for f in ffn_scores:
                if f.shape[0] < max_ffn:
                    f = torch.cat([f, torch.zeros(max_ffn - f.shape[0])])
                padded_ffns.append(f)
            ffn_out = torch.stack(padded_ffns)
        else:
            ffn_out = torch.ones(num_layers, 1024)

        return head_out, ffn_out

    # ------------------------------------------------------------------
    # Pruning
    # ------------------------------------------------------------------
    def prune(
        self,
        model: nn.Module,
        calibration_loader=None,
    ) -> Tuple[nn.Module, PruningPlan]:
        """
        Execute structured pruning and return the pruned model.

        Parameters
        ----------
        model : nn.Module
            Original teacher model (will be pruned in-place on a copy).
        calibration_loader : optional
            Data for importance scoring.

        Returns
        -------
        pruned_model : nn.Module
            Pruned model ready for KD training.
        plan : PruningPlan
            Record of what was pruned.
        """
        # Analyze
        if not self._importance_scores:
            self.analyze(model, calibration_loader)

        # 磁盘中转深拷贝：避免 CPU deepcopy 需要 2× 模型内存
        import tempfile
        device = next(model.parameters()).device
        tmp_path = os.path.join(tempfile.gettempdir(), f"_prune_tmp_{id(model)}.pt")
        try:
            # Step 1: 去掉模型上的 hook（hook 是闭包函数，无法 pickle）
            hooks_bak = []
            for name, module in model.named_modules():
                if hasattr(module, '_forward_hooks') and module._forward_hooks:
                    hooks_bak.append((name, dict(module._forward_hooks)))
                    module._forward_hooks.clear()
                if hasattr(module, '_forward_pre_hooks') and module._forward_pre_hooks:
                    hooks_bak.append((name + "_pre", dict(module._forward_pre_hooks)))
                    module._forward_pre_hooks.clear()
            # Step 2: 保存到磁盘
            model.cpu()
            torch.save(model, tmp_path)
            del model; gc.collect(); torch.cuda.empty_cache()
            # Step 3: 从磁盘加载副本
            pruned = torch.load(tmp_path, weights_only=False)
            pruned = pruned.to(device)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        layers = self._get_transformer_layers(pruned)
        num_layers = len(layers)

        if num_layers == 0:
            logger.warning("No transformer layers found for pruning — returning model unchanged")
            plan = PruningPlan(
                num_layers_before=0, params_before=sum(p.numel() for p in model.parameters()),
                params_after=sum(p.numel() for p in pruned.parameters()),
            )
            return pruned, plan

        plan = PruningPlan(
            num_layers_before=num_layers,
            params_before=sum(p.numel() for p in model.parameters()),
        )

        # ---- Phase 1: Depth pruning ----
        if self.config.depth_pruning and "layer_importance" in self._importance_scores:
            importance = self._importance_scores["layer_importance"]
            target = self.config.target_num_layers

            if target is None:
                # Auto-select: remove layers with importance < median
                threshold = importance.median()
                to_remove = [i for i in range(num_layers) if importance[i] < threshold]
            elif target >= num_layers:
                logger.warning(
                    f"target_num_layers ({target}) >= actual layers ({num_layers}). "
                    f"No layers will be removed."
                )
                to_remove = []
            else:
                # Remove (N - target) least important layers
                num_to_remove = max(0, num_layers - target)
                _, indices = torch.sort(importance)
                to_remove = indices[:num_to_remove].tolist()

            to_remove = sorted(to_remove)
            plan.layers_to_remove = to_remove
            pruned = self._remove_layers(pruned, layers, to_remove)
            plan.num_layers_after = num_layers - len(to_remove)
            logger.info(f"Depth pruning: {num_layers}→{plan.num_layers_after} layers")

        # ---- Phase 2: Width pruning ----
        if self.config.width_pruning and "head_importance" in self._importance_scores:
            layers = self._get_transformer_layers(pruned)
            pruned = self._prune_width(pruned, layers, plan)

        # Final stats
        plan.params_after = sum(p.numel() for p in pruned.parameters())
        plan.compression_ratio = plan.params_before / max(plan.params_after, 1)
        logger.info(
            f"Pruning complete: {plan.params_before/1e6:.0f}M → "
            f"{plan.params_after/1e6:.0f}M params "
            f"({plan.compression_ratio:.1f}× compression)"
        )
        return pruned, plan

    def _remove_layers(
        self,
        model: nn.Module,
        layers: List[nn.Module],
        to_remove: List[int],
    ) -> nn.Module:
        """Remove specified layers from the model."""
        # Find the ModuleList containing the layers
        for name, module in model.named_modules():
            if isinstance(module, nn.ModuleList) and len(module) == len(layers):
                # Remove layers (from highest index to lowest)
                for idx in sorted(to_remove, reverse=True):
                    module.pop(idx)
                logger.info(f"Removed layers at indices: {to_remove}")
                return model

        # If ModuleList not found, warn and return unchanged
        logger.warning("Could not locate transformer layer ModuleList for depth pruning")
        return model

    def _prune_width(
        self,
        model: nn.Module,
        layers: List[nn.Module],
        plan: PruningPlan,
    ) -> nn.Module:
        """
        Prune width dimensions using importance scores.

        When importance scores are available (from analyze()), uses
        per-neuron/per-head importance to select which dimensions to keep.
        Falls back to naive truncation when scores are unavailable.

        Weight matrices are truncated to the new dimensions:
            - FFN up/gate: (new_ffn, hidden) from (old_ffn, hidden)
            - FFN down:     (hidden, new_ffn) from (hidden, old_ffn)
            - Q/K/V proj:   (hidden, new_hidden) from (hidden, old_hidden)
            - O proj:        (old_hidden, hidden) → (new_hidden, hidden)
        """
        cfg = self.config
        has_ffn_scores = "ffn_neuron_importance" in self._importance_scores
        has_head_scores = "head_importance" in self._importance_scores

        for layer_idx, layer in enumerate(layers):
            attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
            mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)

            # ---- FFN width reduction (importance-guided) ----
            if mlp and cfg.target_ffn_hidden_size:
                gate = getattr(mlp, "gate_proj", None) or getattr(mlp, "w1", None)
                up = getattr(mlp, "up_proj", None) or getattr(mlp, "w3", None)
                down = getattr(mlp, "down_proj", None) or getattr(mlp, "w2", None)

                if gate is not None:
                    old_ffn = gate.out_features
                    new_ffn = min(cfg.target_ffn_hidden_size, old_ffn)

                    if new_ffn < old_ffn:
                        # Get importance scores for this layer's FFN neurons
                        if has_ffn_scores and layer_idx < self._importance_scores["ffn_neuron_importance"].shape[0]:
                            scores = self._importance_scores["ffn_neuron_importance"][layer_idx]
                            if scores.shape[0] >= old_ffn:
                                _, keep_indices = torch.topk(scores[:old_ffn], new_ffn)
                                keep_indices = keep_indices.sort().values
                            else:
                                keep_indices = torch.arange(new_ffn)
                        else:
                            # Fallback: keep top neurons by weight norm
                            w_norms = gate.weight.data.norm(dim=1)  # (old_ffn,)
                            _, keep_indices = torch.topk(w_norms, new_ffn)
                            keep_indices = keep_indices.sort().values

                        for proj in [gate, up]:
                            if proj is not None:
                                proj.weight.data = proj.weight.data[keep_indices, :].clone()
                                proj.out_features = new_ffn
                        if down is not None:
                            down.weight.data = down.weight.data[:, keep_indices].clone()
                            down.in_features = new_ffn
                        plan.ffn_reduction_ratio = new_ffn / old_ffn
                        logger.debug(
                            f"  Layer {layer_idx} FFN: {old_ffn}→{new_ffn} "
                            f"({plan.ffn_reduction_ratio:.0%} kept)"
                        )

            # ---- Hidden size reduction ----
            if cfg.target_hidden_size and attn is not None:
                q_proj = getattr(attn, "q_proj", None)
                if q_proj is not None:
                    old_hidden = q_proj.in_features
                    new_hidden = min(cfg.target_hidden_size, old_hidden)

                    if new_hidden < old_hidden:
                        # Use importance if available, else weight norm
                        if has_head_scores and layer_idx < self._importance_scores["head_importance"].shape[0]:
                            # Aggregate head importance to neuron-level
                            head_scores = self._importance_scores["head_importance"][layer_idx]
                            num_heads = head_scores.shape[0]
                            head_dim = old_hidden // num_heads
                            # Expand per-head scores to per-neuron
                            neuron_scores = head_scores.repeat_interleave(head_dim)
                            if neuron_scores.shape[0] >= old_hidden:
                                _, keep_indices = torch.topk(neuron_scores[:old_hidden], new_hidden)
                                keep_indices = keep_indices.sort().values
                            else:
                                keep_indices = torch.arange(new_hidden)
                        else:
                            w_norms = q_proj.weight.data.norm(dim=0)  # (in_features,)
                            _, keep_indices = torch.topk(w_norms, new_hidden)
                            keep_indices = keep_indices.sort().values

                        for proj_name in ["q_proj", "k_proj", "v_proj"]:
                            proj = getattr(attn, proj_name, None)
                            if proj is not None:
                                proj.weight.data = proj.weight.data[:, keep_indices].clone()
                                proj.in_features = new_hidden
                        o_proj = getattr(attn, "o_proj", None)
                        if o_proj is not None:
                            o_proj.weight.data = o_proj.weight.data[keep_indices, :].clone()
                            o_proj.out_features = new_hidden
                        plan.hidden_reduction_ratio = new_hidden / old_hidden

        return model
