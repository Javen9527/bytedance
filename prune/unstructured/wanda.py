"""
=============================================================================
Wanda — Weights and Activations Pruning
=============================================================================

Reference:
    Sun et al., "A Simple and Effective Pruning Approach for Large
    Language Models", ICLR 2024.

Core Idea
---------
Wanda (Weights AND Activations) scores each weight by the product of
its magnitude and the L2 norm of its input activations:

    S_ij = |W_ij| * ||X_j||_2

where W_ij is the weight at row i, column j, and ||X_j||_2 is the
L2 norm of the j-th input feature across calibration data.

This is computationally inexpensive (single forward pass, no Hessian)
and achieves competitive sparsity vs SparseGPT with far less computation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict, List, Optional
from ..config import PruneConfig


class WandaPruner:
    """Calibration-free magnitude × activation pruning.

    Usage
    -----
    >>> pruner = WandaPruner(PruneConfig(method="wanda", sparsity=0.5))
    >>> pruner.calibrate(model, dataloader)
    >>> pruned = pruner.prune(model)
    """

    def __init__(self, config: PruneConfig):
        self.config = config
        self._act_norms: Dict[str, torch.Tensor] = {}  # per-layer ||X||_2 per input dim

    @torch.no_grad()
    def calibrate(self, model: nn.Module, dataloader) -> None:
        """Collect per-channel activation L2 norms from calibration data."""
        model.eval()
        hooks = []
        layer_inputs: Dict[str, List[torch.Tensor]] = {}

        def make_hook(name):
            def hook(module, inp, out):
                if name not in layer_inputs:
                    layer_inputs[name] = []
                layer_inputs[name].append(inp[0].detach())
            return hook

        for full_name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                hooks.append(module.register_forward_hook(make_hook(full_name)))

        for batch in dataloader:
            if isinstance(batch, (tuple, list)):
                batch = batch[0]
            if isinstance(batch, dict):
                batch = batch["input_ids"]
            _ = model(batch.to(next(model.parameters()).device))

        for h in hooks:
            h.remove()

        for name, inputs in layer_inputs.items():
            X = torch.cat(inputs, dim=0)
            if X.dim() == 3:
                X = X.reshape(-1, X.shape[-1])
            self._act_norms[name] = X.float().norm(p=2, dim=0)  # (in_features,)

    @torch.no_grad()
    def prune(self, model: nn.Module) -> nn.Module:
        """Prune weights using Wanda importance scores."""
        if not self._act_norms:
            raise RuntimeError("Must call calibrate() before prune()")

        sparsity = self.config.sparsity
        total_pruned = 0
        total_weights = 0

        for full_name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if full_name not in self._act_norms:
                continue

            W = module.weight.data.float()
            act_norm = self._act_norms[full_name].to(W.device)

            # Wanda score: |W_ij| * ||X_j||
            importance = W.abs() * act_norm.unsqueeze(0)  # (out_f, in_f)

            # For each row, prune the smallest-magnitude weights
            d_row, d_col = W.shape
            k = max(1, int(d_col * (1 - sparsity)))  # keep top-k per row

            for r in range(d_row):
                _, keep_idx = torch.topk(importance[r], k)
                mask = torch.zeros(d_col, dtype=torch.bool, device=W.device)
                mask[keep_idx] = True
                W[r, ~mask] = 0
                total_pruned += (~mask).sum().item()

            module.weight.data = W.to(module.weight.dtype)
            total_weights += W.numel()

        actual_sparsity = total_pruned / max(total_weights, 1)
        print(f"  [Wanda] Pruned {total_pruned:,}/{total_weights:,} weights ({actual_sparsity:.1%} sparse)")
        return model

    def stats(self) -> dict:
        return {
            "method": "wanda",
            "target_sparsity": self.config.sparsity,
            "calibrated_layers": len(self._act_norms),
        }
