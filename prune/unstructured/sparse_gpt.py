"""
=============================================================================
SparseGPT — One-Shot Unstructured Pruning via Hessian-Based OBS
=============================================================================

Reference:
    Frantar & Alistarh, "SparseGPT: Massive Language Models Can Be
    Accurately Pruned in One-Shot", ICML 2023.

Core Idea
---------
SparseGPT extends the GPTQ quantization framework to pruning. Instead of
rounding weights to quantization grid points, it sets the smallest-magnitude
weights to zero (within a pruning mask).

The same OBS (Optimal Brain Surgeon) compensation formula applies:
    - Prune weight w_q to 0
    - Compute error: err = (w_q - 0) / H_inv[q,q]
    - Compensate remaining weights: W[:, q+1:] -= err * H_inv[q, q+1:]

This achieves 50-60% unstructured sparsity with minimal accuracy loss,
in a single forward pass — no retraining required.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
import time

from ..config import PruneConfig


class SparseGPT:
    """One-shot unstructured pruning using the SparseGPT algorithm.

    Usage
    -----
    >>> pruner = SparseGPT(PruneConfig(method="sparse_gpt", sparsity=0.5))
    >>> pruner.calibrate(model, dataloader)
    >>> sparse_model = pruner.prune(model)
    """

    def __init__(self, config: PruneConfig):
        self.config = config
        self._H: Dict[str, torch.Tensor] = {}
        self._nsamples: Dict[str, int] = {}

    @torch.no_grad()
    def calibrate(self, model: nn.Module, dataloader) -> None:
        """Accumulate Hessian information from calibration data."""
        model.eval()
        hooks = []
        layer_inputs: Dict[str, List[torch.Tensor]] = {}

        def make_hook(name):
            def hook(module, inp, out):
                if name not in layer_inputs:
                    layer_inputs[name] = []
                layer_inputs[name].append(inp[0].detach())
            return hook

        # Register hooks on all Linear layers
        for full_name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                hooks.append(module.register_forward_hook(make_hook(full_name)))

        # Run calibration
        for batch in dataloader:
            if isinstance(batch, (tuple, list)):
                batch = batch[0]
            if isinstance(batch, dict):
                batch = batch["input_ids"]
            _ = model(batch.to(next(model.parameters()).device))

        # Remove hooks
        for h in hooks:
            h.remove()

        # Compute Hessians: H = 2 * X^T X
        for name, inputs in layer_inputs.items():
            X = torch.cat(inputs, dim=0)
            if X.dim() == 3:
                X = X.reshape(-1, X.shape[-1])
            X = X.float()
            self._H[name] = 2 * X.T @ X / X.shape[0]
            self._nsamples[name] = X.shape[0]

    @torch.no_grad()
    def prune(self, model: nn.Module) -> nn.Module:
        """Apply SparseGPT pruning to all Linear layers.

        Returns the pruned model (modified in-place).
        """
        if not self._H:
            raise RuntimeError("Must call calibrate() before prune()")
        model.eval()
        sparsity = self.config.sparsity
        total_pruned = 0
        total_weights = 0

        for full_name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if full_name not in self._H:
                continue

            W = module.weight.data.clone().float()
            H = self._H[full_name].to(W.device)
            d_row, d_col = W.shape

            # Cholesky reformulation of Hessian inverse
            damp = 0.01 * torch.mean(torch.diag(H))
            H.diagonal().add_(damp)
            try:
                L = torch.linalg.cholesky(H)
                H_inv = torch.cholesky_inverse(L)
            except RuntimeError:
                H.diagonal().add_(damp * 10)
                L = torch.linalg.cholesky(H)
                H_inv = torch.cholesky_inverse(L)

            # Prune each row independently (with shared Hessian-based compensation)
            sparsity_mask = torch.ones(d_row, d_col, dtype=torch.bool, device=W.device)
            blocksize = 128

            for i in range(0, d_col, blocksize):
                i_end = min(i + blocksize, d_col)
                count = i_end - i
                W_block = W[:, i:i_end].clone()

                for j in range(count):
                    col_idx = i + j
                    w_col = W_block[:, j]
                    # Determine which weights to prune in this column
                    k = max(1, int(d_row * sparsity))
                    _, prune_idx = torch.topk(w_col.abs(), k, largest=False)
                    sparsity_mask[prune_idx, col_idx] = False
                    W_block[prune_idx, j] = 0
                    W[prune_idx, col_idx] = 0

                    # Compensate remaining weights
                    err = w_col.clone()
                    err[prune_idx] = 0
                    err = err / H_inv[col_idx, col_idx].clamp(min=1e-8)
                    block_remain = count - j - 1
                    if block_remain > 0:
                        W_block[:, j+1:] -= err.unsqueeze(1) * H_inv[col_idx, col_idx+1:i_end].unsqueeze(0)
                    global_remain = d_col - i_end
                    if global_remain > 0:
                        W[:, i_end:] -= err.unsqueeze(1) * H_inv[col_idx, i_end:].unsqueeze(0)

                W[:, i:i_end] = W_block

            # Apply pruned weights back to model
            module.weight.data = W.to(module.weight.dtype)
            total_pruned += (~sparsity_mask).sum().item()
            total_weights += sparsity_mask.numel()

        actual_sparsity = total_pruned / max(total_weights, 1)
        print(f"  [SparseGPT] Pruned {total_pruned:,}/{total_weights:,} weights ({actual_sparsity:.1%} sparse)")
        return model

    def stats(self) -> dict:
        return {
            "method": "sparse_gpt",
            "target_sparsity": self.config.sparsity,
            "calibrated_layers": len(self._H),
        }
