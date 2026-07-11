"""
=============================================================================
SVD Low-Rank Decomposition — Weight Matrix Compression
=============================================================================

Reference:
    Hsu et al., "Effective Rank-Based Layer-Wise Low-Rank Approximation
    for LLMs", IEEE 2025.

Core Idea
---------
A weight matrix W (out_features × in_features) can be approximated as:

    W ≈ U @ S @ V^T ≈ (U @ sqrt(S)) @ (sqrt(S) @ V^T) = A @ B

where A = U @ sqrt(S)  (out_features × rank)
      B = sqrt(S) @ V^T  (rank × in_features)

The original layer has out_f × in_f parameters.
The decomposed layers have out_f × rank + rank × in_f parameters.
Compression ratio = (out_f × in_f) / (rank × (out_f + in_f)).

For a typical LLaMA MLP layer (4096 × 11008), rank=1024 gives 3.0× compression.

Key insight from IEEE 2025: Layer-wise effective rank varies significantly.
The Gate/Up projections in MLPs are more compressible than Down projections.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple

from .config import DecomposeConfig


class SVDDecomposer:
    """Low-rank matrix decomposition via SVD for LLM weight compression.

    Usage
    -----
    >>> decomposer = SVDDecomposer(DecomposeConfig(target_rank_ratio=0.3))
    >>> decomposer.calibrate(model, dataloader)  # optional Fisher info
    >>> compressed = decomposer.decompose(model)
    """

    def __init__(self, config: DecomposeConfig):
        self.config = config
        self._fisher_info: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def calibrate(self, model: nn.Module, dataloader) -> None:
        """Collect Fisher information for weighted SVD (optional)."""
        if not self.config.use_fisher:
            return
        # Simplified Fisher: accumulate gradient squared as proxy
        model.train()
        for name, param in model.named_parameters():
            if "weight" in name and param.dim() == 2:
                param.requires_grad = True
                self._fisher_info[name] = torch.zeros_like(param.data)

        for batch in dataloader:
            if isinstance(batch, (tuple, list)):
                batch = batch[0]
            if isinstance(batch, dict):
                batch = batch["input_ids"]
            model.zero_grad()
            output = model(batch.to(next(model.parameters()).device))
            loss = output.logits.mean()
            loss.backward()
            for name, param in model.named_parameters():
                if name in self._fisher_info:
                    self._fisher_info[name] += param.grad.data ** 2

        model.eval()

    @torch.no_grad()
    def decompose(self, model: nn.Module) -> nn.Module:
        """Apply SVD low-rank decomposition to all Linear layers.

        Each Linear layer W is replaced by two smaller Linear layers A and B.
        """
        rank_ratio = self.config.target_rank_ratio
        total_orig = 0
        total_comp = 0

        for full_name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if module.out_features < 64 or module.in_features < 64:
                continue  # Skip tiny layers

            W = module.weight.data.float()
            out_f, in_f = W.shape
            max_rank = min(out_f, in_f)

            # Determine optimal rank
            if self.config.per_layer_rank:
                # Use effective rank: count singular values above threshold
                S = torch.linalg.svdvals(W)
                total_energy = (S ** 2).sum()
                cumsum = torch.cumsum(S ** 2, dim=0)
                effective_rank = (cumsum / total_energy < 0.99).sum().item()
                target_rank = int(min(effective_rank, max_rank * rank_ratio))
            else:
                target_rank = int(max_rank * rank_ratio)

            target_rank = max(1, min(target_rank, max_rank - 1))

            # Weighted SVD (with Fisher information)
            if full_name in self._fisher_info:
                fisher = self._fisher_info[full_name].float()
                fisher_sqrt = fisher.sqrt().clamp(min=1e-8)
                W_weighted = W * fisher_sqrt
                U, S, Vt = torch.linalg.svd(W_weighted, full_matrices=False)
                U = U / fisher_sqrt.clamp(min=1e-8)
            else:
                U, S, Vt = torch.linalg.svd(W, full_matrices=False)

            # Truncate to target rank
            U_k = U[:, :target_rank]
            S_k = S[:target_rank]
            Vt_k = Vt[:target_rank, :]

            # Build decomposed layers: A (out_f × rank), B (rank × in_f)
            A_weight = U_k * S_k.sqrt().unsqueeze(0)  # (out_f, rank)
            B_weight = S_k.sqrt().unsqueeze(1) * Vt_k  # (rank, in_f)

            # Replace the original Linear layer
            parent = _get_parent_module(model, full_name)
            if parent is not None:
                leaf_name = full_name.rsplit(".", 1)[-1]

                # Create sequential: B → A
                decomposed = nn.Sequential(
                    nn.Linear(in_f, target_rank, bias=False),
                    nn.Linear(target_rank, out_f, bias=module.bias is not None),
                )
                decomposed[0].weight.data = B_weight.to(module.weight.dtype)
                decomposed[1].weight.data = A_weight.to(module.weight.dtype)
                if module.bias is not None:
                    decomposed[1].bias.data = module.bias.data.clone()

                setattr(parent, leaf_name, decomposed)

                orig_params = out_f * in_f
                comp_params = target_rank * (out_f + in_f)
                total_orig += orig_params
                total_comp += comp_params

        comp_ratio = total_orig / max(total_comp, 1)
        print(
            f"  [SVD] Rank ratio={rank_ratio:.0%}: "
            f"{total_orig/1e6:.1f}M → {total_comp/1e6:.1f}M params "
            f"({comp_ratio:.1f}× compression)"
        )
        return model

    def stats(self) -> dict:
        return {
            "method": "svd",
            "rank_ratio": self.config.target_rank_ratio,
            "fisher_layers": len(self._fisher_info),
        }


def _get_parent_module(model: nn.Module, child_name: str) -> Optional[nn.Module]:
    parts = child_name.rsplit(".", 1)
    if len(parts) == 1:
        return model
    current = model
    for comp in parts[0].split("."):
        if hasattr(current, comp):
            current = getattr(current, comp)
        else:
            return None
    return current
