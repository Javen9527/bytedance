"""
=============================================================================
ByteDance Prune — Standalone Model Pruning Toolkit
=============================================================================

Provides one-shot and training-free pruning methods for LLM compression.

Methods:
    SparseGPT — Hessian-based OBS pruning (50-60% unstructured sparsity)
    Wanda     — Magnitude × activation pruning (single forward pass)
"""

from .config import PruneConfig
from .unstructured.sparse_gpt import SparseGPT
from .unstructured.wanda import WandaPruner

__all__ = ["PruneConfig", "SparseGPT", "WandaPruner"]
