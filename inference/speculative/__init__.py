"""
=============================================================================
Speculative Decoding Module
=============================================================================

Provides draft-then-verify speculative decoding with adaptive scheduling
for 2-4x inference acceleration.

Key Components:
    SpeculativeDecoder  — Core draft→verify→accept/reject loop
    DraftModelManager   — Draft model lifecycle (external, self-speculative)
    TreeVerifier        — Multi-candidate tree verification (Medusa-style)
    AdaptiveSpeculator  — Nightjar-inspired dynamic K adjustment
"""

from .base import (
    SpeculativeDecoder,
    SpeculativeStep,
    SpeculativeStats,
)
from .draft import (
    DraftModelManager,
    DraftModelConfig,
)
from .verifier import (
    TreeVerifier,
    TokenTree,
    TreeNode,
    build_medusa_tree,
    make_tree_attention_mask,
)
from .adaptive import (
    AdaptiveSpeculator,
    AdaptiveConfig,
    FixedSpeculator,
)

__all__ = [
    # Core
    "SpeculativeDecoder",
    "SpeculativeStep",
    "SpeculativeStats",
    # Draft
    "DraftModelManager",
    "DraftModelConfig",
    # Tree verification
    "TreeVerifier",
    "TokenTree",
    "TreeNode",
    "build_medusa_tree",
    "make_tree_attention_mask",
    # Adaptive
    "AdaptiveSpeculator",
    "AdaptiveConfig",
    "FixedSpeculator",
]
