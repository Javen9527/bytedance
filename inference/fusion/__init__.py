"""
=============================================================================
Operator Fusion & Graph Optimization Module
=============================================================================

Provides pattern-based operator fusion and graph-level optimizations
for inference acceleration.

Key Components:
    PatternMatcher   — Find fusion opportunities in model graphs
    GraphOptimizer   — Full optimization pipeline (fuse, fold, eliminate)
    Fused Modules    — FusedLayerNormLinear, FusedQKVProjection, etc.
"""

from .patterns import (
    FusionPattern,
    PatternMatcher,
    FUSION_PATTERNS,
    FusedLayerNormLinear,
    FusedResidualLayerNorm,
    FusedQKVProjection,
    OpType,
)
from .compiler import (
    GraphOptimizer,
    OptimizationResult,
)

__all__ = [
    "FusionPattern", "PatternMatcher", "FUSION_PATTERNS",
    "FusedLayerNormLinear", "FusedResidualLayerNorm", "FusedQKVProjection",
    "OpType",
    "GraphOptimizer", "OptimizationResult",
]
