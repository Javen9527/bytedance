"""
=============================================================================
ByteDance Decompose — Low-Rank Matrix Decomposition Toolkit
=============================================================================

Provides SVD-based low-rank decomposition for LLM weight compression.
"""

from .config import DecomposeConfig
from .svd import SVDDecomposer

__all__ = ["DecomposeConfig", "SVDDecomposer"]
