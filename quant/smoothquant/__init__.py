"""
=============================================================================
SmoothQuant — W8A8 Quantization via Activation-Weight Smoothing
=============================================================================

Reference:
    Xiao et al., "SmoothQuant: Accurate and Efficient Post-Training
    Quantization for Large Language Models", ICML 2023.

Core Idea
---------
Unlike GPTQ/AWQ (which quantize only weights — W4A16), SmoothQuant
quantizes BOTH weights and activations to INT8 (W8A8), achieving true
integer matrix multiplication during inference.

The challenge: activation tensors have large outlier values in specific
channels that cause catastrophic quantization error.

The solution: mathematically equivalent transformation —
    Y = X @ W^T = (X @ diag(s)^(-1)) @ (diag(s) @ W^T)

    The smoothing factor s absorbs the quantization difficulty:
    - s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha)
    - alpha ∈ [0, 1] controls whether difficulty goes to activation or weight

    With s applied:
    - X_smooth = X @ diag(s)^(-1)  (activations are easier to quantize)
    - W_smooth = diag(s) @ W        (weights are easier to quantize)

Default alpha = 0.5 balances quantization difficulty evenly.
"""

from .quantizer import SmoothQuantQuantizer

__all__ = ["SmoothQuantQuantizer"]
