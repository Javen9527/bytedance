"""
=============================================================================
Custom Exceptions
=============================================================================
"""


class QuantizationError(Exception):
    """Base exception for quantization errors."""
    pass


class CalibrationError(QuantizationError):
    """Raised when calibration data is insufficient or malformed."""
    pass


class CholeskyError(QuantizationError):
    """Raised when Cholesky decomposition fails (singular or indefinite matrix)."""
    pass


class ConfigurationError(QuantizationError):
    """Raised when configuration is invalid or inconsistent."""
    pass


class InferenceError(QuantizationError):
    """Raised during inference with quantized weights."""
    pass


class PackingError(QuantizationError):
    """Raised when weight packing fails."""
    pass


class ModelNotSupportedError(QuantizationError):
    """Raised when a model architecture is not supported."""
    pass
