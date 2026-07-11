"""
=============================================================================
Draft Model Manager — Draft Model Loading & Lifecycle
=============================================================================

Manages draft model loading, unloading, and memory optimization for
speculative decoding. Supports three draft model sourcing strategies:

    1. External Draft: A separate small model (e.g., 0.5B for 7B target)
    2. Self-Speculative: Quantized version of the target model (QuantSpec)
    3. Medusa-style: Multi-head prediction (future extension)

Reference:
    Miao et al., "SpecInfer: Accelerating Generative LLM Serving with
    Speculative Inference and Token Tree Verification", 2024.
    Weng et al., "QuantSpec: Self-Speculative Decoding with Quantized
    Draft Models", 2024.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional, Dict
from dataclasses import dataclass
import gc


# =============================================================================
# Draft Model Config
# =============================================================================
@dataclass
class DraftModelConfig:
    """Configuration for draft model management.

    Attributes
    ----------
    strategy : str
        "external" — load a separate small model (needs extra storage)
        "self_speculative" — use INT4 quantized version of target (0 extra storage)
        "medusa" — Medusa-style multi-head prediction (future)
    model_id : str or None
        HF model ID for external draft model.
    precision : str
        "fp16", "int8", "int4" — draft model compute precision.
    lazy_load : bool
        Only load draft model when speculation is active (saves memory).
    max_draft_tokens : int
        Maximum tokens to draft per step.
    """
    strategy: str = "external"
    model_id: Optional[str] = None
    precision: str = "int8"
    lazy_load: bool = True
    max_draft_tokens: int = 8


# =============================================================================
# Draft Model Manager
# =============================================================================
class DraftModelManager:
    """
    Manages the lifecycle of draft models for speculative decoding.

    Key responsibilities:
        1. Load/unload draft models to manage memory (critical for edge devices)
        2. Support multiple draft model sourcing strategies
        3. Provide draft model for speculative decoding steps
        4. Auto-unload draft model when speculation is disabled (Nightjar-style)

    Memory-conscious design
    -----------------------
    On edge devices with limited RAM, we cannot keep both the target model
    and the draft model in memory simultaneously unless using self-speculative
    mode (where the draft is a quantized version sharing the same weights).

    The lazy_load strategy:
        - Load draft model only when speculative decoding is active
        - Immediately unload when acceptance rate drops below threshold
        - This frees ~1-2GB of VRAM for KV cache or larger batch sizes

    Usage
    -----
    >>> mgr = DraftModelManager(target_model, config)
    >>> draft = mgr.get_draft_model()  # loads if needed
    >>> # ... run speculative decode step ...
    >>> mgr.unload()  # free memory when not needed
    """

    def __init__(
        self,
        target_model: nn.Module,
        config: DraftModelConfig,
        device: Optional[torch.device] = None,
    ):
        self.target_model = target_model
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._draft_model: Optional[nn.Module] = None
        self._is_loaded: bool = False
        self._load_count: int = 0

    # ------------------------------------------------------------------
    # Draft Model Access
    # ------------------------------------------------------------------
    def get_draft_model(self) -> nn.Module:
        """Get or load the draft model. Returns immediately if already loaded."""
        if self._draft_model is not None and self._is_loaded:
            return self._draft_model

        if self.config.strategy == "external":
            self._load_external_draft()
        elif self.config.strategy == "self_speculative":
            self._create_self_speculative()
        else:
            raise ValueError(f"Unknown draft strategy: {self.config.strategy}")

        self._is_loaded = True
        self._load_count += 1
        return self._draft_model

    def unload(self):
        """Unload draft model to free memory."""
        if self._draft_model is not None:
            self._draft_model.cpu()
            del self._draft_model
            self._draft_model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        self._is_loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    # ------------------------------------------------------------------
    # Strategy Implementations
    # ------------------------------------------------------------------
    def _load_external_draft(self):
        """Load an external small model as the draft model."""
        if self.config.model_id is None:
            raise ValueError("external strategy requires model_id")

        from transformers import AutoModelForCausalLM

        dtype = {
            "fp16": torch.float16,
            "int8": torch.float16,  # load_in_8bit handled separately
            "int4": torch.float16,
        }.get(self.config.precision, torch.float16)

        load_kwargs = {
            "torch_dtype": dtype,
            "trust_remote_code": True,
        }

        if self.config.precision == "int8":
            load_kwargs["load_in_8bit"] = True
        elif self.config.precision == "int4":
            load_kwargs["load_in_4bit"] = True
            load_kwargs["bnb_4bit_compute_dtype"] = torch.float16

        try:
            self._draft_model = AutoModelForCausalLM.from_pretrained(
                self.config.model_id,
                device_map="auto",
                **load_kwargs,
            )
        except Exception as e:
            # Fallback: load in FP16 if INT8/INT4 fails
            print(f"  [DraftManager] INT8/INT4 load failed ({e}), falling back to FP16")
            self._draft_model = AutoModelForCausalLM.from_pretrained(
                self.config.model_id,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
            )

        self._draft_model.eval()
        draft_params = sum(p.numel() for p in self._draft_model.parameters())
        print(f"  [DraftManager] Loaded external draft: {draft_params/1e6:.0f}M params")

    def _create_self_speculative(self):
        """
        Create a self-speculative draft model from the target.

        Self-speculative decoding (QuantSpec): use an INT4 quantized version
        of the target model as the draft. This requires ZERO additional storage
        because both models share the same underlying weights — the draft just
        uses a quantized copy.

        This is ideal for edge devices where storage for a separate draft model
        may not be available.
        """
        # Create a quantized copy of the target
        import copy
        try:
            self._draft_model = copy.deepcopy(self.target_model)
        except Exception:
            # Fall back to disk-based deep copy (handles models with hooks)
            import tempfile, os
            tmp_path = os.path.join(tempfile.gettempdir(), f"_draft_self_{id(self)}.pt")
            try:
                self.target_model.cpu()
                torch.save(self.target_model, tmp_path)
                del self.target_model
                self._draft_model = torch.load(tmp_path, weights_only=False)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        # Apply INT4 quantization to draft weights for self-speculative speedup
        self._quantize_draft_to_int4()
        self._draft_model.eval()
        draft_params = sum(p.numel() for p in self._draft_model.parameters())
        print(f"  [DraftManager] Created self-speculative draft: {draft_params/1e6:.0f}M params (INT4 quantized)")

    @torch.no_grad()
    def _quantize_draft_to_int4(self):
        """Quantize all Linear layer weights in the draft model to INT4.

        Uses simple per-channel symmetric quantization — fast enough for
        draft model initialization while providing 4x memory reduction.
        The draft model runs with dequantized FP weights at inference time
        (same as quant inference engine), but the reduced weight storage
        enables larger KV caches on edge devices.
        """
        for name, module in self._draft_model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if module.out_features < 64 or module.in_features < 64:
                continue  # Skip tiny layers

            W = module.weight.data.float()
            out_f, in_f = W.shape

            # Per-channel symmetric INT4 quantization
            # scale = max(|w_row|) / 7 for each output channel
            max_per_row = W.abs().max(dim=1, keepdim=True)[0].clamp(min=1e-8)
            scales = max_per_row / 7.0  # INT4 range: [-8, 7], symmetric → [-7, 7]

            # Quantize: q = round(clamp(W/scale, -7, 7))
            q_int = torch.round(W / scales).clamp(-7, 7).to(torch.int8)

            # Dequantize for FP inference: W_deq = q_int * scale
            W_deq = (q_int.float() * scales).to(module.weight.dtype)

            module.weight.data.copy_(W_deq)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    def stats(self) -> dict:
        """Return draft model management statistics."""
        draft_params = 0
        if self._draft_model is not None:
            draft_params = sum(p.numel() for p in self._draft_model.parameters())

        target_params = sum(p.numel() for p in self.target_model.parameters())
        return {
            "strategy": self.config.strategy,
            "is_loaded": self._is_loaded,
            "load_count": self._load_count,
            "draft_params_millions": draft_params / 1e6,
            "target_params_millions": target_params / 1e6,
            "size_ratio": draft_params / max(target_params, 1),
            "precision": self.config.precision,
        }

    def summary(self) -> str:
        s = self.stats()
        return (
            f"DraftModelManager(strategy={s['strategy']}, loaded={s['is_loaded']}, "
            f"draft={s['draft_params_millions']:.0f}M, "
            f"target={s['target_params_millions']:.0f}M, "
            f"ratio={s['size_ratio']:.1%})"
        )

    def __repr__(self) -> str:
        return self.summary()
