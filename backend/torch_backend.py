"""
=============================================================================
PyTorch Backend — Reference CPU/CUDA Implementation
=============================================================================

The default backend using pure PyTorch. Supports all acceleration
techniques via the inference engine:
    - FlashAttention (via SDPA or flash_attn package)
    - PagedAttention KV cache
    - Operator fusion (torch.fx)
    - Speculative decoding
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict, Optional
import os

from .base import InferenceBackend, BackendConfig
from inference.engine import InferenceEngine, create_edge_engine
from inference.config import InferenceConfig


TORCH_BACKEND_CONFIG = BackendConfig(
    name="torch",
    device="cuda" if torch.cuda.is_available() else "cpu",
    fp16_support=torch.cuda.is_available(),
    int8_support=True,  # via bitsandbytes
    int4_support=True,  # via bitsandbytes
    flash_attn_support=hasattr(torch.nn.functional, "scaled_dot_product_attention"),
    paged_attention_support=True,
    max_batch_size=64 if torch.cuda.is_available() else 4,
    max_seq_len=32768 if torch.cuda.is_available() else 4096,
)


class TorchBackend(InferenceBackend):
    """PyTorch inference backend with all software acceleration techniques.

    Usage
    -----
    >>> backend = TorchBackend()
    >>> backend.compile(model)
    >>> output = backend.infer(input_ids, max_new_tokens=256)
    """

    def __init__(self, config: BackendConfig = None):
        super().__init__(config or TORCH_BACKEND_CONFIG)
        self._engine: Optional[InferenceEngine] = None

    def compile(self, model: nn.Module, tokenizer=None, **kwargs) -> nn.Module:
        """Set up the inference engine with the model."""
        inf_cfg = InferenceConfig(
            backend="torch",
            device=self.config.device,
            max_batch_size=self.config.max_batch_size,
            max_seq_len=self.config.max_seq_len,
            attention_config=InferenceConfig.__dataclass_fields__["attention_config"].type(
                impl="sdpa"
            ),
        )
        self._engine = InferenceEngine(inf_cfg)
        self._engine.load_model(model, tokenizer)
        self._engine.warmup()
        self._model = model
        self._compiled = True
        return model

    def infer(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        **kwargs,
    ) -> torch.Tensor:
        """Run inference using the PyTorch inference engine."""
        if not self._compiled or self._engine is None:
            raise RuntimeError("Backend not compiled. Call compile() first.")

        result = self._engine.generate(
            prompt=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        return result["token_ids"]

    def export(self, path: str, **kwargs):
        """Export model using torch.save (FP32/FP16 checkpoint)."""
        if self._model is None:
            raise RuntimeError("No model to export.")
        os.makedirs(path, exist_ok=True)
        save_path = os.path.join(path, "model.pt")
        torch.save(self._model.state_dict(), save_path)
        print(f"  [TorchBackend] Exported to {save_path}")

    def summary(self) -> str:
        base = super().summary()
        return f"{base}, compiled={self._compiled}"
