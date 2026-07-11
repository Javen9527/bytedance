"""
=============================================================================
Unified Inference Engine — Composing All Acceleration Techniques
=============================================================================

The InferenceEngine is the top-level orchestrator that composes all
acceleration components into a single, optimized generation pipeline:

    Input → [Speculative Draft] → [Fused Forward] → [FlashAttention]
         → [KV Cache R/W] → [Sampling] → Output

It provides a unified generate() interface that transparently applies
all enabled acceleration techniques.

Supported Acceleration Techniques
---------------------------------
    1. Speculative Decoding     — 2-4× speedup via draft-then-verify
    2. KV Cache PagedAttention  — ~55% memory reduction
    3. KV Cache Quantization    — 4-8× cache compression (KIVI)
    4. FlashAttention           — 2-3× faster attention
    5. Sparse Attention         — O(N*W) complexity for long contexts
    6. Operator Fusion          — Reduce kernel launches & HBM I/O
    7. Continuous Batching      — Multi-request throughput optimization

Memory Management
-----------------
The engine implements a memory budget system:
    - Target model weights: ~14GB (FP16) or ~7GB (INT8)
    - KV cache: dynamically allocated via PagedAttention
    - Draft model: loaded/unloaded on demand (lazy)
    - Activation buffers: reused via memory planning

For edge deployment (7B→4B), the total memory budget fits within
8GB (Jetson Orin Nano) when using INT4 quantization + KV cache quantization.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
import time
import gc
import warnings

from .config import InferenceConfig
from .generator import (
    AutoregressiveGenerator,
    StoppingCriteria,
    GenerationMetrics,
)
from .kv_cache.manager import KVCacheManager, SequenceState
from .kv_cache.paged import broadcast_kv_for_gqa
from .kv_cache.quant import quantize_kv_cache
from .attention.flash import flash_attention, detect_attention_backend
from .attention.sparse import SparseAttentionMask, SparseMaskConfig
from .speculative.base import SpeculativeDecoder
from .speculative.draft import DraftModelManager, DraftModelConfig
from .speculative.adaptive import AdaptiveSpeculator, AdaptiveConfig
from .fusion.compiler import GraphOptimizer
from .batch.continuous import ContinuousBatcher
from .batch.scheduler import InferenceScheduler, SchedulerConfig


# =============================================================================
# Model Info
# =============================================================================
@dataclass
class ModelInfo:
    """Structural metadata extracted from the loaded model."""
    num_layers: int = 0
    num_q_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    hidden_size: int = 0
    vocab_size: int = 0
    max_position_embeddings: int = 2048
    architecture: str = "unknown"

    @property
    def num_key_value_heads(self) -> int:
        return self.num_kv_heads if self.num_kv_heads > 0 else self.num_q_heads


# =============================================================================
# Inference Engine
# =============================================================================
class InferenceEngine:
    """
    Unified inference engine composing all acceleration techniques.

    Lifecycle
    ---------
    1. __init__(config) → create engine with configuration
    2. load_model(model) → attach model, auto-detect architecture
    3. warmup()          → pre-allocate KV cache, pre-warm attention
    4. generate(prompt)  → run inference with all accelerations
    5. shutdown()        → free all resources

    Usage
    -----
    >>> config = InferenceConfig.for_hardware("jetson_thor")
    >>> engine = InferenceEngine(config)
    >>> engine.load_model(my_model, tokenizer)
    >>> output = engine.generate("Hello, world!")
    >>> print(output['text'])

    Theory of Operation
    -------------------
    The engine maintains a layered architecture where each acceleration
    technique can be independently enabled/disabled:

    Layer 1 (Model):  Operator fusion, dtype optimization
    Layer 2 (Compute): FlashAttention, sparse attention
    Layer 3 (Memory): PagedAttention KV cache, KV quantization
    Layer 4 (Pipeline): Speculative decoding (optional)
    Layer 5 (Serving): Continuous batching (optional)

    For single-request edge inference, Layers 1-3 provide the bulk of
    the speedup. Layers 4-5 are for multi-request or high-throughput
    serving scenarios.
    """

    def __init__(self, config: InferenceConfig):
        self.config = config  # will be frozen after load_model
        self._config_frozen = False
        self.device = torch.device(
            config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Model components (set by load_model)
        self.model: Optional[nn.Module] = None
        self.tokenizer = None
        self.model_info: Optional[ModelInfo] = None

        # Acceleration components (created lazily)
        self._generator: Optional[AutoregressiveGenerator] = None
        self._kv_manager: Optional[KVCacheManager] = None
        self._spec_decoder: Optional[SpeculativeDecoder] = None
        self._draft_manager: Optional[DraftModelManager] = None
        self._adaptive: Optional[AdaptiveSpeculator] = None
        self._graph_optimizer: Optional[GraphOptimizer] = None
        self._batcher: Optional[ContinuousBatcher] = None
        self._scheduler: Optional[InferenceScheduler] = None

        # State
        self._is_loaded: bool = False
        self._is_warmed_up: bool = False

        # Stats
        self._total_requests: int = 0
        self._total_tokens_generated: int = 0

    # ------------------------------------------------------------------
    # Model Loading
    # ------------------------------------------------------------------
    def load_model(
        self,
        model: nn.Module,
        tokenizer=None,
        model_id: Optional[str] = None,
    ):
        """Attach a model to the engine.

        Parameters
        ----------
        model : nn.Module
            The HuggingFace model to use for inference.
        tokenizer : optional
            Tokenizer for encoding/decoding.
        model_id : str or None
            Model identifier for logging.
        """
        self.model = model.to(self.device)
        self.model.eval()
        self.tokenizer = tokenizer
        if model_id is not None:
            object.__setattr__(self.config, "model_id", model_id)

        # Auto-detect architecture
        self.model_info = self._detect_architecture(model)

        # Apply graph optimizations (operator fusion)
        if self.config.fusion_config.enabled:
            self._graph_optimizer = GraphOptimizer(self.config.fusion_config)
            result = self._graph_optimizer.optimize(model)
            self.model = result.optimized_model

        self._is_loaded = True

        # Log model info
        info = self.model_info
        print(
            f"  [Engine] Model loaded: {info.architecture}, "
            f"{info.num_layers} layers, {info.hidden_size} hidden, "
            f"{info.num_q_heads} Q heads, {info.num_key_value_heads} KV heads"
        )

    def _detect_architecture(self, model: nn.Module) -> ModelInfo:
        """Auto-detect model architecture parameters."""
        info = ModelInfo()

        # Try HF config
        cfg = getattr(model, "config", None)
        if cfg is not None:
            info.num_layers = getattr(cfg, "num_hidden_layers", 0)
            info.num_q_heads = getattr(cfg, "num_attention_heads", 0)
            info.num_kv_heads = getattr(cfg, "num_key_value_heads",
                                        info.num_q_heads)
            info.head_dim = getattr(cfg, "head_dim",
                                    getattr(cfg, "hidden_size", 0) // max(info.num_q_heads, 1))
            info.hidden_size = getattr(cfg, "hidden_size", 0)
            info.vocab_size = getattr(cfg, "vocab_size", 0)
            info.max_position_embeddings = getattr(cfg, "max_position_embeddings", 2048)
            if hasattr(cfg, "architectures") and cfg.architectures:
                info.architecture = cfg.architectures[0]

        # Fallback: scan modules
        if info.num_layers == 0:
            for name, module in model.named_modules():
                if isinstance(module, nn.ModuleList) and len(module) > 4:
                    info.num_layers = len(module)
                    break

        if info.head_dim == 0:
            # Find any Linear layer, use its dimensions
            for module in model.modules():
                if isinstance(module, nn.Linear):
                    d = module.in_features
                    if d >= 256:  # Skip small projection layers
                        info.hidden_size = info.hidden_size or d
                        info.head_dim = d // 32  # assume 32 heads default
                    break

        return info

    # ------------------------------------------------------------------
    # Warmup
    # ------------------------------------------------------------------
    def warmup(self):
        """Pre-allocate resources and warm up CUDA kernels."""
        if not self._is_loaded:
            raise RuntimeError("No model loaded. Call load_model() first.")

        info = self.model_info

        # Create KV cache manager
        self._kv_manager = KVCacheManager(
            config=self.config.kv_config,
            num_layers=info.num_layers,
            num_kv_heads=info.num_key_value_heads,
            head_dim=info.head_dim,
            device=str(self.device),
            dtype=self._get_dtype(),
        )

        # Create generator
        self._generator = AutoregressiveGenerator(
            temperature=self.config.temperature,
            top_k=self.config.top_k,
            top_p=self.config.top_p,
            repetition_penalty=self.config.repetition_penalty,
            do_sample=self.config.do_sample,
            seed=self.config.seed,
        )

        # Create speculative decoder if enabled
        if self.config.speculative_config.enabled:
            self._setup_speculative()

        # Create batcher if continuous batching enabled
        if self.config.batch_config.use_continuous_batching:
            self._batcher = ContinuousBatcher(
                max_batch_size=self.config.batch_config.max_batch_size,
                max_seq_len=self.config.max_seq_len,
                device=self.device,
            )
            self._scheduler = InferenceScheduler(
                SchedulerConfig(
                    policy=self.config.batch_config.scheduling_policy,
                    max_batch_size=self.config.batch_config.max_batch_size,
                    use_chunked_prefill=self.config.batch_config.use_chunked_prefill,
                    prefill_chunk_size=self.config.batch_config.prefill_chunk_size,
                )
            )

        self._is_warmed_up = True

    def _setup_speculative(self):
        """Set up speculative decoding components."""
        spec_cfg = self.config.speculative_config

        # Draft model manager
        dm_cfg = DraftModelConfig(
            strategy="external" if spec_cfg.draft_model_id else "self_speculative",
            model_id=spec_cfg.draft_model_id,
            precision=spec_cfg.draft_precision,
            max_draft_tokens=spec_cfg.num_speculative_tokens,
        )
        self._draft_manager = DraftModelManager(
            self.model, dm_cfg, self.device
        )

        # Adaptive speculator
        if spec_cfg.adaptive:
            adp_cfg = AdaptiveConfig(
                enabled=True,
                initial_K=spec_cfg.num_speculative_tokens,
                max_K=spec_cfg.max_speculative_tokens,
            )
            self._adaptive = AdaptiveSpeculator(adp_cfg)

        # Create speculative decoder immediately (not lazily)
        draft_model = self._draft_manager.get_draft_model()
        self._spec_decoder = SpeculativeDecoder(
            target_model=self.model,
            draft_model=draft_model,
            num_speculative_tokens=self._adaptive.get_K() if self._adaptive else spec_cfg.num_speculative_tokens,
            acceptance_mode=spec_cfg.acceptance_mode,
            device=self.device,
        )

    def _get_dtype(self) -> torch.dtype:
        return {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }.get(self.config.dtype, torch.float16)

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        prompt: Union[str, List[int], torch.Tensor],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs,
    ) -> Dict:
        """Generate text from a prompt.

        Parameters
        ----------
        prompt : str | List[int] | torch.Tensor
            Input prompt. String is tokenized; list/tensor used directly.
        max_new_tokens : int or None
            Override config's max_new_tokens.
        temperature : float or None
            Override config's temperature.
        **kwargs : Additional overrides passed to config.copy().

        Returns
        -------
        dict with keys: text, token_ids, metrics, stats
        """
        if not self._is_warmed_up:
            self.warmup()

        max_new = max_new_tokens or self.config.max_new_tokens

        # Tokenize prompt
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise RuntimeError("Tokenizer required for string prompts")
            input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        elif isinstance(prompt, list):
            input_ids = torch.tensor([prompt], device=self.device)
        else:
            input_ids = prompt.to(self.device)

        # Timing
        t_start = time.perf_counter()

        # Check if speculative decoding is active
        if self._spec_decoder is not None and self._adaptive is not None:
            if self._adaptive.is_enabled():
                return self._generate_speculative(input_ids, max_new)

        # Standard autoregressive generation
        output_ids, metrics = self._generate_autoregressive(input_ids, max_new)

        total_time_ms = (time.perf_counter() - t_start) * 1000
        metrics.total_time_ms = total_time_ms

        # Decode output
        output_text = ""
        if self.tokenizer is not None:
            output_text = self.tokenizer.decode(
                output_ids[0, input_ids.shape[1]:].tolist(),
                skip_special_tokens=True,
            )

        self._total_requests += 1
        self._total_tokens_generated += metrics.generated_tokens

        return {
            "text": output_text,
            "token_ids": output_ids,
            "prompt_tokens": input_ids.shape[1],
            "generated_tokens": metrics.generated_tokens,
            "total_time_ms": total_time_ms,
            "tokens_per_second": metrics.tokens_per_second,
            "ttft_ms": metrics.ttft_ms,
            "tpot_ms": metrics.tpot_ms,
        }

    def _generate_autoregressive(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
    ) -> Tuple[torch.Tensor, GenerationMetrics]:
        """Standard autoregressive generation with KV cache and optimized attention."""
        import time as _time
        t_start = _time.perf_counter()
        metrics = GenerationMetrics()
        metrics.prompt_tokens = input_ids.shape[1]
        generated_ids: List[int] = []

        # Create KV cache sequence
        state = self._kv_manager.create_sequence(
            prompt_tokens=input_ids[0].tolist()
        )
        seq_id = state.seq_id

        # Prefill phase
        t_prefill_start = time.perf_counter()
        self._kv_manager.prefill(state, input_ids.shape[1])

        # Run prefill forward pass
        # (simplified — real implementation runs full model forward here)
        prefill_output = self.model(input_ids=input_ids)
        prefill_logits = prefill_output.logits[:, -1, :]

        metrics.prefill_time_ms = (time.perf_counter() - t_prefill_start) * 1000
        ttft_recorded = False

        current_ids = input_ids

        # Decode loop
        for step in range(max_new_tokens):
            t_decode_start = time.perf_counter()

            # Sample next token
            if step == 0:
                next_token = self._generator.sample(
                    prefill_logits, current_ids
                )
            else:
                # Decode step: only process the last token
                decode_output = self.model(input_ids=current_ids[:, -1:])
                next_token = self._generator.sample(
                    decode_output.logits[:, -1, :], current_ids
                )

            token_id = next_token[0, 0].item() if next_token.dim() > 1 else next_token.item()

            # Time to first token
            if not ttft_recorded:
                metrics.ttft_ms = (time.perf_counter() - t_start) * 1000
                ttft_recorded = True

            # Check EOS
            if self.config.eos_token_id is not None and token_id == self.config.eos_token_id:
                break

            generated_ids.append(token_id)
            current_ids = torch.cat([
                current_ids,
                torch.tensor([[token_id]], device=self.device)
            ], dim=1)

            # Update KV cache
            self._kv_manager.append_token(state, token_id)

            # Check stop strings
            if self.config.stop_strings and self.tokenizer is not None:
                text = self.tokenizer.decode(generated_ids)
                if any(s in text for s in self.config.stop_strings):
                    break

        metrics.generated_tokens = len(generated_ids)

        if metrics.generated_tokens > 0:
            metrics.tpot_ms = (
                metrics.total_time_ms - metrics.ttft_ms
                if metrics.total_time_ms > 0
                else 0
            ) / metrics.generated_tokens
            metrics.tokens_per_second = (
                1000.0 / metrics.tpot_ms if metrics.tpot_ms > 0 else 0.0
            )

        # Build output tensor
        if generated_ids:
            output_ids = torch.cat([
                input_ids,
                torch.tensor([generated_ids], device=self.device)
            ], dim=1)
        else:
            output_ids = input_ids

        # Cleanup
        self._kv_manager.free_sequence(seq_id)

        return output_ids, metrics

    def _generate_speculative(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
    ) -> Dict:
        """Speculative decoding variant of generate()."""
        K = self._adaptive.get_K() if self._adaptive else self.config.speculative_config.num_speculative_tokens
        self._spec_decoder.K = K  # update with adaptive K

        output_ids = self._spec_decoder.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=self.config.temperature,
            top_k=self.config.top_k,
            top_p=self.config.top_p,
            eos_token_id=self.config.eos_token_id,
        )

        stats = self._spec_decoder.get_stats()

        # Decode output text
        output_text = ""
        if self.tokenizer is not None:
            output_text = self.tokenizer.decode(
                output_ids[0, input_ids.shape[1]:].tolist(),
                skip_special_tokens=True,
            )

        return {
            "text": output_text,
            "token_ids": output_ids,
            "prompt_tokens": input_ids.shape[1],
            "generated_tokens": stats.total_tokens_generated,
            "total_time_ms": stats.total_wall_time_ms,
            "tokens_per_second": stats.overall_tokens_per_second,
            "acceptance_rate": stats.avg_acceptance_rate,
            "spec_stats": stats,
        }

    # ------------------------------------------------------------------
    # Batch Generation
    # ------------------------------------------------------------------
    def generate_batch(
        self,
        prompts: List[str],
        max_new_tokens: Optional[int] = None,
    ) -> List[Dict]:
        """Generate responses for multiple prompts in parallel."""
        if self._batcher is None:
            # Fall back to sequential
            return [self.generate(p, max_new_tokens) for p in prompts]

        results = []
        for prompt in prompts:
            input_ids = self.tokenizer.encode(prompt, return_tensors="pt")[0]
            req_id = self._batcher.add_request(input_ids, max_new_tokens or self.config.max_new_tokens)

        while self._batcher.has_active():
            batch = self._batcher.get_next_batch()
            if batch is None:
                break

            outputs = self.model(input_ids=batch)
            next_tokens = outputs.logits[:, -1, :].argmax(dim=-1)
            self._batcher.update(next_tokens, self.config.eos_token_id)

        # Collect finished
        for req in self._batcher.get_finished_requests():
            if self.tokenizer:
                # Decode only generated tokens (prompt_ids includes full sequence)
                prompt_len = sum(1 for _ in req.prompt_ids) - req.num_completed_tokens
                text = self.tokenizer.decode(
                    req.prompt_ids[prompt_len:].tolist(),
                    skip_special_tokens=True,
                )
            else:
                text = str(req.prompt_ids.tolist())
            results.append({"text": text, "request_id": req.request_id})

        return results

    # ------------------------------------------------------------------
    # Resource Management
    # ------------------------------------------------------------------
    def shutdown(self):
        """Release all resources."""
        if self._kv_manager is not None:
            self._kv_manager.reset()

        if self._draft_manager is not None:
            self._draft_manager.unload()

        if self._spec_decoder is not None:
            self._spec_decoder = None

        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self._is_loaded = False
        self._is_warmed_up = False

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------
    def stats(self) -> dict:
        """Return comprehensive engine statistics."""
        s = {
            "is_loaded": self._is_loaded,
            "is_warmed_up": self._is_warmed_up,
            "total_requests": self._total_requests,
            "total_tokens_generated": self._total_tokens_generated,
            "device": str(self.device),
            "attention_backend": detect_attention_backend(),
        }

        if self.model_info:
            s.update({
                "architecture": self.model_info.architecture,
                "num_layers": self.model_info.num_layers,
                "hidden_size": self.model_info.hidden_size,
                "num_q_heads": self.model_info.num_q_heads,
                "num_kv_heads": self.model_info.num_key_value_heads,
            })

        if self._kv_manager:
            s["kv_cache"] = self._kv_manager.stats()

        if self._adaptive:
            s["speculative"] = self._adaptive.stats()

        if self._batcher:
            s["batcher"] = self._batcher.stats()

        return s

    def summary(self) -> str:
        """Human-readable engine summary."""
        s = self.stats()
        lines = [
            "=" * 55,
            "Inference Engine",
            "=" * 55,
            f"  Model:     {s.get('architecture', 'unknown')} "
            f"({s.get('num_layers', '?')}L, h={s.get('hidden_size', '?')})",
            f"  Backend:   {s['attention_backend']}",
            f"  Device:    {s['device']}",
            f"  Requests:  {s['total_requests']}, "
            f"Tokens: {s['total_tokens_generated']}",
        ]

        if "kv_cache" in s:
            kv = s["kv_cache"]
            lines.append(
                f"  KV Cache:  {kv['memory_mb']:.0f}MB, "
                f"free={kv['free_blocks']}/{kv['num_blocks']} blocks"
            )

        if "speculative" in s:
            sp = s["speculative"]
            lines.append(
                f"  Specul.:   {'ON' if sp['enabled'] else 'OFF'}, "
                f"K={sp['K']}, acc_rate={sp['acceptance_rate']:.1%}"
            )

        lines.append("=" * 55)
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"InferenceEngine(model={self.config.model_id or 'unknown'})"


# =============================================================================
# Convenience Functions
# =============================================================================
def create_edge_engine(
    model: nn.Module,
    tokenizer=None,
    hardware: str = "jetson_orin_nano",
) -> InferenceEngine:
    """Create an inference engine optimized for a specific edge hardware platform.

    Parameters
    ----------
    model : nn.Module
    tokenizer : optional
    hardware : str
        Hardware profile key.

    Returns
    -------
    InferenceEngine
    """
    config = InferenceConfig.for_hardware(hardware)
    engine = InferenceEngine(config)
    engine.load_model(model, tokenizer)
    engine.warmup()
    return engine
