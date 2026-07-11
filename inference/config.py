"""
=============================================================================
Inference Configuration
=============================================================================

Central configuration for all inference acceleration techniques.
Provides type-safe, validated configuration objects for:

    - Autoregressive generation (sampling, stopping, logit processing)
    - KV cache management (PagedAttention, cache quantization, eviction)
    - Speculative decoding (draft model, verification, adaptive scheduling)
    - Attention optimization (FlashAttention, sparse patterns, windowing)
    - Operator fusion & graph optimization
    - Continuous batching & request scheduling
    - Hardware backend selection

Hardware-Targeted Configs
-------------------------
Use ``InferenceConfig.for_hardware()`` to auto-configure for common
edge deployment platforms:

    >>> cfg = InferenceConfig.for_hardware("jetson_orin_nano")

Serialization
-------------
Configs can be serialized to/from JSON for reproducibility:

    >>> cfg.to_json("inference_config.json")
    >>> cfg2 = InferenceConfig.from_json("inference_config.json")
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Optional, Dict, Literal, Union, List, Tuple
from pathlib import Path


# =============================================================================
# Hardware profiles — optimized for common edge inference platforms
# =============================================================================
HARDWARE_INFERENCE_PROFILES: Dict[str, dict] = {
    "jetson_orin_nano": {
        "description": "NVIDIA Jetson Orin Nano 8GB — TensorRT-LLM INT4 inference",
        "max_batch_size": 1,
        "max_seq_len": 4096,
        "attention_impl": "sdpa",
        "kv_cache_dtype": "fp16",
        "kv_page_size": 16,
        "use_speculative": False,
        "use_fusion": True,
        "backend": "tensorrt",
    },
    "jetson_thor": {
        "description": "NVIDIA Jetson Thor — FP8 inference with vLLM",
        "max_batch_size": 4,
        "max_seq_len": 8192,
        "attention_impl": "flash_attn",
        "kv_cache_dtype": "fp8",
        "kv_page_size": 32,
        "use_speculative": True,
        "num_speculative_tokens": 4,
        "use_fusion": True,
        "backend": "tensorrt",
    },
    "snapdragon_8gen3": {
        "description": "Qualcomm Snapdragon 8 Gen 3 — QNN NPU INT4",
        "max_batch_size": 1,
        "max_seq_len": 2048,
        "attention_impl": "sdpa",
        "kv_cache_dtype": "int8",
        "kv_page_size": 8,
        "use_speculative": False,
        "use_fusion": False,
        "backend": "onnx",
    },
    "ryzen_ai": {
        "description": "AMD Ryzen AI — NPU+iGPU hybrid ONNX Runtime",
        "max_batch_size": 2,
        "max_seq_len": 4096,
        "attention_impl": "flash_attn",
        "kv_cache_dtype": "fp16",
        "kv_page_size": 16,
        "use_speculative": False,
        "use_fusion": True,
        "backend": "onnx",
    },
    "apple_ane": {
        "description": "Apple Neural Engine — Core ML INT4",
        "max_batch_size": 1,
        "max_seq_len": 2048,
        "attention_impl": "sdpa",
        "kv_cache_dtype": "fp16",
        "kv_page_size": 8,
        "use_speculative": False,
        "use_fusion": False,
        "backend": "coreml",
    },
    "generic_edge_cpu": {
        "description": "General-purpose ARM/x86 CPU — llama.cpp GGUF Q4_K_M",
        "max_batch_size": 1,
        "max_seq_len": 4096,
        "attention_impl": "naive",
        "kv_cache_dtype": "fp32",
        "kv_page_size": 16,
        "use_speculative": False,
        "use_fusion": False,
        "backend": "torch",
    },
    "datacenter_gpu": {
        "description": "Datacenter GPU (A100/H100) — maximum throughput",
        "max_batch_size": 64,
        "max_seq_len": 32768,
        "attention_impl": "flash_attn",
        "kv_cache_dtype": "fp16",
        "kv_page_size": 64,
        "use_speculative": True,
        "num_speculative_tokens": 8,
        "use_fusion": True,
        "use_continuous_batching": True,
        "backend": "torch",
    },
}


# =============================================================================
# Sub-configs
# =============================================================================
@dataclass
class KVConfig:
    """KV cache configuration.

    Attributes
    ----------
    max_cache_tokens : int
        Maximum total tokens in KV cache across all sequences.
    page_size : int
        Number of tokens per page in PagedAttention block table.
        Powers of 2 recommended (8, 16, 32, 64).
    dtype : str
        Storage dtype for KV cache: "fp32", "fp16", "bf16", "fp8", "int8".
    cache_bit_width : int or None
        If set, quantize KV cache to this bit width (2 or 4 for KIVI-style).
        None means no KV quantization.
    eviction_policy : str
        Cache eviction policy: "lru", "lfu", "h2o", "streaming_llm".
    num_initial_tokens : int
        Number of initial tokens to always keep (for StreamingLLM eviction).
    num_recent_tokens : int
        Number of recent tokens to always keep (for StreamingLLM eviction).
    enable_prefix_cache : bool
        Share KV cache blocks across requests with common prefixes.
    gpu_memory_utilization : float
        Fraction of GPU memory to reserve for KV cache (0.0-1.0).
    """
    max_cache_tokens: int = 8192
    page_size: int = 16
    dtype: Literal["fp32", "fp16", "bf16", "fp8", "int8"] = "fp16"
    cache_bit_width: Optional[int] = None
    eviction_policy: Literal["lru", "lfu", "h2o", "streaming_llm"] = "lru"
    num_initial_tokens: int = 4
    num_recent_tokens: int = 512
    enable_prefix_cache: bool = True
    gpu_memory_utilization: float = 0.90


@dataclass
class SpeculativeConfig:
    """Speculative decoding configuration.

    Attributes
    ----------
    enabled : bool
        Whether to use speculative decoding.
    draft_model_id : str or None
        HF model ID for the draft model. None for self-speculative (quantized target).
    num_speculative_tokens : int
        Number of tokens to generate speculatively (K). Typical: 3-8.
    acceptance_mode : str
        "strict" — reject on first mismatch
        "relaxed" — rejection sampling with modified distribution (Chen 2023)
    draft_precision : str
        Precision for draft model: "fp16", "int8", "int4".
    adaptive : bool
        Enable Nightjar-style adaptive scheduling.
    min_acceptance_rate : float
        If adaptive and acceptance rate falls below this, disable speculation.
    max_speculative_tokens : int
        Upper bound for adaptive K adjustment.
    draft_cache_device : str or None
        Device to keep draft model on. None = same as target.
    """
    enabled: bool = False
    draft_model_id: Optional[str] = None
    num_speculative_tokens: int = 5
    acceptance_mode: Literal["strict", "relaxed"] = "relaxed"
    draft_precision: Literal["fp16", "int8", "int4"] = "int8"
    adaptive: bool = True
    min_acceptance_rate: float = 0.5
    max_speculative_tokens: int = 12
    draft_cache_device: Optional[str] = None


@dataclass
class AttentionConfig:
    """Attention optimization configuration.

    Attributes
    ----------
    impl : str
        Backend implementation:
        - "flash_attn": FlashAttention-2/3 (requires flash_attn package)
        - "sdpa": PyTorch's F.scaled_dot_product_attention (auto-selects best)
        - "naive": Manual softmax(QK^T/sqrt(d))V computation
    sparse_pattern : str or None
        Sparse attention pattern: "sliding_window", "dilated", "global_local", "strided".
    window_size : int or None
        Window size for sliding window attention patterns.
    num_global_tokens : int
        Number of global attention tokens (for global_local pattern).
    dilation : int
        Dilation factor for dilated sliding window.
    use_alibi : bool
        Use ALiBi position bias (helps with length extrapolation).
    use_gqa_broadcast : bool
        Optimize GQA/MQA by broadcasting K/V to all query heads efficiently.
    softmax_scale : float or None
        Custom softmax scale. None = 1/sqrt(head_dim).
    dropout_p : float
        Attention dropout probability (0.0 for inference).
    """
    impl: Literal["flash_attn", "sdpa", "naive"] = "sdpa"
    sparse_pattern: Optional[Literal["sliding_window", "dilated", "global_local", "strided"]] = None
    window_size: Optional[int] = None
    num_global_tokens: int = 4
    dilation: int = 1
    use_alibi: bool = False
    use_gqa_broadcast: bool = True
    softmax_scale: Optional[float] = None
    dropout_p: float = 0.0


@dataclass
class FusionConfig:
    """Operator fusion & graph optimization configuration.

    Attributes
    ----------
    enabled : bool
        Whether to apply graph-level fusion optimizations.
    fuse_layernorm_linear : bool
        Fuse LayerNorm/RMSNorm with subsequent Linear layer.
    fuse_activation_linear : bool
        Fuse GELU/SiLU activation with subsequent Linear.
    fuse_residual_layernorm : bool
        Fuse residual add with LayerNorm.
    fuse_qkv_projections : bool
        Merge separate Q, K, V projections into a single fused matmul.
    fuse_rope_qk : bool
        Fuse RoPE application with QK computation.
    constant_folding : bool
        Compile-time evaluation of constant expressions.
    dead_code_elimination : bool
        Remove unused subgraphs.
    memory_planning : bool
        Pre-allocate and reuse intermediate buffers.
    max_fusion_size : int
        Maximum number of operations in a single fusion group.
    """
    enabled: bool = True
    fuse_layernorm_linear: bool = True
    fuse_activation_linear: bool = True
    fuse_residual_layernorm: bool = True
    fuse_qkv_projections: bool = True
    fuse_rope_qk: bool = True
    constant_folding: bool = True
    dead_code_elimination: bool = True
    memory_planning: bool = True
    max_fusion_size: int = 256


@dataclass
class BatchConfig:
    """Continuous batching & scheduling configuration.

    Attributes
    ----------
    use_continuous_batching : bool
        Enable continuous (in-flight) batching.
    max_batch_size : int
        Maximum number of concurrent requests.
    max_waiting_requests : int
        Maximum requests queued before rejecting.
    scheduling_policy : str
        Request scheduling: "fifo", "priority", "prefill_first".
    use_chunked_prefill : bool
        Split long prefill into chunks interleaved with decode (SARATHI).
    prefill_chunk_size : int
        Tokens per prefill chunk.
    max_prefill_tokens : int
        Maximum total prefill tokens across all requests in one batch.
    prefill_decode_disaggregation : bool
        Separate prefill and decode phases across nodes.
    timeout_ms : int
        Maximum time a request can wait before being processed.
    """
    use_continuous_batching: bool = False
    max_batch_size: int = 8
    max_waiting_requests: int = 256
    scheduling_policy: Literal["fifo", "priority", "prefill_first"] = "fifo"
    use_chunked_prefill: bool = True
    prefill_chunk_size: int = 512
    max_prefill_tokens: int = 8192
    prefill_decode_disaggregation: bool = False
    timeout_ms: int = 30000


# =============================================================================
# Validation helpers
# =============================================================================
def _check_positive(v: float, name: str) -> float:
    if v <= 0:
        raise ValueError(f"{name} must be positive; got {v}")
    return v


def _check_in_range(v: float, lo: float, hi: float, name: str) -> float:
    if not (lo <= v <= hi):
        raise ValueError(f"{name} must be in [{lo}, {hi}]; got {v}")
    return v


# =============================================================================
# Main InferenceConfig
# =============================================================================
@dataclass
class InferenceConfig:
    """
    Unified inference configuration with all acceleration sub-configs.

    Theory of Operation
    -------------------
    The inference engine composes multiple acceleration techniques into a
    single optimized generation pipeline. The configuration follows the
    "hardware-first" philosophy: select a hardware profile that sets sensible
    defaults, then override individual settings as needed.

    Pipeline Order (per token):
        1. Speculative draft generation (if enabled)
        2. Fused operator execution (graph-optimized model forward)
        3. Optimized attention (FlashAttention / sparse / sliding window)
        4. KV cache read/write with PagedAttention
        5. Sampling & logit processing

    Parameters
    ----------
    model_id : str or None
        Model path or HF model ID.
    max_seq_len : int
        Maximum total sequence length (prompt + generation).
    max_new_tokens : int
        Maximum number of tokens to generate.
    temperature : float
        Sampling temperature. 0.0 = greedy, > 0.0 = sampling.
    top_p : float
        Nucleus sampling threshold. 1.0 = no filtering.
    top_k : int
        Top-k filtering. 0 = disabled.
    repetition_penalty : float
        Penalize repeated tokens. 1.0 = no penalty, > 1.0 = penalty.
    do_sample : bool
        Whether to sample (True) or use greedy (False).
    stop_strings : list of str
        Stop generation when any of these strings is produced.
    pad_token_id : int or None
        Padding token ID.
    eos_token_id : int or None
        End-of-sequence token ID.
    seed : int
        Random seed for reproducibility (-1 = no seed).
    kv_config : KVConfig
        KV cache management configuration.
    speculative_config : SpeculativeConfig
        Speculative decoding configuration.
    attention_config : AttentionConfig
        Attention optimization configuration.
    fusion_config : FusionConfig
        Operator fusion & graph optimization configuration.
    batch_config : BatchConfig
        Continuous batching configuration.
    hardware_profile : str or None
        Pre-defined hardware profile key. Overrides individual settings.
    backend : str
        Hardware backend: "torch", "tensorrt", "onnx", "coreml", "llama_cpp".
    dtype : str
        Model computation dtype.
    device : str or None
        Device to run on. None = auto-detect.
    output_dir : str
        Directory for logs and generated outputs.
    """
    # ---- Model ----
    model_id: Optional[str] = None

    # ---- Generation ----
    max_seq_len: int = 4096
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    do_sample: bool = True
    stop_strings: List[str] = field(default_factory=list)
    pad_token_id: Optional[int] = None
    eos_token_id: Optional[int] = None

    # ---- Sub-configs ----
    kv_config: KVConfig = field(default_factory=KVConfig)
    speculative_config: SpeculativeConfig = field(default_factory=SpeculativeConfig)
    attention_config: AttentionConfig = field(default_factory=AttentionConfig)
    fusion_config: FusionConfig = field(default_factory=FusionConfig)
    batch_config: BatchConfig = field(default_factory=BatchConfig)

    # ---- Runtime ----
    hardware_profile: Optional[str] = None
    backend: Literal["torch", "tensorrt", "onnx", "coreml", "llama_cpp"] = "torch"
    dtype: Literal["float32", "float16", "bfloat16"] = "float16"
    device: Optional[str] = None
    seed: int = 42
    output_dir: str = "./inference_output"

    # ---- Internal ----
    _frozen: bool = field(default=False, repr=False, init=False)

    def __post_init__(self):
        """Validate and apply hardware profile."""
        # Apply hardware profile first
        if self.hardware_profile is not None:
            profile = HARDWARE_INFERENCE_PROFILES.get(self.hardware_profile)
            if profile is None:
                available = list(HARDWARE_INFERENCE_PROFILES.keys())
                raise ValueError(
                    f"Unknown hardware_profile '{self.hardware_profile}'. "
                    f"Available: {available}"
                )

            # Map profile keys to sub-config field names
            _PROFILE_KEY_MAP = {
                # KVConfig
                "max_cache_tokens": ("kv_config", "max_cache_tokens"),
                "kv_cache_dtype": ("kv_config", "dtype"),
                "kv_page_size": ("kv_config", "page_size"),
                "eviction_policy": ("kv_config", "eviction_policy"),
                "cache_bit_width": ("kv_config", "cache_bit_width"),
                # SpeculativeConfig
                "use_speculative": ("speculative_config", "enabled"),
                "num_speculative_tokens": ("speculative_config", "num_speculative_tokens"),
                "draft_model_id": ("speculative_config", "draft_model_id"),
                # AttentionConfig
                "attention_impl": ("attention_config", "impl"),
                "sparse_pattern": ("attention_config", "sparse_pattern"),
                "window_size": ("attention_config", "window_size"),
                # FusionConfig
                "use_fusion": ("fusion_config", "enabled"),
                # BatchConfig
                "use_continuous_batching": ("batch_config", "use_continuous_batching"),
                "max_batch_size": ("batch_config", "max_batch_size"),
                # InferenceConfig top-level
                "backend": ("_self", "backend"),
                "description": ("_skip", None),
            }

            for k, v in profile.items():
                if k not in _PROFILE_KEY_MAP:
                    continue
                target = _PROFILE_KEY_MAP[k]
                if target[0] == "_skip":
                    continue
                elif target[0] == "_self":
                    setattr(self, target[1], v)
                else:
                    sub_cfg = getattr(self, target[0])
                    setattr(sub_cfg, target[1], v)

        # Validate numeric params
        self.max_seq_len = _check_positive(self.max_seq_len, "max_seq_len")
        self.max_new_tokens = _check_positive(self.max_new_tokens, "max_new_tokens")
        self.temperature = max(0.0, self.temperature)  # 0.0 = greedy
        self.top_p = _check_in_range(self.top_p, 0.0, 1.0, "top_p")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0; got {self.top_k}")
        self.repetition_penalty = _check_positive(self.repetition_penalty, "repetition_penalty")
        self.seed = _check_positive(self.seed + 1, "seed + 1") - 1  # allow -1

        # Validate consistency
        if self.temperature == 0.0 and self.do_sample:
            import warnings
            warnings.warn("temperature=0.0 with do_sample=True; switching to greedy.")
            self.do_sample = False

        if self.speculative_config.enabled and self.batch_config.max_batch_size > 1:
            import warnings
            warnings.warn(
                "Speculative decoding with batch_size > 1 may have suboptimal "
                "performance. Consider batch_size=1 for speculative mode."
            )

    # ==================================================================
    # Immutability
    # ==================================================================
    def freeze(self) -> "InferenceConfig":
        """Prevent further modifications. Call before passing to engine."""
        object.__setattr__(self, "_frozen", True)
        return self

    def __setattr__(self, name, value):
        if getattr(self, "_frozen", False):
            raise RuntimeError(
                f"Cannot modify frozen InferenceConfig. "
                f"Use config.copy({name}={value!r}) to create a new config."
            )
        super().__setattr__(name, value)

    def copy(self, **overrides) -> "InferenceConfig":
        """Create a deep copy with optional field overrides.

        Example:
            >>> base = InferenceConfig.for_hardware("jetson_thor")
            >>> tuned = base.copy(max_new_tokens=1024, temperature=0.3)
        """
        cfg = copy.deepcopy(self)
        object.__setattr__(cfg, "_frozen", False)
        for k, v in overrides.items():
            if not hasattr(cfg, k):
                raise AttributeError(f"InferenceConfig has no field '{k}'")
            object.__setattr__(cfg, k, v)
        return cfg

    # ==================================================================
    # Factory methods
    # ==================================================================
    @classmethod
    def for_hardware(cls, profile: str, **overrides) -> "InferenceConfig":
        """Create a config optimized for a specific hardware platform.

        Parameters
        ----------
        profile : str
            One of: "jetson_orin_nano", "jetson_thor", "snapdragon_8gen3",
            "ryzen_ai", "apple_ane", "generic_edge_cpu", "datacenter_gpu".
        **overrides
            Additional field overrides.

        Returns
        -------
        InferenceConfig
        """
        return cls(hardware_profile=profile, **overrides)

    @classmethod
    def for_benchmark(cls, **overrides) -> "InferenceConfig":
        """Create a config optimized for benchmarking (deterministic, greedy)."""
        return cls(
            temperature=0.0,
            do_sample=False,
            seed=42,
            attention_config=AttentionConfig(impl="sdpa"),
            speculative_config=SpeculativeConfig(enabled=False),
            fusion_config=FusionConfig(enabled=False),
            batch_config=BatchConfig(use_continuous_batching=False),
            **overrides,
        )

    @classmethod
    def for_edge_deployment(cls, **overrides) -> "InferenceConfig":
        """Create a config optimized for edge NPU deployment (minimal memory)."""
        return cls(
            hardware_profile="generic_edge_cpu",
            temperature=0.0,
            do_sample=False,
            max_new_tokens=256,
            kv_config=KVConfig(
                max_cache_tokens=2048,
                page_size=8,
                dtype="fp16",
                cache_bit_width=4,
                gpu_memory_utilization=0.75,
            ),
            speculative_config=SpeculativeConfig(enabled=False),
            **overrides,
        )

    # ==================================================================
    # Serialization
    # ==================================================================
    def to_dict(self) -> dict:
        """Serialize to a plain dict."""
        d = {}
        for field_name in self.__dataclass_fields__:
            if field_name.startswith("_"):
                continue
            v = getattr(self, field_name)
            if hasattr(v, "__dataclass_fields__"):
                # Sub-config dataclass
                v = {ff: getattr(v, ff) for ff in v.__dataclass_fields__ if not ff.startswith("_")}
            elif isinstance(v, list):
                v = list(v)
            d[field_name] = v
        return d

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "InferenceConfig":
        """Load configuration from a JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        # Reconstruct sub-configs
        sub_configs = {
            "kv_config": KVConfig,
            "speculative_config": SpeculativeConfig,
            "attention_config": AttentionConfig,
            "fusion_config": FusionConfig,
            "batch_config": BatchConfig,
        }
        for key, cls_type in sub_configs.items():
            if key in data and isinstance(data[key], dict):
                data[key] = cls_type(**data[key])
        return cls(**data)

    def to_json(self, path: Union[str, Path]):
        """Save configuration to a JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    # ==================================================================
    # Display
    # ==================================================================
    def summary(self) -> str:
        """Human-readable configuration summary."""
        lines = [
            f"InferenceConfig(backend={self.backend}, dtype={self.dtype})",
            f"  Model: {self.model_id or 'not set'}",
            f"  Generation: max_len={self.max_seq_len}, max_new={self.max_new_tokens}, "
            f"T={self.temperature}, top_p={self.top_p}, top_k={self.top_k}",
            f"  Sampling: {'sample' if self.do_sample else 'greedy'}, "
            f"rep_penalty={self.repetition_penalty}",
            f"  KV Cache: {self.kv_config.max_cache_tokens} tokens, "
            f"page_size={self.kv_config.page_size}, dtype={self.kv_config.dtype}",
            f"  Attention: {self.attention_config.impl}, "
            f"sparse={self.attention_config.sparse_pattern or 'none'}",
            f"  Speculative: {'ON' if self.speculative_config.enabled else 'OFF'}"
            f"{', K=' + str(self.speculative_config.num_speculative_tokens) if self.speculative_config.enabled else ''}",
            f"  Fusion: {'ON' if self.fusion_config.enabled else 'OFF'}",
            f"  Batch: {'continuous' if self.batch_config.use_continuous_batching else 'static'}, "
            f"max_batch={self.batch_config.max_batch_size}",
            f"  Hardware: {self.hardware_profile or 'custom'} | Device: {self.device or 'auto'}",
        ]
        return "\n".join(lines)


# =============================================================================
# Convenience aliases
# =============================================================================
InferenceConfig = InferenceConfig  # re-export clearly
