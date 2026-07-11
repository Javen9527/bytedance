"""
=============================================================================
Inference Acceleration Module — Comprehensive Test Suite
=============================================================================

Tests for all inference acceleration components:
    - Config validation & serialization
    - KV Cache (PagedAttention, manager, quantization, eviction)
    - Attention (FlashAttention wrapper, sparse patterns)
    - Speculative Decoding (draft, verify, adaptive)
    - Operator Fusion (pattern matching, graph optimization)
    - Continuous Batching (batcher, scheduler)
    - Generator (sampling, beam search, logit processors)
    - Engine (end-to-end generation pipeline)
"""

import os
import sys
import unittest
import tempfile
import json

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import torch
import torch.nn as nn
import torch.nn.functional as F

from inference.config import (
    InferenceConfig, KVConfig, SpeculativeConfig,
    AttentionConfig, FusionConfig, BatchConfig,
    HARDWARE_INFERENCE_PROFILES,
)
from inference.kv_cache.paged import PagedKVCache, broadcast_kv_for_gqa
from inference.kv_cache.manager import KVCacheManager
from inference.kv_cache.quant import (
    quantize_key_kivi, dequantize_key_kivi,
    quantize_value_kivi, dequantize_value_kivi,
    quantize_kv_cache, dequantize_kv_cache,
)
from inference.kv_cache.eviction import (
    LRUPolicy, LFUPolicy, H2OPolicy,
    StreamingLLMPolicy, create_eviction_policy,
)
from inference.attention.flash import (
    flash_attention, detect_attention_backend,
    create_alibi_slopes, AttentionProfiler,
)
from inference.attention.sparse import (
    SparseAttentionMask, SparseMaskConfig,
    make_sliding_window_mask, make_block_sparse_mask,
)
from inference.speculative.base import SpeculativeDecoder
from inference.speculative.adaptive import AdaptiveSpeculator, AdaptiveConfig
from inference.fusion.patterns import (
    PatternMatcher, FusedLayerNormLinear,
    FusedResidualLayerNorm, FusedQKVProjection,
)
from inference.fusion.compiler import GraphOptimizer
from inference.batch.continuous import ContinuousBatcher
from inference.batch.scheduler import InferenceScheduler, SchedulerConfig
from inference.generator import (
    AutoregressiveGenerator, StoppingCriteria,
    RepetitionPenaltyProcessor, TopKProcessor,
)
from inference.engine import InferenceEngine, ModelInfo


# ═══════════════════════════════════════════════════════════════════
# Tiny Test Model
# ═══════════════════════════════════════════════════════════════════
class TinyTransformer(nn.Module):
    """Minimal transformer for fast unit testing."""
    def __init__(self, d_model=128, n_layers=2, n_heads=4, vocab=1000):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            layer = nn.ModuleDict({
                "ln1": nn.LayerNorm(d_model),
                "attn": nn.ModuleDict({
                    "q_proj": nn.Linear(d_model, d_model),
                    "k_proj": nn.Linear(d_model, d_model),
                    "v_proj": nn.Linear(d_model, d_model),
                    "o_proj": nn.Linear(d_model, d_model),
                }),
                "ln2": nn.LayerNorm(d_model),
                "mlp": nn.ModuleDict({
                    "gate": nn.Linear(d_model, d_model * 4),
                    "up": nn.Linear(d_model, d_model * 4),
                    "down": nn.Linear(d_model * 4, d_model),
                }),
            })
            self.layers.append(layer)
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab)

    def forward(self, input_ids, **kwargs):
        x = self.embed(input_ids)
        if x.dim() == 2:
            x = x.unsqueeze(0)  # add batch dim
        B = x.shape[0]
        for layer in self.layers:
            r = x
            x = layer["ln1"](x)
            q = layer["attn"]["q_proj"](x)
            k = layer["attn"]["k_proj"](x)
            v = layer["attn"]["v_proj"](x)
            x = F.scaled_dot_product_attention(
                q, k, v, is_causal=True
            ) + r
            x = layer["ln2"](x + layer["mlp"]["down"](
                F.silu(layer["mlp"]["gate"](x)) * layer["mlp"]["up"](x)
            ))
        logits = self.lm_head(self.norm(x))  # (B, S, vocab)
        return type("Output", (), {
            "logits": logits,
            "past_key_values": None,
        })()


# ═══════════════════════════════════════════════════════════════════
# Test: Config
# ═══════════════════════════════════════════════════════════════════
class TestInferenceConfig(unittest.TestCase):
    def test_defaults(self):
        cfg = InferenceConfig()
        self.assertEqual(cfg.max_new_tokens, 512)
        self.assertEqual(cfg.dtype, "float16")
        self.assertFalse(cfg.speculative_config.enabled)

    def test_hardware_profiles(self):
        for profile in HARDWARE_INFERENCE_PROFILES:
            cfg = InferenceConfig.for_hardware(profile)
            self.assertEqual(cfg.hardware_profile, profile)

    def test_validation(self):
        with self.assertRaises(ValueError):
            InferenceConfig(top_p=2.0)
        with self.assertRaises(ValueError):
            InferenceConfig(top_p=-0.5)

    def test_freeze_copy(self):
        cfg = InferenceConfig(max_new_tokens=100)
        cfg2 = cfg.copy(max_new_tokens=200)
        self.assertEqual(cfg2.max_new_tokens, 200)

    def test_serialization(self):
        cfg = InferenceConfig.for_hardware("jetson_thor")
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            cfg.to_json(f.name)
            path = f.name
        loaded = InferenceConfig.from_json(path)
        self.assertEqual(loaded.hardware_profile, "jetson_thor")
        os.unlink(path)

    def test_factory_methods(self):
        bench = InferenceConfig.for_benchmark()
        self.assertEqual(bench.temperature, 0.0)
        edge = InferenceConfig.for_edge_deployment()
        self.assertFalse(edge.speculative_config.enabled)
        self.assertTrue(edge.kv_config.cache_bit_width is not None)

    def test_attention_backend_detection(self):
        backend = detect_attention_backend()
        self.assertIn(backend, ("flash_attn_3", "flash_attn_2", "sdpa", "naive"))


# ═══════════════════════════════════════════════════════════════════
# Test: KV Cache
# ═══════════════════════════════════════════════════════════════════
class TestKVCache(unittest.TestCase):
    def setUp(self):
        self.cache = PagedKVCache(
            num_layers=2, num_kv_heads=4, head_dim=32,
            page_size=16, num_blocks=64, device="cpu",
        )

    def test_sequence_creation(self):
        sid = self.cache.create_sequence()
        self.assertIn(sid, self.cache.sequences)

    def test_block_allocation(self):
        sid = self.cache.create_sequence()
        allocated = self.cache.allocate_blocks(sid, 50)
        self.assertGreater(allocated, 0)
        self.assertLess(self.cache.free_block_count, 64)

    def test_kv_write_read(self):
        sid = self.cache.create_sequence()
        self.cache.allocate_blocks(sid, 32)

        k = torch.randn(16, 4, 32, dtype=torch.float16)
        v = torch.randn(16, 4, 32, dtype=torch.float16)
        pos = torch.arange(16)
        self.cache.write_kv(sid, 0, pos, k, v)

        k_out, v_out = self.cache.read_kv(sid, 0, pos)
        self.assertTrue(torch.allclose(k.float(), k_out.float(), atol=1e-3))
        self.assertTrue(torch.allclose(v.float(), v_out.float(), atol=1e-3))

    def test_prefix_sharing(self):
        src = self.cache.create_sequence()
        self.cache.allocate_blocks(src, 32)
        dst = self.cache.create_sequence()
        self.cache.share_prefix(src, dst, 16)
        src_table = self.cache.sequences[src]
        dst_table = self.cache.sequences[dst]
        self.assertEqual(dst_table.physical_blocks[:1], src_table.physical_blocks[:1])

    def test_free_sequence(self):
        sid = self.cache.create_sequence()
        self.cache.allocate_blocks(sid, 32)
        free_before = self.cache.free_block_count
        self.cache.free_sequence(sid)
        self.assertGreater(self.cache.free_block_count, free_before)

    def test_stats(self):
        self.cache.create_sequence()
        self.cache.allocate_sequences = getattr(self.cache, "sequences", {})
        s = self.cache.stats()
        self.assertIn("free_blocks", s)
        self.assertIn("memory_mb", s)

    def test_gqa_broadcast(self):
        k = torch.randn(8, 4, 64)
        v = torch.randn(8, 4, 64)
        kb, vb = broadcast_kv_for_gqa(k, v, 32)
        self.assertEqual(kb.shape[1], 32)
        self.assertEqual(vb.shape[1], 32)


class TestKVCacheQuant(unittest.TestCase):
    def test_key_quant_roundtrip(self):
        key = torch.randn(16, 8, 64)
        qk, sc = quantize_key_kivi(key, bits=4)
        restored = dequantize_key_kivi(qk, sc)
        cos = F.cosine_similarity(key.flatten(), restored.flatten(), dim=0)
        self.assertGreater(cos, 0.95)

    def test_value_quant_roundtrip(self):
        val = torch.randn(32, 8, 64)
        qv, sc = quantize_value_kivi(val, bits=4)
        restored = dequantize_value_kivi(qv, sc)
        cos = F.cosine_similarity(val.flatten(), restored.flatten(), dim=0)
        self.assertGreater(cos, 0.95)

    def test_full_cache_quant(self):
        k = torch.randn(2, 32, 8, 64)
        v = torch.randn(2, 32, 8, 64)
        result = quantize_kv_cache(k, v, bits=4)
        self.assertGreater(result["compression_ratio"], 2.0)
        kf, vf = dequantize_kv_cache(result)
        self.assertEqual(kf.shape, k.shape)


class TestEviction(unittest.TestCase):
    def test_lru_eviction(self):
        policy = LRUPolicy(max_entries=5)
        for i in range(6):
            policy.touch(i, float(i))
        self.assertEqual(len(policy), 6)  # LRU doesn't auto-evict, only evict() does
        policy.evict()
        self.assertEqual(len(policy), 5)
        self.assertNotIn(0, policy)  # Oldest evicted

    def test_lfu_eviction(self):
        policy = LFUPolicy(max_entries=3)
        policy.touch(1, 0); policy.touch(1, 1)
        policy.touch(2, 0)
        policy.touch(3, 0)
        self.assertIn(1, policy)

    def test_streaming_llm(self):
        policy = StreamingLLMPolicy(max_entries=10, num_initial_tokens=2, num_recent_tokens=3)
        for i in range(15):
            policy.touch(i, float(i))
        self.assertIn(0, policy)
        self.assertIn(1, policy)
        self.assertIn(14, policy)


# ═══════════════════════════════════════════════════════════════════
# Test: Attention
# ═══════════════════════════════════════════════════════════════════
class TestAttention(unittest.TestCase):
    def test_flash_attention_output_shape(self):
        q = torch.randn(1, 8, 8, 64)
        k = torch.randn(1, 8, 8, 64)
        v = torch.randn(1, 8, 8, 64)
        out = flash_attention(q, k, v, is_causal=True, impl="sdpa")
        self.assertEqual(out.shape, q.shape)

    def test_gqa_broadcast(self):
        q = torch.randn(1, 8, 32, 64)
        k = torch.randn(1, 8, 4, 64)
        v = torch.randn(1, 8, 4, 64)
        out = flash_attention(q, k, v, is_causal=True, impl="sdpa")
        self.assertEqual(out.shape, q.shape)

    def test_alibi_slopes(self):
        slopes = create_alibi_slopes(8)
        self.assertEqual(slopes.shape, (8,))
        self.assertTrue((slopes > 0).all())

    def test_sliding_window_mask(self):
        mask = make_sliding_window_mask(64, window_size=16, device=torch.device("cpu"))
        self.assertEqual(mask.shape, (64, 64))
        # Each position i attends to self + up to (window_size-1) previous tokens
        # So at most min(i+1, window_size) positions
        for i in range(64):
            self.assertLessEqual(mask[i].sum().item(), min(i + 1, 16))

    def test_block_sparse_mask(self):
        mask = make_block_sparse_mask(128, 32, sparsity=0.3, device=torch.device("cpu"))
        self.assertEqual(mask.shape, (4, 4))

    def test_sparse_mask_application(self):
        cfg = SparseMaskConfig(pattern="sliding_window", window_size=16)
        mask = SparseAttentionMask.from_config(64, cfg)
        self.assertGreater(mask.sparsity(), 0.0)
        # Create 4D attention weights (batch, heads, Q, K)
        attn = torch.randn(1, 1, 64, 64)
        masked = mask.apply(attn)
        # Should have some -inf values for masked positions
        self.assertFalse(torch.isfinite(masked).all())  # Masked positions are -inf


# ═══════════════════════════════════════════════════════════════════
# Test: Speculative Decoding
# ═══════════════════════════════════════════════════════════════════
class TestSpeculativeDecoding(unittest.TestCase):
    def setUp(self):
        self.target = TinyTransformer(d_model=64, n_layers=2, n_heads=4, vocab=100)
        self.draft = TinyTransformer(d_model=32, n_layers=1, n_heads=2, vocab=100)

    def test_decoder_instantiation(self):
        decoder = SpeculativeDecoder(self.target, self.draft, num_speculative_tokens=3)
        self.assertEqual(decoder.K, 3)

    def test_draft_generation(self):
        # Wrap models to accept input_ids kwarg
        class ModelWrapper(nn.Module):
            def __init__(self, inner): super().__init__(); self.inner = inner
            def forward(self, input_ids, **kw): return self.inner(input_ids, **kw)
        target_w = ModelWrapper(self.target)
        draft_w = ModelWrapper(self.draft)
        decoder = SpeculativeDecoder(target_w, draft_w, num_speculative_tokens=2)
        input_ids = torch.randint(0, 100, (1, 16))
        draft = decoder._draft(input_ids, temperature=0.0, top_k=0, top_p=1.0)
        self.assertEqual(len(draft), 2)

    def test_adaptive_speculator(self):
        cfg = AdaptiveConfig(enabled=True, initial_K=5, min_K=2, max_K=10)
        adaptive = AdaptiveSpeculator(cfg)
        self.assertEqual(adaptive.get_K(), 5)

        # Simulate high acceptance
        for _ in range(25):
            adaptive.record_step(5, 4)
        self.assertGreaterEqual(adaptive.get_K(), 5)


# ═══════════════════════════════════════════════════════════════════
# Test: Operator Fusion
# ═══════════════════════════════════════════════════════════════════
class TestFusion(unittest.TestCase):
    def test_fused_layernorm_linear(self):
        ln = nn.LayerNorm(64)
        lin = nn.Linear(64, 128)
        fused = FusedLayerNormLinear(ln, lin)
        x = torch.randn(2, 10, 64)
        out_fused = fused(x)
        out_ref = lin(ln(x))
        self.assertTrue(torch.allclose(out_fused, out_ref, atol=1e-5))

    def test_fused_qkv(self):
        q = nn.Linear(64, 64)
        k = nn.Linear(64, 64)
        v = nn.Linear(64, 64)
        fused = FusedQKVProjection(q, k, v)
        x = torch.randn(2, 10, 64)
        q_out, k_out, v_out = fused(x)
        self.assertEqual(q_out.shape, (2, 10, 64))
        q_ref = q(x)
        self.assertTrue(torch.allclose(q_out, q_ref, atol=1e-5))

    def test_pattern_matcher(self):
        model = nn.Sequential(
            nn.LayerNorm(64),
            nn.Linear(64, 128),
            nn.GELU(),
        )
        matcher = PatternMatcher(model)
        matches = matcher.find_matches()
        self.assertIsInstance(matches, list)

    def test_graph_optimizer(self):
        model = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 128))
        fcfg = FusionConfig(enabled=True, fuse_layernorm_linear=True)
        opt = GraphOptimizer(fcfg)
        result = opt.optimize(model)
        self.assertIsNotNone(result.optimized_model)
        self.assertGreaterEqual(result.num_fusions, 0)


# ═══════════════════════════════════════════════════════════════════
# Test: Continuous Batching & Scheduling
# ═══════════════════════════════════════════════════════════════════
class TestBatching(unittest.TestCase):
    def test_continuous_batcher(self):
        batcher = ContinuousBatcher(max_batch_size=4, max_seq_len=1024)
        rid = batcher.add_request(torch.randint(0, 100, (64,)))
        self.assertGreater(rid, -1)
        self.assertTrue(batcher.has_active())

    def test_batch_construction(self):
        batcher = ContinuousBatcher(max_batch_size=4, max_seq_len=1024)
        for i in range(3):
            batcher.add_request(torch.randint(0, 100, (32,)))
        batch = batcher.get_next_batch()
        self.assertIsNotNone(batch)
        self.assertEqual(batch.shape[0], 3)

    def test_scheduler(self):
        cfg = SchedulerConfig(policy="fifo", max_batch_size=4,
                              use_chunked_prefill=True, prefill_chunk_size=256)
        sched = InferenceScheduler(cfg)
        rid = sched.submit(torch.randint(0, 100, (512,)))
        ids, phase = sched.schedule_next()
        self.assertEqual(phase, "prefill")
        self.assertIn(rid, ids)

    def test_chunked_prefill(self):
        cfg = SchedulerConfig(use_chunked_prefill=True, prefill_chunk_size=128, max_batch_size=2)
        sched = InferenceScheduler(cfg)
        rid = sched.submit(torch.randint(0, 100, (500,)))
        sched.schedule_next()
        req = sched.get_request(rid)
        self.assertEqual(req.prefill_position, 0)  # Not yet processed
        sched.mark_prefill_progress(rid, 128)
        self.assertEqual(req.prefill_position, 128)
        self.assertFalse(req.is_prefill_complete)


# ═══════════════════════════════════════════════════════════════════
# Test: Generator
# ═══════════════════════════════════════════════════════════════════
class TestGenerator(unittest.TestCase):
    def setUp(self):
        self.gen = AutoregressiveGenerator(temperature=0.7, top_k=10, do_sample=True)

    def test_greedy(self):
        gen = AutoregressiveGenerator(temperature=0.0, do_sample=False)
        logits = torch.randn(1, 100)
        ids = torch.randint(0, 100, (1, 20))
        token = gen.sample(logits, ids)
        self.assertEqual(token.shape, (1, 1))

    def test_sampling(self):
        logits = torch.randn(1, 100)
        ids = torch.randint(0, 100, (1, 20))
        token = self.gen.sample(logits, ids)
        self.assertEqual(token.shape, (1, 1))
        self.assertTrue(0 <= token.item() < 100)

    def test_repetition_penalty(self):
        proc = RepetitionPenaltyProcessor(penalty=1.5)
        logits = torch.randn(1, 10)
        ids = torch.tensor([[0, 1, 2]])
        logits[0, 0] = 100  # Token 0 very likely
        penalized = proc(logits, ids)
        self.assertLess(penalized[0, 0], 100)

    def test_top_k(self):
        proc = TopKProcessor(top_k=5)
        logits = torch.randn(1, 100)
        filtered = proc(logits)
        finite = torch.isfinite(filtered).sum().item()
        self.assertEqual(finite, 5)

    def test_stopping_criteria(self):
        crit = StoppingCriteria(max_new_tokens=10, eos_token_id=5)
        self.assertFalse(crit.should_stop([1, 2, 3], 3))
        self.assertTrue(crit.should_stop([1, 2, 5], 3))  # EOS
        self.assertTrue(crit.should_stop([1, 2, 3], 11))  # Exceeded max


# ═══════════════════════════════════════════════════════════════════
# Test: Engine
# ═══════════════════════════════════════════════════════════════════
class TestEngine(unittest.TestCase):
    def setUp(self):
        self._raw = TinyTransformer(d_model=64, n_layers=2, n_heads=4, vocab=100)
        # Wrap in a class that accepts input_ids kwarg
        class ModelWrapper(nn.Module):
            def __init__(self, inner): super().__init__(); self.inner = inner
            def forward(self, input_ids, **kw): return self.inner(input_ids, **kw)
        self.model = ModelWrapper(self._raw)

    def test_engine_creation(self):
        cfg = InferenceConfig(max_new_tokens=16, backend="torch",
                              speculative_config=SpeculativeConfig(enabled=False),
                              fusion_config=FusionConfig(enabled=False))
        engine = InferenceEngine(cfg)
        engine.load_model(self.model)
        engine.warmup()
        self.assertTrue(engine._is_warmed_up)
        engine.shutdown()

    def test_generation(self):
        cfg = InferenceConfig(max_new_tokens=8, temperature=0.0, do_sample=False,
                              backend="torch",
                              speculative_config=SpeculativeConfig(enabled=False))
        engine = InferenceEngine(cfg)
        engine.load_model(self.model)
        engine.warmup()
        input_ids = torch.randint(0, 100, (1, 8))
        result = engine.generate(input_ids, max_new_tokens=4)
        self.assertIn("token_ids", result)
        self.assertGreater(result["token_ids"].shape[1], 8)
        engine.shutdown()

    def test_stats(self):
        cfg = InferenceConfig(backend="torch", max_new_tokens=8,
                              speculative_config=SpeculativeConfig(enabled=False))
        engine = InferenceEngine(cfg)
        engine.load_model(self.model)
        engine.warmup()
        stats = engine.stats()
        self.assertTrue(stats["is_warmed_up"])
        self.assertIn("kv_cache", stats)
        engine.shutdown()


# ═══════════════════════════════════════════════════════════════════
# Benchmark
# ═══════════════════════════════════════════════════════════════════
def run_benchmark():
    """Quick benchmark of key inference components."""
    print("\n" + "=" * 60)
    print("Inference Acceleration Benchmark")
    print("=" * 60)

    # KV Cache benchmark
    cache = PagedKVCache(num_layers=12, num_kv_heads=8, head_dim=128,
                         page_size=16, num_blocks=256, device="cpu")
    sid = cache.create_sequence()
    cache.allocate_blocks(sid, 2048)
    k = torch.randn(256, 8, 128)
    v = torch.randn(256, 8, 128)
    pos = torch.arange(256)

    t0 = __import__("time").perf_counter()
    for _ in range(100):
        cache.write_kv(sid, 0, pos[:16], k[:16], v[:16])
    dt = __import__("time").perf_counter() - t0
    print(f"  KV Cache write (16 tokens): {dt/100*1000:.3f}ms")

    # Attention benchmark
    q = torch.randn(1, 128, 8, 128)
    kt = torch.randn(1, 128, 8, 128)
    vt = torch.randn(1, 128, 8, 128)
    backend = detect_attention_backend()
    t0 = __import__("time").perf_counter()
    for _ in range(50):
        _ = flash_attention(q, kt, vt, is_causal=True, impl=backend)
    dt = __import__("time").perf_counter() - t0
    print(f"  Attention ({backend}, 128 tokens): {dt/50*1000:.3f}ms")

    print("=" * 60)


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    args, unknown = parser.parse_known_args()

    # Run unit tests
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    test_classes = [
        TestInferenceConfig,
        TestKVCache,
        TestKVCacheQuant,
        TestEviction,
        TestAttention,
        TestSpeculativeDecoding,
        TestFusion,
        TestBatching,
        TestGenerator,
        TestEngine,
    ]
    for tc in test_classes:
        suite.addTests(loader.loadTestsFromTestCase(tc))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Run benchmark if requested
    if args.benchmark:
        run_benchmark()

    # Exit with test result
    sys.exit(0 if result.wasSuccessful() else 1)
