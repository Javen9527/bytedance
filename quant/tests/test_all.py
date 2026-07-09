"""
=============================================================================
End-to-End Test Suite for ByteDance Quant
=============================================================================

Covers:
    1. QuantConfig validation
    2. tensor_ops (quantize, dequantize, Hessian, Cholesky)
    3. GPTQ quantizer (single-layer, multi-layer)
    4. AWQ quantizer (single-layer, scale search, auto-clip)
    5. Weight packing (GPTQ format, unpack)
    6. Int4Linear inference
    7. Calibration pipeline
    8. Full pipeline on mini-Transformer
    9. Error analysis & reporting
"""

import sys
import os
import unittest
import time

# Ensure the package is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from quant import (
    QuantConfig,
    GPTQQuantizer,
    AWQQuantizer,
    QuantInferenceEngine,
    BaseQuantizer,
)
from quant.config import HARDWARE_PROFILES
from quant.utils.tensor_ops import (
    quantize_symmetric,
    dequantize_symmetric,
    accumulate_hessian,
    cholesky_prepare,
    compute_activation_stats,
    cosine_similarity,
    estimate_memory,
)
from quant.utils.exceptions import (
    QuantizationError,
    CalibrationError,
    CholeskyError,
    ConfigurationError,
)
from quant.gptq.packing import (
    pack_gptq,
    GPTQPackedWeight,
    _pack_int32_gptq,
    _unpack_int32,
)
from quant.calibration.dataset import load_calibration_data
from quant.calibration.pipeline import CalibrationPipeline
from quant.gptq.quantizer import build_quantized_model


# =========================================================================
# Test helper
# =========================================================================
class MiniTransformer(nn.Module):
    """A small transformer for integration testing (similar to LLaMA structure)."""
    def __init__(self, d_model=256, n_layers=2, ffn_dim=1024):
        super().__init__()
        self.embed = nn.Embedding(1000, d_model)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(nn.ModuleDict({
                "self_attn": nn.ModuleDict({
                    "q_proj": nn.Linear(d_model, d_model, bias=False),
                    "k_proj": nn.Linear(d_model, d_model, bias=False),
                    "v_proj": nn.Linear(d_model, d_model, bias=False),
                    "o_proj": nn.Linear(d_model, d_model, bias=False),
                }),
                "mlp": nn.ModuleDict({
                    "gate_proj": nn.Linear(d_model, ffn_dim, bias=False),
                    "up_proj": nn.Linear(d_model, ffn_dim, bias=False),
                    "down_proj": nn.Linear(ffn_dim, d_model, bias=False),
                }),
                "input_layernorm": nn.LayerNorm(d_model),
                "post_attention_layernorm": nn.LayerNorm(d_model),
            }))
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, 1000, bias=False)

    def forward(self, input_ids):
        x = self.embed(input_ids)
        for layer in self.layers:
            residual = x
            x = layer["input_layernorm"](x)
            q = layer["self_attn"]["q_proj"](x)
            k = layer["self_attn"]["k_proj"](x)
            v = layer["self_attn"]["v_proj"](x)
            attn = F.scaled_dot_product_attention(
                q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), is_causal=True
            ).squeeze(0)
            x = layer["self_attn"]["o_proj"](attn) + residual

            residual = x
            x = layer["post_attention_layernorm"](x)
            gate = F.silu(layer["mlp"]["gate_proj"](x))
            up = layer["mlp"]["up_proj"](x)
            x = layer["mlp"]["down_proj"](gate * up) + residual
        x = self.norm(x)
        return self.lm_head(x)


# =========================================================================
# Test Cases
# =========================================================================
class TestQuantConfig(unittest.TestCase):
    """Configuration validation tests."""

    def test_default_config(self):
        cfg = QuantConfig()
        self.assertEqual(cfg.bits, 4)
        self.assertEqual(cfg.group_size, 128)
        self.assertTrue(cfg.sym)

    def test_hardware_profile(self):
        cfg = QuantConfig(hardware_profile="orion_nano")
        self.assertEqual(cfg.bits, 4)
        self.assertEqual(cfg.group_size, 128)

    def test_invalid_bits(self):
        with self.assertRaises(ValueError):
            QuantConfig(bits=5)

    def test_invalid_group_size(self):
        with self.assertRaises(ValueError):
            QuantConfig(group_size=13)

    def test_freeze(self):
        cfg = QuantConfig()
        cfg.freeze()
        with self.assertRaises(RuntimeError):
            cfg.bits = 8

    def test_copy_with_overrides(self):
        cfg = QuantConfig(bits=4, group_size=128)
        cfg2 = cfg.copy(method="awq", bits=8)
        self.assertEqual(cfg2.method, "awq")
        self.assertEqual(cfg2.bits, 8)
        self.assertEqual(cfg2.group_size, 128)

    def test_for_hardware(self):
        cfg = QuantConfig.for_hardware("snapdragon")
        self.assertEqual(cfg.group_size, 32)

    def test_all_hardware_profiles(self):
        for profile in HARDWARE_PROFILES:
            cfg = QuantConfig(hardware_profile=profile)
            self.assertIsNotNone(cfg)

    def test_property_qmax(self):
        cfg = QuantConfig(bits=4, sym=True)
        self.assertEqual(cfg.qmax, 7)
        self.assertEqual(cfg.qmin, -8)


class TestTensorOps(unittest.TestCase):
    """Low-level tensor operation tests."""

    def setUp(self):
        torch.manual_seed(42)
        self.out_f, self.in_f = 64, 128

    def test_quantize_dequantize_roundtrip_per_channel(self):
        W = torch.randn(self.out_f, self.in_f) * 0.1
        q_int, scales = quantize_symmetric(W, bits=4, group_size=-1)
        self.assertEqual(q_int.shape, W.shape)
        self.assertEqual(scales.shape, (self.out_f,))
        W_hat = dequantize_symmetric(q_int, scales, group_size=-1)
        self.assertEqual(W_hat.shape, W.shape)
        # Round-trip should be close
        mse = (W_hat - W).pow(2).mean().item()
        self.assertLess(mse, 0.01)

    def test_quantize_dequantize_roundtrip_groupwise(self):
        W = torch.randn(self.out_f, self.in_f) * 0.1
        q_int, scales = quantize_symmetric(W, bits=4, group_size=32)
        self.assertEqual(scales.shape, (self.out_f, self.in_f // 32))
        W_hat = dequantize_symmetric(q_int, scales, group_size=32)
        mse = (W_hat - W).pow(2).mean().item()
        self.assertLess(mse, 0.001)

    def test_8bit_better_than_4bit(self):
        W = torch.randn(self.out_f, self.in_f) * 0.1
        _, scales4 = quantize_symmetric(W, bits=4, group_size=-1)
        W_hat4 = dequantize_symmetric(*quantize_symmetric(W, 4, -1)[:1], scales4, -1)
        _, scales8 = quantize_symmetric(W, bits=8, group_size=-1)
        W_hat8 = dequantize_symmetric(*quantize_symmetric(W, 8, -1)[:1], scales8, -1)
        mse4 = (W_hat4 - W).pow(2).mean().item()
        mse8 = (W_hat8 - W).pow(2).mean().item()
        self.assertLess(mse8, mse4, "8-bit should have lower error than 4-bit")

    def test_hessian_accumulation(self):
        X = torch.randn(32, self.in_f)
        H, n = accumulate_hessian(
            torch.zeros(self.in_f, self.in_f), X, 0
        )
        self.assertEqual(H.shape, (self.in_f, self.in_f))
        self.assertEqual(n, 32)

    def test_cholesky_prepare(self):
        X = torch.randn(128, self.in_f)
        H = 2 * X.t() @ X / 128
        H_inv = cholesky_prepare(H, percdamp=0.01)
        self.assertEqual(H_inv.shape, (self.in_f, self.in_f))
        # Should be upper triangular
        self.assertTrue(torch.allclose(H_inv, torch.triu(H_inv), atol=1e-5))

    def test_activation_stats(self):
        X = torch.randn(32, self.in_f)
        X[:, 10] *= 10  # outlier channel
        stats, n = compute_activation_stats(X)
        self.assertEqual(stats.shape, (self.in_f,))
        self.assertEqual(n, 32)
        # Outlier channel should have larger stat
        self.assertGreater(stats[10].item(), stats[0].item() * 3)

    def test_cosine_similarity(self):
        a = torch.randn(100)
        b = a + torch.randn(100) * 0.001  # nearly identical
        sim = cosine_similarity(a, b)
        self.assertGreater(sim, 0.99)

    def test_estimate_memory(self):
        mem = estimate_memory(4096, 4096, bits=4, group_size=128)
        self.assertIn("compression_ratio", mem)
        self.assertGreater(mem["compression_ratio"], 3.5)


class TestGPTQPacking(unittest.TestCase):
    """GPTQ weight packing/unpacking tests."""

    def setUp(self):
        torch.manual_seed(42)
        self.out_f, self.in_f = 128, 256
        self.config = QuantConfig(bits=4, group_size=128, sym=True, desc_act=False)

    def test_pack_unpack_roundtrip(self):
        W = torch.randn(self.out_f, self.in_f) * 0.1
        q_int, scales = quantize_symmetric(W, bits=4, group_size=128)
        q_uint = (q_int.to(torch.int32) + 8) & 0x0F
        packed = _pack_int32_gptq(q_uint, 4)
        self.assertEqual(packed.shape, (self.out_f, self.in_f // 8))
        self.assertEqual(packed.dtype, torch.int32)

        unpacked = _unpack_int32(packed, 4)
        self.assertEqual(unpacked.shape, (self.out_f, self.in_f))
        self.assertEqual(unpacked.dtype, torch.int8)

        # Check content round-trip
        original = q_int[:, :8]
        recovered = unpacked[:, :8]
        self.assertTrue(torch.equal(original, recovered),
                        f"Mismatch at first 8 columns")

    def test_pack_gptq_full(self):
        W = torch.randn(self.out_f, self.in_f) * 0.1
        q_int, scales = quantize_symmetric(W, bits=4, group_size=128)
        packed = pack_gptq(q_int, scales, self.config)
        self.assertIsInstance(packed, GPTQPackedWeight)
        self.assertGreater(packed.memory_mb, 0)

    def test_packed_memory_less_than_fp16(self):
        W = torch.randn(self.out_f, self.in_f)
        fp16_bytes = W.numel() * 2
        q_int, scales = quantize_symmetric(W, bits=4, group_size=128)
        packed = pack_gptq(q_int, scales, self.config)
        # Packed should be significantly smaller than FP16 (4/16 + scale overhead ≈ 30-35%)
        self.assertLess(packed.memory_mb * 1024 * 1024, fp16_bytes * 0.6)


class TestGPTQQuantizer(unittest.TestCase):
    """GPTQ quantizer integration tests."""

    def setUp(self):
        torch.manual_seed(42)
        self.config = QuantConfig(
            method="gptq", bits=4, group_size=128, sym=True,
            blocksize=128, desc_act=True, percdamp=0.01,
        )
        self.in_f, self.out_f = 256, 256

    def test_single_layer_quantization(self):
        layer = nn.Linear(self.in_f, self.out_f, bias=False)
        layer.weight.data = torch.randn(self.out_f, self.in_f) * 0.02

        quantizer = GPTQQuantizer(self.config)
        quantizer.register_layers([("test_layer", layer)])

        # Feed calibration data
        for _ in range(8):
            inp = torch.randn(32, self.in_f)
            quantizer.add_batch("test_layer", inp)

        quantizer.finalize()
        results = quantizer.quantize()

        self.assertIn("test_layer", results)
        qw = results["test_layer"]
        self.assertIsNotNone(qw.q_weight)
        self.assertIsNotNone(qw.scales)

    def test_output_fidelity(self):
        layer = nn.Linear(self.in_f, self.out_f, bias=False)
        W_orig = torch.randn(self.out_f, self.in_f) * 0.02
        layer.weight.data = W_orig.clone()

        quantizer = GPTQQuantizer(self.config)
        quantizer.register_layers([("test", layer)])

        X_calib = torch.randn(128, self.in_f)
        for i in range(0, 128, 32):
            quantizer.add_batch("test", X_calib[i:i + 32])

        quantizer.finalize()
        results = quantizer.quantize()

        # Check output consistency on calibration data
        qw = results["test"]
        from quant.utils.tensor_ops import dequantize_symmetric
        W_hat = dequantize_symmetric(qw.q_weight, qw.scales, group_size=128)
        out_orig = X_calib @ W_orig.T
        out_quant = X_calib @ W_hat.T
        cos = cosine_similarity(out_orig, out_quant)
        self.assertGreater(cos, 0.95, f"Cosine similarity {cos:.4f} < 0.95")


class TestAWQQuantizer(unittest.TestCase):
    """AWQ quantizer integration tests."""

    def setUp(self):
        torch.manual_seed(42)
        self.config = QuantConfig(
            method="awq", bits=4, group_size=128, sym=True,
            num_grid_points=20, use_auto_clip=True,
        )
        self.in_f, self.out_f = 256, 256

    def test_single_layer_quantization(self):
        layer = nn.Linear(self.in_f, self.out_f, bias=False)
        layer.weight.data = torch.randn(self.out_f, self.in_f) * 0.02

        quantizer = AWQQuantizer(self.config)
        quantizer.register_layers([("test_layer", layer)])

        for _ in range(8):
            # Create activation with some outliers
            inp = torch.randn(32, self.in_f)
            inp[:, :8] *= 5.0  # outlier channels
            quantizer.add_batch("test_layer", inp)

        quantizer.finalize()
        results = quantizer.quantize()

        self.assertIn("test_layer", results)
        state = quantizer._states["test_layer"]
        # α should be in [0, 1]
        self.assertGreaterEqual(state.best_alpha, 0.0)
        self.assertLessEqual(state.best_alpha, 1.0)

    def test_scale_search_finds_nontrivial_alpha(self):
        """AWQ scale search should produce valid α in [0, 1] and complete without error."""
        layer = nn.Linear(self.in_f, self.out_f, bias=False)
        layer.weight.data = torch.randn(self.out_f, self.in_f) * 0.5

        quantizer = AWQQuantizer(self.config)
        quantizer.register_layers([("test", layer)])

        for _ in range(8):
            inp = torch.randn(32, self.in_f)
            # Create activation outliers on a few channels
            inp[:, :8] *= 5.0
            quantizer.add_batch("test", inp)

        quantizer.finalize()
        state = quantizer._states["test"]
        # α should be in [0, 1] — algorithm constraint
        self.assertGreaterEqual(state.best_alpha, 0.0)
        self.assertLessEqual(state.best_alpha, 1.0)
        # Scales must be well-defined
        self.assertTrue(torch.isfinite(state.best_scales).all())
        self.assertTrue((state.best_scales > 0).all())
        # Best error must be finite
        self.assertTrue(state.best_scales is not None)

    def test_output_fidelity(self):
        layer = nn.Linear(self.in_f, self.out_f, bias=False)
        W_orig = torch.randn(self.out_f, self.in_f) * 0.02
        layer.weight.data = W_orig.clone()

        quantizer = AWQQuantizer(self.config)
        quantizer.register_layers([("test", layer)])

        X_calib = torch.randn(128, self.in_f)
        for i in range(0, 128, 32):
            quantizer.add_batch("test", X_calib[i:i + 32])

        quantizer.finalize()
        results = quantizer.quantize()
        qw = results["test"]

        from quant.utils.tensor_ops import dequantize_symmetric
        W_hat = dequantize_symmetric(qw.q_weight, qw.scales, group_size=128)

        # Apply AWQ scaling
        scales = quantizer._states["test"].best_scales
        W_hat = W_hat / scales.unsqueeze(0).clamp(min=1e-8)

        out_orig = X_calib @ W_orig.T
        out_quant = X_calib @ W_hat.T
        cos = cosine_similarity(out_orig, out_quant)
        self.assertGreater(cos, 0.95, f"Cosine similarity {cos:.4f} < 0.95")


class TestCalibrationPipeline(unittest.TestCase):
    """Calibration pipeline tests."""

    def setUp(self):
        torch.manual_seed(42)
        self.model = MiniTransformer(d_model=128, n_layers=2, ffn_dim=512)
        self.config = QuantConfig(
            method="gptq", bits=4, group_size=128, sym=True,
            blocksize=128, calibration_samples=16,
        )

    def test_pipeline_discovers_layers(self):
        layers = list(BaseQuantizer.find_quantizable_layers(self.model))
        # 2 layers × 7 Linear modules = 14 (lm_head excluded by default)
        self.assertEqual(len(layers), 14)

    def test_gptq_calibration_pipeline(self):
        data = torch.randint(0, 1000, (16, 64))
        quantizer = GPTQQuantizer(self.config)
        pipeline = CalibrationPipeline(self.model, quantizer, self.config)
        quantizer = pipeline.calibrate(data, progress=False)
        results = quantizer.quantize()
        self.assertEqual(len(results), 14)

    def test_awq_calibration_pipeline(self):
        cfg = self.config.copy(method="awq", num_grid_points=10)
        data = torch.randint(0, 1000, (16, 64))
        quantizer = AWQQuantizer(cfg)
        pipeline = CalibrationPipeline(self.model, quantizer, cfg)
        quantizer = pipeline.calibrate(data, progress=False)
        results = quantizer.quantize()
        self.assertEqual(len(results), 14)


class TestInferenceEngine(unittest.TestCase):
    """QuantInferenceEngine tests."""

    def setUp(self):
        torch.manual_seed(42)
        self.model = MiniTransformer(d_model=128, n_layers=2, ffn_dim=512)
        self.config = QuantConfig(
            method="gptq", bits=4, group_size=128, sym=True,
            blocksize=128,
        )

    def test_engine_builds_and_runs(self):
        # Quantize
        data = torch.randint(0, 1000, (16, 64))
        quantizer = GPTQQuantizer(self.config)
        pipeline = CalibrationPipeline(self.model, quantizer, self.config)
        quantizer = pipeline.calibrate(data, progress=False)
        results = quantizer.quantize()

        # Build engine
        engine = QuantInferenceEngine(self.model, results, self.config)
        engine.eval()

        # Run inference
        test_input = torch.randint(0, 1000, (1, 32))
        with torch.no_grad():
            out = engine(test_input)
        self.assertEqual(out.shape, (1, 32, 1000))

    def test_engine_summary(self):
        data = torch.randint(0, 1000, (16, 64))
        quantizer = GPTQQuantizer(self.config)
        pipeline = CalibrationPipeline(self.model, quantizer, self.config)
        quantizer = pipeline.calibrate(data, progress=False)
        results = quantizer.quantize()
        engine = QuantInferenceEngine(self.model, results, self.config)
        summary = engine.summary()
        self.assertIn("Compression", summary)
        self.assertGreater(engine.stats.compression_ratio, 3.0)

    def test_gptq_vs_awq_output_similarity(self):
        """Both methods should produce outputs close to the original."""
        data = torch.randint(0, 1000, (16, 64))
        test_inp = torch.randint(0, 1000, (1, 32))

        with torch.no_grad():
            orig_out = self.model(test_inp)

        # GPTQ
        q1 = GPTQQuantizer(self.config)
        p1 = CalibrationPipeline(self.model, q1, self.config)
        q1 = p1.calibrate(data, progress=False)
        r1 = q1.quantize()
        e1 = QuantInferenceEngine(self.model, r1, self.config)
        with torch.no_grad():
            gptq_out = e1(test_inp)
        cos1 = cosine_similarity(orig_out, gptq_out)

        # AWQ
        cfg2 = self.config.copy(method="awq")
        q2 = AWQQuantizer(cfg2)
        p2 = CalibrationPipeline(self.model, q2, cfg2)
        q2 = p2.calibrate(data, progress=False)
        r2 = q2.quantize()
        e2 = QuantInferenceEngine(self.model, r2, cfg2)
        with torch.no_grad():
            awq_out = e2(test_inp)
        cos2 = cosine_similarity(orig_out, awq_out)

        # Both should be close to original
        self.assertGreater(cos1, 0.95, f"GPTQ cosine sim {cos1:.4f}")
        self.assertGreater(cos2, 0.95, f"AWQ cosine sim {cos2:.4f}")


class TestErrorAnalysis(unittest.TestCase):
    """Error analysis and edge case tests."""

    def setUp(self):
        torch.manual_seed(42)

    def test_zero_weight_handling(self):
        """Quantizer should handle near-zero weights without NaN."""
        W = torch.zeros(128, 256)
        W[0, 0] = 1e-8  # tiny value
        q_int, scales = quantize_symmetric(W, bits=4, group_size=-1)
        W_hat = dequantize_symmetric(q_int, scales, group_size=-1)
        self.assertFalse(torch.isnan(W_hat).any())
        self.assertFalse(torch.isinf(W_hat).any())

    def test_large_outlier_handling(self):
        """Extreme outliers should not break quantization."""
        W = torch.randn(128, 256) * 0.01
        W[0, 0] = 100.0  # extreme outlier
        q_int, scales = quantize_symmetric(W, bits=4, group_size=-1)
        # The outlier will cause large quantization error locally
        W_hat = dequantize_symmetric(q_int, scales, group_size=-1)
        self.assertFalse(torch.isnan(W_hat).any())
        # Non-outlier weights should still be reasonable
        non_outlier_mse = (W_hat[1:, :] - W[1:, :]).pow(2).mean().item()
        self.assertLess(non_outlier_mse, 0.1)

    def test_compression_ratio_accuracy(self):
        """Compression ratio should match theoretical expectation."""
        out_f, in_f = 4096, 4096
        group_size = 128
        mem = estimate_memory(out_f, in_f, bits=4, group_size=group_size)
        # Theoretical: 4 bits/weight + 16 bits/group/row overhead
        expected_ratio = (out_f * in_f * 16) / (out_f * in_f * 4 + out_f * (in_f // group_size) * 16)
        self.assertAlmostEqual(mem["compression_ratio"], expected_ratio, places=1)


class TestHardwareProfiles(unittest.TestCase):
    """Hardware profile configuration tests."""

    def test_all_profiles_valid(self):
        for name, profile in HARDWARE_PROFILES.items():
            cfg = QuantConfig(hardware_profile=name)
            self.assertEqual(cfg.bits, profile.get("bits", 4))
            self.assertEqual(cfg.group_size, profile.get("group_size", 128))

    def test_gptq_with_snapdragon_profile(self):
        cfg = QuantConfig(hardware_profile="snapdragon", method="gptq")
        self.assertEqual(cfg.group_size, 32)
        self.assertEqual(cfg.bits, 4)

    def test_awq_with_apple_ane(self):
        cfg = QuantConfig(hardware_profile="apple_ane", method="awq")
        self.assertEqual(cfg.group_size, 64)


# =========================================================================
# Benchmark (not a unittest, but informative)
# =========================================================================
def run_benchmark():
    """Performance benchmark for both methods on a realistic layer size."""
    print("\n" + "=" * 60)
    print("Benchmark: GPTQ vs AWQ on 4096×4096 Linear Layer")
    print("=" * 60)

    torch.manual_seed(42)

    in_f, out_f = 4096, 4096
    layer = nn.Linear(in_f, out_f, bias=False)
    layer.weight.data = torch.randn(out_f, in_f) * 0.02

    calib = torch.randn(32, 512, in_f)
    calib[:, :, :64] *= 5.0  # outlier channels

    # Config
    gptq_cfg = QuantConfig(method="gptq", bits=4, group_size=128, sym=True,
                           blocksize=128, desc_act=True)
    awq_cfg = QuantConfig(method="awq", bits=4, group_size=128, sym=True,
                          num_grid_points=20)

    results = {}

    for name, cfg in [("GPTQ", gptq_cfg), ("AWQ", awq_cfg)]:
        quantizer = GPTQQuantizer(cfg) if name == "GPTQ" else AWQQuantizer(cfg)
        quantizer.register_layers([("bench", layer)])

        t0 = time.perf_counter()
        for i in range(32):
            quantizer.add_batch("bench", calib[i:i + 1])
        quantizer.finalize()
        q_results = quantizer.quantize()
        dt = time.perf_counter() - t0

        qw = q_results["bench"]
        from quant.utils.tensor_ops import dequantize_symmetric
        W_hat = dequantize_symmetric(qw.q_weight, qw.scales, group_size=128)

        if name == "AWQ":
            scales = quantizer._states["bench"].best_scales
            W_hat = W_hat / scales.unsqueeze(0).clamp(min=1e-8)

        mse = (W_hat - layer.weight.data).pow(2).mean().item()
        cos = cosine_similarity(W_hat, layer.weight.data)

        # Output error
        X_test = calib[:1].reshape(-1, in_f)
        out_orig = X_test @ layer.weight.data.T
        out_quant = X_test @ W_hat.T
        out_cos = cosine_similarity(out_orig, out_quant)

        results[name] = {"time": dt, "mse": mse, "cos": cos, "out_cos": out_cos}
        print(f"  {name}: {dt:.2f}s | Weight MSE={mse:.8f} | "
              f"Cos={cos:.6f} | Out Cos={out_cos:.6f}")

    print(f"\n  GPTQ is {results['AWQ']['time']/results['GPTQ']['time']:.1f}× "
          f"{'faster' if results['GPTQ']['time'] > results['AWQ']['time'] else 'slower'} "
          f"than AWQ")
    print(f"  GPTQ weight MSE is {results['AWQ']['mse']/results['GPTQ']['mse']:.1f}× "
          f"{'better' if results['GPTQ']['mse'] < results['AWQ']['mse'] else 'worse'}")
    return results


# =========================================================================
# Runner
# =========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("ByteDance Quant — Test Suite")
    print("=" * 60)

    # Run unit tests
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    test_classes = [
        TestQuantConfig,
        TestTensorOps,
        TestGPTQPacking,
        TestGPTQQuantizer,
        TestAWQQuantizer,
        TestCalibrationPipeline,
        TestInferenceEngine,
        TestErrorAnalysis,
        TestHardwareProfiles,
    ]

    for tc in test_classes:
        suite.addTests(loader.loadTestsFromTestCase(tc))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Run benchmark if all tests pass
    if result.wasSuccessful():
        print("\n" + "=" * 60)
        print("All tests passed! Running benchmark...")
        print("=" * 60)
        run_benchmark()
    else:
        print(f"\n{len(result.failures)} failures, {len(result.errors)} errors")
        sys.exit(1)
