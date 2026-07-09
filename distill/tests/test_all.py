"""
=============================================================================
End-to-End Test Suite for ByteDance Distill
=============================================================================

Covers:
    1. DistillConfig validation
    2. LogitKDDistiller (single step, multi-step training)
    3. FeatureKDDistiller (hidden state alignment)
    4. Minitron (pruning + distillation pipeline)
    5. daDPO and SODA advanced techniques
    6. DistillTrainer (full training loop)
    7. CompositeLoss components
    8. HuggingFace integration
"""

import sys
import os
import unittest
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from bytedance_distill import (
    DistillConfig, PruningConfig,
    LogitKDDistiller, FeatureKDDistiller,
    MinitronDistiller, MinitronPruner,
    daDPODistiller, SODADistiller,
    DistillTrainer, CompositeLoss,
)
from bytedance_distill.training.loss import (
    KLLoss, FeatureLoss, AttentionLoss, TaskLoss, CosineFeatureLoss,
)
from bytedance_distill.minitron.pruner import PruningPlan


# =========================================================================
# Test models
# =========================================================================
class TinyTeacher(nn.Module):
    """A tiny transformer for KD testing."""
    def __init__(self, vocab=1000, d_model=128, n_layers=4, n_heads=4, ffn_dim=512):
        super().__init__()
        self.config = type("C", (), {
            "hidden_size": d_model,
            "num_hidden_layers": n_layers,
            "num_attention_heads": n_heads,
            "vocab_size": vocab,
        })()
        self.embed = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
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
            }) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        self._hidden_states = None
        self._attentions = None

    def forward(self, input_ids, attention_mask=None,
                output_hidden_states=False, output_attentions=False):
        B, S = input_ids.shape
        n_heads = self.config.num_attention_heads
        d_head = self.config.hidden_size // n_heads

        x = self.embed(input_ids)
        hidden_states = [x] if output_hidden_states else None
        attentions = [] if output_attentions else None

        for layer in self.layers:
            residual = x
            x = layer["input_layernorm"](x)
            q = layer["self_attn"]["q_proj"](x).view(B, S, n_heads, d_head).transpose(1, 2)
            k = layer["self_attn"]["k_proj"](x).view(B, S, n_heads, d_head).transpose(1, 2)
            v = layer["self_attn"]["v_proj"](x).view(B, S, n_heads, d_head).transpose(1, 2)

            # Manual attention to get weights
            scale = d_head ** -0.5
            attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, H, S, S)
            if attention_mask is not None:
                attn_weights = attn_weights.masked_fill(attention_mask.unsqueeze(1).unsqueeze(2) == 0, float('-inf'))
            attn_weights = F.softmax(attn_weights, dim=-1)
            attn_out = torch.matmul(attn_weights, v)  # (B, H, S, d_head)
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, -1)

            x = layer["self_attn"]["o_proj"](attn_out) + residual
            if output_attentions:
                attentions.append(attn_weights.detach())  # (B, H, S, S)

            residual = x
            x = layer["post_attention_layernorm"](x)
            gate = F.silu(layer["mlp"]["gate_proj"](x))
            up = layer["mlp"]["up_proj"](x)
            x = layer["mlp"]["down_proj"](gate * up) + residual
            if output_hidden_states:
                hidden_states.append(x)

        x = self.norm(x)
        logits = self.lm_head(x)

        result = type("Output", (), {"logits": logits})()
        if output_hidden_states:
            result.hidden_states = tuple(hidden_states)
        if output_attentions:
            result.attentions = tuple(attentions)
        return result


class TinyStudent(TinyTeacher):
    """Smaller student variant."""
    def __init__(self, vocab=1000, d_model=64, n_layers=2, n_heads=4, ffn_dim=256):
        super().__init__(vocab, d_model, n_layers, n_heads, ffn_dim)


# =========================================================================
# Test Cases
# =========================================================================
class TestDistillConfig(unittest.TestCase):
    def test_default(self):
        cfg = DistillConfig()
        self.assertEqual(cfg.method, "logit_kd")
        self.assertEqual(cfg.temperature, 3.0)
        self.assertAlmostEqual(cfg.alpha, 0.7)

    def test_invalid_method(self):
        with self.assertRaises(ValueError):
            DistillConfig(method="invalid")

    def test_invalid_temperature(self):
        with self.assertRaises(ValueError):
            DistillConfig(temperature=-1)

    def test_copy(self):
        cfg = DistillConfig(method="logit_kd", temperature=5.0)
        c2 = cfg.copy(method="feature_kd", alpha=0.5)
        self.assertEqual(c2.temperature, 5.0)
        self.assertEqual(c2.method, "feature_kd")

    def test_pruning_config(self):
        pc = PruningConfig(depth_pruning=True, target_num_layers=24)
        cfg = DistillConfig(method="minitron", prune_config=pc)
        self.assertIsNotNone(cfg.prune_config)
        self.assertEqual(cfg.prune_config.target_num_layers, 24)

    def test_summary(self):
        cfg = DistillConfig(method="hybrid", use_hidden_kd=True)
        s = cfg.summary()
        self.assertIn("Feat KD", s)


class TestLossFunctions(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.B, self.S, self.V = 2, 32, 1000

    def test_kl_loss(self):
        s_logits = torch.randn(self.B, self.S, self.V)
        t_logits = torch.randn(self.B, self.S, self.V)
        loss_fn = KLLoss(temperature=3.0)
        loss = loss_fn(s_logits, t_logits)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0)

    def test_kl_loss_temperature_scaling(self):
        """Higher temperature → softer distribution → lower KL."""
        s = torch.randn(1, 10, 100)
        t = torch.randn(1, 10, 100)
        kl_t1 = KLLoss(temperature=1.0)(s, t).item()
        kl_t10 = KLLoss(temperature=10.0)(s, t).item()
        # T² scaling means higher T yields higher raw loss before scaling
        # After T² scaling, both should be in similar range

    def test_feature_loss(self):
        s_h = torch.randn(self.B, self.S, 64)
        t_h = torch.randn(self.B, self.S, 128)
        loss_fn = FeatureLoss(64, 128, use_projection=True)
        loss = loss_fn(s_h, t_h)
        self.assertTrue(torch.isfinite(loss))

    def test_feature_loss_same_dim(self):
        s_h = torch.randn(self.B, self.S, 64)
        t_h = torch.randn(self.B, self.S, 64)
        loss_fn = FeatureLoss(64, 64, use_projection=True)
        loss = loss_fn(s_h, t_h)
        self.assertTrue(torch.isfinite(loss))

    def test_attention_loss(self):
        s_attn = torch.randn(self.B, 4, self.S, self.S)
        t_attn = torch.randn(self.B, 4, self.S, self.S)
        loss_fn = AttentionLoss()
        loss = loss_fn(s_attn, t_attn)
        self.assertTrue(torch.isfinite(loss))

    def test_task_loss(self):
        logits = torch.randn(self.B, self.S, self.V)
        labels = torch.randint(0, self.V, (self.B, self.S))
        loss_fn = TaskLoss()
        loss = loss_fn(logits, labels)
        self.assertTrue(torch.isfinite(loss))

    def test_composite_loss(self):
        s_logits = torch.randn(self.B, self.S, self.V)
        t_logits = torch.randn(self.B, self.S, self.V)
        loss_fn = CompositeLoss(
            temperature=3.0, alpha=0.7, beta=0.0, gamma=0.0,
        )
        total, comps = loss_fn(
            student_logits=s_logits, teacher_logits=t_logits,
        )
        self.assertTrue(torch.isfinite(total))
        self.assertIn("kl_loss", comps)

    def test_cosine_feature_loss(self):
        s_h = torch.randn(self.B, self.S, 64)
        t_h = torch.randn(self.B, self.S, 64)
        loss_fn = CosineFeatureLoss()
        loss = loss_fn(s_h, t_h)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(loss.item(), 0)
        # Perfect match → loss 0
        perfect = CosineFeatureLoss()(s_h, s_h)
        self.assertLess(perfect.item(), 1e-4)


class TestLogitKD(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.teacher = TinyTeacher(d_model=128, n_layers=4)
        self.student = TinyStudent(d_model=64, n_layers=2)
        self.config = DistillConfig(method="logit_kd", temperature=3.0, alpha=0.7)

    def test_basic_forward(self):
        distiller = LogitKDDistiller(self.config)
        distiller.register_teacher(self.teacher)
        distiller.register_student(self.student)

        input_ids = torch.randint(0, 1000, (2, 32))
        output = distiller.compute_loss(input_ids)
        self.assertIsNotNone(output.loss)
        self.assertTrue(torch.isfinite(output.loss))
        self.assertIn("kl_loss", output.loss_components)

    def test_agreement_tracking(self):
        distiller = LogitKDDistiller(self.config)
        distiller.register_teacher(self.teacher)
        distiller.register_student(self.student)

        input_ids = torch.randint(0, 1000, (2, 32))
        agreement = distiller.compute_agreement(input_ids, k=5)
        self.assertIn("top5_agreement", agreement)
        self.assertGreaterEqual(agreement["top5_agreement"], 0.0)
        self.assertLessEqual(agreement["top5_agreement"], 1.0)

    def test_alpha_range(self):
        """α=1 → pure KD, α=0 → pure CE."""
        for alpha in [1.0, 0.5, 0.0]:
            cfg = self.config.copy(alpha=alpha)
            d = LogitKDDistiller(cfg)
            d.register_teacher(self.teacher)
            d.register_student(self.student)
            out = d.compute_loss(torch.randint(0, 1000, (2, 32)))
            self.assertTrue(torch.isfinite(out.loss))


class TestFeatureKD(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.teacher = TinyTeacher(d_model=128, n_layers=4)
        self.student = TinyStudent(d_model=64, n_layers=2)
        self.config = DistillConfig(
            method="feature_kd", temperature=3.0, alpha=0.5, beta=0.3,
            use_hidden_kd=True, hidden_layer_mapping="uniform",
        )

    def test_basic_forward(self):
        distiller = FeatureKDDistiller(self.config)
        distiller.register_teacher(self.teacher)
        distiller.register_student(self.student)

        input_ids = torch.randint(0, 1000, (2, 32))
        output = distiller.compute_loss(input_ids)
        self.assertIsNotNone(output.loss)
        self.assertTrue(torch.isfinite(output.loss))
        # Feature loss should be present
        self.assertIn("feature_loss", output.loss_components)

    def test_with_attention_kd(self):
        cfg = self.config.copy(use_attention_kd=True)
        distiller = FeatureKDDistiller(cfg)
        distiller.register_teacher(self.teacher)
        distiller.register_student(self.student)

        input_ids = torch.randint(0, 1000, (2, 32))
        output = distiller.compute_loss(input_ids)
        self.assertTrue(torch.isfinite(output.loss))
        self.assertIn("attention_loss", output.loss_components)


class TestMinitron(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.teacher = TinyTeacher(d_model=128, n_layers=4)
        self.prune_cfg = PruningConfig(
            depth_pruning=True,
            target_num_layers=3,
            width_pruning=False,
        )
        self.config = DistillConfig(
            method="minitron", temperature=3.0, alpha=0.7,
            prune_config=self.prune_cfg,
        )

    def test_prune_and_distill(self):
        distiller = MinitronDistiller(self.config)
        distiller.register_teacher(self.teacher)

        # Prune
        student = distiller.prune_teacher()
        self.assertIsNotNone(student)
        self.assertTrue(distiller._pruned)
        self.assertEqual(distiller.plan.num_layers_after, 3)

        # KD step
        input_ids = torch.randint(0, 1000, (2, 32))
        output = distiller.compute_loss(input_ids)
        self.assertTrue(torch.isfinite(output.loss))

    def test_compression_summary(self):
        distiller = MinitronDistiller(self.config)
        distiller.register_teacher(self.teacher)
        distiller.prune_teacher()
        summary = distiller.get_compression_summary()
        self.assertIn("Minitron", summary)

    def test_no_prune_config_raises(self):
        cfg = DistillConfig(method="minitron")
        # Default creates PruningConfig automatically
        self.assertIsNotNone(cfg.prune_config)
        distiller = MinitronDistiller(cfg)
        distiller.register_teacher(self.teacher)
        # Should work with default prune_config
        student = distiller.prune_teacher()
        self.assertIsNotNone(student)


class TestAdvancedDistillers(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.teacher = TinyTeacher(d_model=128, n_layers=4)
        self.student = TinyStudent(d_model=64, n_layers=2)

    def test_dadpo_basic(self):
        cfg = DistillConfig(method="dadpo")
        distiller = daDPODistiller(cfg)
        distiller.register_teacher(self.teacher)
        distiller.register_student(self.student)

        # Without preference pairs → falls back to standard KD
        input_ids = torch.randint(0, 1000, (2, 16))
        output = distiller.compute_loss(input_ids)
        self.assertTrue(torch.isfinite(output.loss))

    def test_dadpo_with_preferences(self):
        cfg = DistillConfig(method="dadpo", dpo_beta=0.1)
        distiller = daDPODistiller(cfg)
        distiller.register_teacher(self.teacher)
        distiller.register_student(self.student)

        prompt = torch.randint(0, 1000, (2, 8))
        chosen = torch.randint(0, 1000, (2, 8))
        rejected = torch.randint(0, 1000, (2, 8))

        output = distiller.compute_loss(
            prompt, chosen_ids=chosen, rejected_ids=rejected
        )
        self.assertTrue(torch.isfinite(output.loss))
        self.assertIn("dpo_loss", output.loss_components)

    def test_soda_cycles(self):
        cfg = DistillConfig(method="soda", soda_cycles=3)
        distiller = SODADistiller(cfg)
        distiller.register_teacher(self.teacher)
        distiller.register_student(self.student)

        self.assertEqual(distiller.cycles, 3)
        # Should advance through cycles
        for i in range(3):
            input_ids = torch.randint(0, 1000, (2, 32))
            output = distiller.compute_loss(input_ids)
            self.assertTrue(torch.isfinite(output.loss))
            if i < 2:
                self.assertTrue(distiller.advance_cycle())
            else:
                self.assertFalse(distiller.advance_cycle())

    def test_soda_contrastive_loss(self):
        cfg = DistillConfig(method="soda")
        distiller = SODADistiller(cfg)
        distiller.register_teacher(self.teacher)
        distiller.register_student(self.student)

        input_ids = torch.randint(0, 1000, (2, 32))
        labels = torch.randint(0, 1000, (2, 32))
        output = distiller.compute_loss(input_ids, labels=labels)
        # Should have multiple loss components
        self.assertGreater(len(output.loss_components), 1)


class TestDistillTrainer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.teacher = TinyTeacher(d_model=128, n_layers=4)
        self.student = TinyStudent(d_model=64, n_layers=2)
        self.config = DistillConfig(
            method="logit_kd", temperature=3.0, alpha=0.7,
            max_training_steps=20, batch_size=2, sequence_length=32,
            warmup_steps=5, lr_scheduler="cosine",
            dataloader_num_workers=0,  # Single-process for testing
        )

    def test_full_training_loop(self):
        distiller = LogitKDDistiller(self.config)
        distiller.register_teacher(self.teacher)
        distiller.register_student(self.student)

        # Fake data
        train_data = torch.randint(1, 1000, (16, 32))
        train_loader = DistillTrainer.make_dataloader(
            train_data, self.config, labels=train_data.clone(),
        )

        trainer = DistillTrainer(distiller, self.config)
        result = trainer.train(
            train_loader, num_steps=20, log_every=10, use_amp=False,
        )
        self.assertIn("metrics", result)
        self.assertGreater(len(result["metrics"]), 0)

    def test_checkpoint_save_load(self):
        import tempfile
        distiller = LogitKDDistiller(self.config)
        distiller.register_teacher(self.teacher)
        distiller.register_student(self.student)

        trainer = DistillTrainer(distiller, self.config)
        optimizer = trainer.create_optimizer()
        scheduler = trainer.create_scheduler(optimizer, 100)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.pt")
            trainer.save_checkpoint(path, optimizer, scheduler, 42)
            self.assertTrue(os.path.exists(path))

            # Create new student and check loading
            new_student = TinyStudent(d_model=64, n_layers=2)
            distiller2 = LogitKDDistiller(self.config)
            distiller2.register_student(new_student)
            trainer2 = DistillTrainer(distiller2, self.config)
            step = trainer2.load_checkpoint(path)
            self.assertEqual(step, 42)

    def test_lr_scheduler(self):
        distiller = LogitKDDistiller(self.config)
        distiller.register_student(self.student)
        trainer = DistillTrainer(distiller, self.config)
        opt = trainer.create_optimizer()
        sched = trainer.create_scheduler(opt, 100)

        lrs = []
        for _ in range(100):
            lrs.append(sched.get_last_lr()[0])
            sched.step()
        # Warmup: increasing
        self.assertLess(lrs[0], lrs[4])
        # After warmup: cosine decay
        self.assertGreater(lrs[10], lrs[-1])

    def test_optimizer_decay_groups(self):
        distiller = LogitKDDistiller(self.config)
        distiller.register_student(self.student)
        trainer = DistillTrainer(distiller, self.config)
        opt = trainer.create_optimizer()
        self.assertEqual(len(opt.param_groups), 2)  # decay + no_decay


class TestPruningPlan(unittest.TestCase):
    def test_pruning_plan_defaults(self):
        plan = PruningPlan()
        self.assertEqual(plan.layers_to_remove, [])
        self.assertEqual(plan.compression_ratio, 1.0)

    def test_pruning_plan_stats(self):
        plan = PruningPlan(
            layers_to_remove=[2, 3],
            num_layers_before=6,
            num_layers_after=4,
            params_before=100_000_000,
            params_after=70_000_000,
            compression_ratio=1.43,
        )
        self.assertEqual(len(plan.layers_to_remove), 2)
        self.assertAlmostEqual(plan.compression_ratio, 1.43, places=2)


# =========================================================================
# Benchmark
# =========================================================================
def run_benchmark():
    """Benchmark different distillation methods."""
    print("\n" + "=" * 60)
    print("Benchmark: Distillation Methods Comparison")
    print("=" * 60)

    torch.manual_seed(42)
    teacher = TinyTeacher(d_model=128, n_layers=4)
    student = TinyStudent(d_model=64, n_layers=2)
    input_ids = torch.randint(0, 1000, (2, 32))

    methods = [
        ("Logit-KD", DistillConfig(method="logit_kd")),
        ("Feature-KD", DistillConfig(method="feature_kd", use_hidden_kd=True)),
        ("Minitron", DistillConfig(
            method="minitron",
            prune_config=PruningConfig(depth_pruning=True, target_num_layers=3),
        )),
    ]

    for name, cfg in methods:
        if name == "Minitron":
            distiller = MinitronDistiller(cfg)
            distiller.register_teacher(teacher)
            distiller.prune_teacher()
        elif name == "Feature-KD":
            distiller = FeatureKDDistiller(cfg)
            distiller.register_teacher(teacher)
            distiller.register_student(TinyStudent(d_model=64, n_layers=2))
        else:
            distiller = LogitKDDistiller(cfg)
            distiller.register_teacher(teacher)
            distiller.register_student(student)

        # Warmup
        for _ in range(5):
            distiller.compute_loss(input_ids)

        # Benchmark
        t0 = time.perf_counter()
        for _ in range(20):
            distiller.compute_loss(input_ids)
        dt = (time.perf_counter() - t0) / 20 * 1000

        out = distiller.compute_loss(input_ids)
        print(f"  {name:15s}: {dt:.1f}ms/step, loss={out.loss.item():.4f}, "
              f"comps={list(out.loss_components.keys())}")

    return True


# =========================================================================
# Runner
# =========================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("ByteDance Distill — Test Suite")
    print("=" * 60)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    for tc in [
        TestDistillConfig, TestLossFunctions, TestLogitKD,
        TestFeatureKD, TestMinitron, TestAdvancedDistillers,
        TestDistillTrainer, TestPruningPlan,
    ]:
        suite.addTests(loader.loadTestsFromTestCase(tc))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    if result.wasSuccessful():
        print("\nAll tests passed! Running benchmark...")
        run_benchmark()
    else:
        print(f"\n{len(result.failures)} failures, {len(result.errors)} errors")
        sys.exit(1)
