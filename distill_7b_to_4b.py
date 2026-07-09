#!/usr/bin/env python3
"""
======================================================================
7B → 4B 知识蒸馏脚本 (A10 24GB 优化版)
======================================================================

教师模型:  Qwen/Qwen2.5-7B-Instruct  (Apache 2.0 license, 7.6B params)
学生模型:  教师剪枝 → ~4B params
方法:      Minitron (结构化剪枝 + 自蒸馏恢复)

显存策略 (A10 24GB):
    Phase 1: 教师 FP16 (~14GB) → 剪枝 → 释放教师
    Phase 2: 教师 INT8 (~7GB) + 学生 FP16+LoRA (~8GB) → Peak ~20GB

运行:
    # HuggingFace (默认，自动检测 hf-mirror 镜像)
    python distill_7b_to_4b.py

    # ModelScope (阿里云内网)
    python distill_7b_to_4b.py --mirror modelscope

    # 强制 hf-mirror
    python distill_7b_to_4b.py --mirror hf-mirror

依赖:
    HF 模式:   pip install torch transformers accelerate datasets peft bitsandbytes
    MS 模式:   pip install torch transformers accelerate modelscope peft bitsandbytes
======================================================================
"""

import os
import sys
import time
import gc
import json
import argparse
import urllib.request
from abc import ABC, abstractmethod
from typing import Optional, List, Tuple

# ─── 项目路径 ───
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from distill import (
    DistillConfig, PruningConfig,
    MinitronDistiller, DistillTrainer,
    inject_lora, merge_lora,
    save_distilled_model, setup_logger,
)

setup_logger("distill", level=20)

# ═══════════════════════════════════════════════════════════════════
# 配置常量
# ═══════════════════════════════════════════════════════════════════
TEACHER_ID = "Qwen/Qwen2.5-7B-Instruct"
MODELS_ROOT = os.path.join(SCRIPT_DIR, "models")
OUTPUT_DIR = os.path.join(MODELS_ROOT, "distilled_4b")

# 剪枝目标 (Qwen2.5-7B: 28 layers, hidden=3584, intermediate=18944)
PRUNE_TARGET_LAYERS = 20
PRUNE_TARGET_FFN_HIDDEN = 9472
PRUNE_TARGET_HIDDEN = 2560

# 训练参数 (A10 24GB)
BATCH_SIZE, GRADIENT_ACCUM = 1, 8
MAX_STEPS = 3000
SEQUENCE_LENGTH = 1024
LEARNING_RATE, TEMPERATURE, ALPHA = 1e-4, 3.0, 0.7
USE_LORA, LORA_RANK, LORA_ALPHA = True, 16, 32
NUM_TRAIN_SAMPLES, CALIB_SAMPLES_FOR_PRUNE = 2000, 64

# ═══════════════════════════════════════════════════════════════════
# 后端抽象：统一模型下载 + 数据下载
# ═══════════════════════════════════════════════════════════════════

class Backend(ABC):
    """统一后端：封装模型下载和数据下载，与具体平台解耦。"""

    def __init__(self, root: str):
        self.root = root
        self.model_dir = os.path.join(root, "hub")
        self.data_dir = os.path.join(root, "data")
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)

    # ── 模型接口 ──
    @abstractmethod
    def prepare_model(self, model_id: str) -> Tuple[str, dict]:
        """下载/定位模型，返回 (load_from, from_pretrained_kwargs)。"""
        ...

    # ── 数据接口 ──
    @abstractmethod
    def load_wikitext(self, tokenizer, seq_len: int) -> Optional[List[int]]:
        """加载英文 WikiText-2 数据，返回 token 列表。"""
        ...

    @abstractmethod
    def load_chinese(self, tokenizer, seq_len: int) -> Optional[List[int]]:
        """加载中文数据，返回 token 列表。"""
        ...

    # ── 通用方法 ──
    def load_model(self, model_id: str, dtype=None, **extra_kwargs):
        """加载模型（自动选择 dtype）。"""
        from transformers import AutoModelForCausalLM
        load_from, kwargs = self.prepare_model(model_id)
        kwargs.update(extra_kwargs)
        model = AutoModelForCausalLM.from_pretrained(
            load_from, torch_dtype=dtype or torch.float16,
            device_map="auto", trust_remote_code=True, **kwargs,
        )
        model.eval()
        return model

    def load_tokenizer(self, model_id: str):
        """加载 tokenizer。"""
        from transformers import AutoTokenizer
        load_from, kwargs = self.prepare_model(model_id)
        tok = AutoTokenizer.from_pretrained(
            load_from, trust_remote_code=True, **kwargs,
        )
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        return tok

    def load_calibration_data(self, tokenizer, num_samples: int, seq_len: int) -> torch.Tensor:
        """加载校准/训练数据，按语言选择合适的源。"""
        # 检测语言
        test = tokenizer.decode(list(range(min(10000, tokenizer.vocab_size))))
        is_chinese = any('一' <= c <= '鿿' for c in test)

        all_tokens: List[int] = []
        sources: List[str] = []

        def try_load(name, fn):
            try:
                print(f"  尝试加载: {name}...", end=" ")
                tokens = fn()
                if tokens:
                    all_tokens.extend(tokens)
                    sources.append(name)
                    print(f"✅ ({len(tokens):,} tokens)")
                else:
                    print("❌ (空数据)")
            except Exception as e:
                print(f"❌ ({e})")

        # 中英混合回退链
        try_load("WikiText-2 (英文)", lambda: self.load_wikitext(tokenizer, seq_len))
        if is_chinese:
            try_load("中文数据集", lambda: self.load_chinese(tokenizer, seq_len))

        if not all_tokens:
            print("  ⚠ 所有数据源加载失败，回退到随机数据（仅用于管线验证）！")
            return _random_data(tokenizer, num_samples, seq_len)

        t = torch.tensor(all_tokens, dtype=torch.long)
        need = num_samples * seq_len
        if len(t) < need:
            t = t.repeat((need // len(t)) + 2)
        result = t[:need].reshape(num_samples, seq_len)
        print(f"  数据 shape: {result.shape}, 来源: {' + '.join(sources)}")
        return result


# ═══════════════════════════════════════════════════════════════════
# HuggingFace 后端
# ═══════════════════════════════════════════════════════════════════

class HFBackend(Backend):
    """HuggingFace Hub 后端，支持 hf-mirror 镜像自动检测。"""

    HF_DEFAULT = "https://huggingface.co"
    HF_MIRRORS = {"hf-mirror": "https://hf-mirror.com"}

    def __init__(self, root: str, endpoint: str = "auto"):
        super().__init__(root)
        self.endpoint = self._resolve(endpoint)

    def _resolve(self, endpoint: str) -> str:
        if endpoint and endpoint != "auto":
            os.environ["HF_ENDPOINT"] = endpoint
            return endpoint
        env = os.environ.get("HF_ENDPOINT", "")
        if env:
            return env
        # 自动检测
        if self._ping(self.HF_DEFAULT):
            return self.HF_DEFAULT
        for name, url in self.HF_MIRRORS.items():
            if self._ping(url):
                print(f"  🌐 自动切换到国内镜像: {name} ({url})")
                os.environ["HF_ENDPOINT"] = url
                return url
        print("  ⚠ 无法连接 huggingface.co 及镜像")
        return self.HF_DEFAULT

    @staticmethod
    def _ping(url: str, timeout: int = 3) -> bool:
        try:
            urllib.request.urlopen(
                urllib.request.Request(url + "/api/status", method="HEAD"),
                timeout=timeout,
            )
            return True
        except Exception:
            return False

    def prepare_model(self, model_id: str) -> Tuple[str, dict]:
        return model_id, {"cache_dir": self.model_dir}

    def load_wikitext(self, tokenizer, seq_len: int) -> Optional[List[int]]:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train",
                          cache_dir=self.data_dir)
        texts = [t for t in ds["text"] if isinstance(t, str) and len(t.strip()) > 100]
        return _tokenize(texts[:500], tokenizer, seq_len)

    def load_chinese(self, tokenizer, seq_len: int) -> Optional[List[int]]:
        """尝试 CCI3-HQ → CCI-Data。"""
        from datasets import load_dataset
        for ds_name in ["BAAI/CCI3-HQ", "BAAI/CCI-Data"]:
            try:
                ds = load_dataset(ds_name, split="train", streaming=True,
                                  cache_dir=self.data_dir)
                ds = ds.shuffle(seed=42).take(500)
                texts = [item["text"] for item in ds
                         if isinstance(item.get("text"), str) and len(item["text"]) > 100]
                if texts:
                    return _tokenize(texts, tokenizer, seq_len)
            except Exception:
                continue
        return None


# ═══════════════════════════════════════════════════════════════════
# ModelScope 后端
# ═══════════════════════════════════════════════════════════════════

class ModelScopeBackend(Backend):
    """ModelScope 后端，通过 SDK 下载模型和数据，纯本地加载。"""

    # 模型 ID 映射 (HF → ModelScope)
    MODEL_MAP = {
        "Qwen/Qwen2.5-7B-Instruct": "qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen2.5-7B": "qwen/Qwen2.5-7B",
    }

    def _ms_id(self, model_id: str) -> str:
        return self.MODEL_MAP.get(model_id, model_id)

    def prepare_model(self, model_id: str) -> Tuple[str, dict]:
        """下载模型到本地（已缓存则跳过），返回本地路径。"""
        ms_id = self._ms_id(model_id)
        # 查缓存
        local = self._find_cached(ms_id)
        if local:
            print(f"  ✅ 模型已缓存: {local}")
        else:
            print(f"  通过 ModelScope SDK 下载: {ms_id}")
            from modelscope import snapshot_download
            local = snapshot_download(ms_id, cache_dir=self.model_dir)
            print(f"  下载完成: {local}")
        return local, {"local_files_only": True}

    def load_wikitext(self, tokenizer, seq_len: int) -> Optional[List[int]]:
        """加载英文文本数据。优先 ModelScope → HF mirror → None。"""
        from modelscope.msdatasets import MsDataset
        # ModelScope 上的 WikiText 可能用不同命名
        for ds_id in [
            "modelscope/wikitext",
            "iic/wikitext",
            "wikitext",
        ]:
            try:
                ds = MsDataset.load(ds_id, split="train")
                texts = [t for t in ds["text"]
                         if isinstance(t, str) and len(t.strip()) > 100]
                if texts:
                    return _tokenize(texts[:500], tokenizer, seq_len)
            except Exception:
                continue

        # 回退：HF datasets via hf-mirror（如果有网络）
        try:
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            from datasets import load_dataset
            ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train",
                              cache_dir=self.data_dir)
            texts = [t for t in ds["text"] if isinstance(t, str) and len(t.strip()) > 100]
            return _tokenize(texts[:500], tokenizer, seq_len)
        except Exception:
            return None

    def load_chinese(self, tokenizer, seq_len: int) -> Optional[List[int]]:
        """加载中文文本数据。优先 ModelScope → HF mirror → None。"""
        from modelscope.msdatasets import MsDataset

        # ModelScope 中文数据集（多种命名尝试）
        for ds_id in [
            "modelscope/DuReader_robust",
            "iic/DuReader_robust",
            "DuReader_robust",
            "modelscope/cci-dataset",
            "iic/cci-dataset",
        ]:
            try:
                ds = MsDataset.load(ds_id, split="train")
                texts = []
                for item in ds:
                    t = _extract_text(item)
                    if t and len(t) > 100:
                        texts.append(t)
                        if len(texts) >= 500:
                            break
                if texts:
                    return _tokenize(texts, tokenizer, seq_len)
            except Exception:
                continue

        # 回退：HF datasets via hf-mirror（中文 CCI）
        try:
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            from datasets import load_dataset
            for ds_name in ["BAAI/CCI3-HQ", "BAAI/CCI-Data"]:
                try:
                    ds = load_dataset(ds_name, split="train", streaming=True,
                                      cache_dir=self.data_dir)
                    ds = ds.shuffle(seed=42).take(500)
                    texts = [item["text"] for item in ds
                             if isinstance(item.get("text"), str) and len(item["text"]) > 100]
                    if texts:
                        return _tokenize(texts, tokenizer, seq_len)
                except Exception:
                    continue
        except Exception:
            pass

        # 最后回退：用 wiki 数据代替中文
        return self.load_wikitext(tokenizer, seq_len)

    def _find_cached(self, ms_id: str) -> Optional[str]:
        """查找 ModelScope 已缓存的模型。"""
        org, name = ms_id.split("/")
        candidates = [
            os.path.join(self.model_dir, ms_id),
            os.path.join(self.model_dir, f"models--{org}--{name}"),
        ]
        for path in candidates:
            if os.path.isdir(path) and os.path.exists(os.path.join(path, "config.json")):
                return path
            snap = os.path.join(path, "snapshots")
            if os.path.isdir(snap):
                for sub in os.listdir(snap):
                    sp = os.path.join(snap, sub)
                    if os.path.isdir(sp) and os.path.exists(os.path.join(sp, "config.json")):
                        return sp
        return None


# ═══════════════════════════════════════════════════════════════════
# 共享工具函数
# ═══════════════════════════════════════════════════════════════════

def _tokenize(texts, tokenizer, seq_len: int) -> List[int]:
    """文本列表 → 展平的 token 序列。"""
    tokens = []
    for t in texts:
        ids = tokenizer.encode(t, truncation=True, max_length=seq_len + 1)
        if len(ids) >= seq_len // 2:
            tokens.extend(ids)
    return tokens


def _extract_text(item: dict) -> Optional[str]:
    """从各种格式的数据条目中提取文本。"""
    if "text" in item and isinstance(item["text"], str):
        return item["text"]
    if "content" in item and isinstance(item["content"], str):
        return item["content"]
    if "title" in item and "paragraphs" in item:
        parts = [item["title"]]
        for p in item["paragraphs"][:3]:
            if isinstance(p, dict) and "context" in p:
                parts.append(" ".join(p["context"]) if isinstance(p["context"], list) else p["context"])
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(parts)
    return None


def _random_data(tokenizer, n: int, seq_len: int) -> torch.Tensor:
    return torch.randint(1, min(tokenizer.vocab_size, 50000), (n, seq_len))


def print_gpu_memory(stage: str = ""):
    if torch.cuda.is_available():
        a = torch.cuda.memory_allocated() / 1024**3
        r = torch.cuda.memory_reserved() / 1024**3
        t = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  [GPU] {stage}: allocated={a:.1f}GB, reserved={r:.1f}GB, total={t:.1f}GB")


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# ═══════════════════════════════════════════════════════════════════
# Phase 1: 剪枝
# ═══════════════════════════════════════════════════════════════════

def phase1_prune(backend: Backend, teacher_id: str, output_dir: str, seq_len: int):
    print("\n" + "=" * 60)
    print("Phase 1: 剪枝教师 → 创建学生初始化")
    print("=" * 60)
    print_gpu_memory("启动前")

    # 加载教师
    print(f"\n[1/4] 加载教师模型: {teacher_id}")
    teacher = backend.load_model(teacher_id)
    tokenizer = backend.load_tokenizer(teacher_id)
    teacher_params = count_params(teacher)
    print(f"  教师参数量: {teacher_params/1e9:.2f}B")
    print_gpu_memory("教师加载后")

    # 配置剪枝
    prune_cfg = PruningConfig(
        depth_pruning=True, target_num_layers=PRUNE_TARGET_LAYERS,
        layer_importance_metric="bi",
        width_pruning=True,
        target_ffn_hidden_size=PRUNE_TARGET_FFN_HIDDEN,
        target_hidden_size=PRUNE_TARGET_HIDDEN,
        width_importance_metric="l2",
        recovery_data_ratio=0.05,
    )
    distill_cfg = DistillConfig(
        method="minitron", temperature=TEMPERATURE, alpha=ALPHA,
        prune_config=prune_cfg, output_dir=output_dir,
    )

    # 校准数据
    print(f"\n[2/4] 准备剪枝校准数据 ({CALIB_SAMPLES_FOR_PRUNE} 样本)...")
    calib_data = backend.load_calibration_data(tokenizer, CALIB_SAMPLES_FOR_PRUNE, seq_len)
    calib_loader = DataLoader(TensorDataset(calib_data), batch_size=1, shuffle=False)

    # 执行剪枝
    print(f"\n[3/4] 分析层重要性 + 执行结构化剪枝...")
    distiller = MinitronDistiller(distill_cfg)
    distiller.register_teacher(teacher)
    t0 = time.time()
    student = distiller.prune_teacher(calib_loader)
    print(f"\n  剪枝完成！耗时: {time.time() - t0:.0f}s")
    print(distiller.get_compression_summary())
    student_params = count_params(student)
    print(f"  压缩比: {teacher_params / student_params:.1f}× "
          f"({teacher_params/1e9:.2f}B → {student_params/1e9:.2f}B)")
    print_gpu_memory("剪枝后")

    # 释放教师
    print(f"\n[4/4] 释放教师显存...")
    del teacher; gc.collect(); torch.cuda.empty_cache()
    print_gpu_memory("教师释放后")

    return distiller, student, tokenizer


# ═══════════════════════════════════════════════════════════════════
# Phase 2: 蒸馏训练
# ═══════════════════════════════════════════════════════════════════

def phase2_distill(backend: Backend, distiller: MinitronDistiller,
                   student: nn.Module, tokenizer,
                   teacher_id: str, output_dir: str,
                   max_steps: int, batch_size: int, grad_accum: int,
                   use_lora: bool, seq_len: int):
    print("\n" + "=" * 60)
    print("Phase 2: 蒸馏训练 — 恢复精度")
    print("=" * 60)

    # 重新加载教师 (INT8)
    print(f"\n[1/5] 重新加载教师 (INT8)...")
    try:
        teacher_int8 = backend.load_model(teacher_id, load_in_8bit=True)
        print("  教师加载为 INT8 (~7GB)")
    except Exception as e:
        print(f"  INT8 加载失败 ({e})，回退到 FP16...")
        teacher_int8 = backend.load_model(teacher_id)
    teacher_int8.eval()
    distiller.teacher = teacher_int8
    print_gpu_memory("教师加载后")

    # LoRA
    if use_lora:
        print(f"\n[2/5] 注入 LoRA (rank={LORA_RANK})...")
        student = inject_lora(student, distiller.config)
        trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
        print(f"  可训练: {trainable/1e6:.1f}M / {count_params(student)/1e9:.2f}B "
              f"({trainable/count_params(student)*100:.1f}%)")
        print_gpu_memory("LoRA 注入后")

    # 训练数据
    print(f"\n[3/5] 准备蒸馏训练数据 ({NUM_TRAIN_SAMPLES} 样本)...")
    train_data = backend.load_calibration_data(tokenizer, NUM_TRAIN_SAMPLES, seq_len)
    train_loader = DataLoader(TensorDataset(train_data, train_data.clone()),
                              batch_size=batch_size, shuffle=True)
    def collate(b):
        return {"input_ids": torch.stack([x[0] for x in b]),
                "labels": torch.stack([x[1] for x in b])}
    train_loader.collate_fn = collate

    # 配置训练器
    print(f"\n[4/5] 初始化训练器...")
    train_cfg = distiller.config.copy(
        max_training_steps=max_steps, batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=LEARNING_RATE, warmup_steps=100,
        max_grad_norm=1.0, output_dir=output_dir,
    )
    distiller.config = train_cfg
    trainer = DistillTrainer(distiller, train_cfg)
    print(f"  设备: {trainer.device} | 有效 batch: {batch_size}×{grad_accum}={batch_size*grad_accum}")
    print(f"  总步数: {max_steps} | AMP: {'✅' if torch.cuda.is_available() else '❌'}")

    # 训练
    print(f"\n[5/5] 开始蒸馏训练...")
    t0 = time.time()
    metrics = trainer.train(
        train_loader, num_steps=max_steps, log_every=50, save_every=500,
        checkpoint_dir=output_dir, use_amp=torch.cuda.is_available(),
        early_stopping_patience=5,
    )
    final_loss = metrics["metrics"][-1]["loss"] if metrics["metrics"] else float("nan")
    print(f"\n  训练完成！总耗时: {(time.time()-t0)/60:.1f} min, 最终 loss: {final_loss:.4f}")
    print_gpu_memory("训练后")
    return trainer


# ═══════════════════════════════════════════════════════════════════
# Phase 3: 保存
# ═══════════════════════════════════════════════════════════════════

def phase3_save(distiller: MinitronDistiller, tokenizer,
                teacher_id: str, output_dir: str,
                max_steps: int, use_lora: bool):
    print("\n" + "=" * 60)
    print("Phase 3: 保存蒸馏模型")
    print("=" * 60)

    student = distiller.get_student()
    student.eval()

    if use_lora:
        print(f"\n[1/3] 合并 LoRA...")
        merge_lora(student)

    final_dir = os.path.join(output_dir, "final")
    print(f"\n[2/3] 保存到 {final_dir} ...")
    save_distilled_model(student, tokenizer, distiller.config, final_dir)

    print(f"\n[3/3] 保存压缩报告...")
    total = count_params(student)
    report = {
        "teacher_model": teacher_id, "student_params": total,
        "compression_ratio": round(7_600_000_000 / max(total, 1), 1),
        "method": "Minitron", "training_steps": max_steps,
        "output_fp16_gb": round(total * 2 / 1e9, 2),
        "output_int4_gb": round(total * 0.5 / 1e9, 2),
    }
    with open(os.path.join(output_dir, "compression_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n{'='*60}")
    print(f"✅ 蒸馏完成！")
    print(f"  模型位置: {final_dir}")
    print(f"  参数量: {total/1e9:.2f}B | 压缩比: {report['compression_ratio']}×")
    print(f"  FP16: ~{report['output_fp16_gb']}GB | INT4: ~{report['output_int4_gb']}GB")
    print(f"{'='*60}")


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="7B → 4B 知识蒸馏 (Minitron)")
    parser.add_argument("--teacher", type=str, default=TEACHER_ID)
    parser.add_argument("--output", type=str, default=OUTPUT_DIR)
    parser.add_argument("--steps", type=int, default=MAX_STEPS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--grad_accum", type=int, default=GRADIENT_ACCUM)
    parser.add_argument("--seq_len", type=int, default=SEQUENCE_LENGTH)
    parser.add_argument("--no_lora", action="store_true")
    parser.add_argument("--mirror", type=str, default="auto",
                        choices=["auto", "hf-mirror", "modelscope", "direct"],
                        help="下载后端: auto/hf-mirror/modelscope/direct")
    args = parser.parse_args()

    # ─── 选择后端 ───
    if args.mirror == "modelscope":
        backend: Backend = ModelScopeBackend(MODELS_ROOT)
        print("  📦 后端: ModelScope SDK")
    else:
        endpoint_map = {"auto": "auto", "hf-mirror": "https://hf-mirror.com",
                        "direct": HFBackend.HF_DEFAULT}
        backend = HFBackend(MODELS_ROOT, endpoint=endpoint_map[args.mirror])
        print(f"  📦 后端: HuggingFace ({backend.endpoint})")

    # ─── 参数 ───
    teacher_id = args.teacher
    output_dir = args.output
    use_lora = not args.no_lora

    print("=" * 60)
    print("7B → 4B 知识蒸馏 (Minitron)")
    print("=" * 60)
    print(f"  教师: {teacher_id} | 输出: {output_dir}")
    print(f"  LoRA: {'✅' if use_lora else '❌'} | 步数: {args.steps}")
    print(f"  Batch: {args.batch_size}×{args.grad_accum} | seq_len: {args.seq_len}")
    print("=" * 60)

    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  GPU: {gpu} ({mem:.0f}GB)")
        if mem < 22:
            print("  ⚠ 显存 < 22GB，建议开启 LoRA")
    else:
        print("  ⚠ 未检测到 GPU")

    # ─── 执行 ───
    os.makedirs(output_dir, exist_ok=True)
    distiller, student, tokenizer = phase1_prune(backend, teacher_id, output_dir, args.seq_len)
    phase2_distill(backend, distiller, student, tokenizer,
                   teacher_id, output_dir,
                   args.steps, args.batch_size, args.grad_accum,
                   use_lora, args.seq_len)
    phase3_save(distiller, tokenizer, teacher_id, output_dir, args.steps, use_lora)

    print("\n下一步:")
    print(f"  测试:  transformers.AutoModelForCausalLM.from_pretrained('{output_dir}/final')")
    print(f"  量化:  使用 distill.quant 做 INT4 量化 → 可部署到端侧 NPU")


if __name__ == "__main__":
    main()
