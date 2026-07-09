#!/usr/bin/env python3
"""
======================================================================
7B → 4B 知识蒸馏脚本 (A10 24GB 优化版)
======================================================================

教师模型:  Qwen/Qwen2.5-7B-Instruct  (Apache 2.0 license, 7.6B params)
学生模型:  教师剪枝 → ~4B params
GPU:       NVIDIA A10 (24GB VRAM)

方法:  Minitron (结构化剪枝 + 自蒸馏恢复)

流程:
    Phase 1: 加载教师 → 分析重要性 → 深度+宽度剪枝 → 学生初始化 (~4B)
    Phase 2: 学生用教师软标签蒸馏训练 → 精度恢复

显存策略 (A10 24GB):
    - 教师加载为 FP16 (~14GB)，剪枝后释放
    - 蒸馏训练时教师使用 INT8 (~7GB) + 学生 FP16 (~8GB) + LoRA
    - Peak: ~20GB，A10 安全运行

运行:
    python distill_7b_to_4b.py

依赖:
    pip install torch transformers accelerate datasets peft bitsandbytes
======================================================================
"""

import os
import sys
import time
import gc
import json
import argparse
from typing import Optional

# ─── 国内 HuggingFace 镜像 (阿里云等无法直连 huggingface.co) ───
# hf-mirror.com 是 HF Hub 的完整 API 镜像，直接设置 HF_ENDPOINT 即可透明使用
# ModelScope 不兼容 HF Hub API，需要用其 SDK 下载后再 HF 加载，见下方 _download_via_modelscope()
_HF_MIRRORS = {
    "hf-mirror": "https://hf-mirror.com",
}
_HF_DEFAULT = "https://huggingface.co"

# ModelScope → HF 的模型名映射
_MODELSCOPE_TO_HF = {
    "Qwen/Qwen2.5-7B-Instruct": "qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-7B": "qwen/Qwen2.5-7B",
}


def _detect_hf_endpoint() -> str:
    """检测 HF 是否可达，不可达则自动切到国内镜像。"""
    env_endpoint = os.environ.get("HF_ENDPOINT", "")
    if env_endpoint:
        return env_endpoint

    import urllib.request
    try:
        req = urllib.request.Request(_HF_DEFAULT + "/api/status", method="HEAD")
        urllib.request.urlopen(req, timeout=3)
        return _HF_DEFAULT
    except Exception:
        pass

    for name, url in _HF_MIRRORS.items():
        try:
            req = urllib.request.Request(url + "/api/status", method="HEAD")
            urllib.request.urlopen(req, timeout=3)
            print(f"  🌐 自动切换到国内镜像: {name} ({url})")
            return url
        except Exception:
            continue

    print(f"  ⚠️  无法连接 huggingface.co 及已知镜像，请检查网络")
    print(f"  💡 手动设置: export HF_ENDPOINT=https://hf-mirror.com")
    return _HF_DEFAULT


def _find_modelscope_cache(model_id: str, cache_root: str) -> Optional[str]:
    """在 ModelScope 缓存目录中查找已下载的模型，防重复下载。"""
    # ModelScope 的缓存结构类似 HF: cache_root/<model_id>/
    # 也检查 HF 兼容格式: cache_root/models--<org>--<name>/
    candidates = []
    parts = model_id.split("/")
    if len(parts) == 2:
        org, name = parts
        candidates.extend([
            os.path.join(cache_root, model_id),
            os.path.join(cache_root, f"models--{org}--{name}"),
        ])
    candidates.append(os.path.join(cache_root, model_id))

    for path in candidates:
        if os.path.isdir(path) and os.path.exists(os.path.join(path, "config.json")):
            return path
        # 也检查 snapshots 子目录
        snapshots = os.path.join(path, "snapshots")
        if os.path.isdir(snapshots):
            for sub in os.listdir(snapshots):
                sub_path = os.path.join(snapshots, sub)
                if os.path.isdir(sub_path) and os.path.exists(os.path.join(sub_path, "config.json")):
                    return sub_path

    return None


def _download_via_modelscope(model_id: str, local_dir: str) -> Optional[str]:
    """
    通过 ModelScope SDK 下载模型到本地目录，返回本地路径。
    下载完成后可以用 HF 的 from_pretrained(returned_path, local_files_only=True) 加载。

    适用场景：hf-mirror.com 也连不上时，ModelScope 通常在阿里云内网可达。
    """
    try:
        from modelscope import snapshot_download
        ms_model_id = _MODELSCOPE_TO_HF.get(model_id, model_id)
        print(f"  通过 ModelScope 下载模型: {ms_model_id}")
        local_path = snapshot_download(ms_model_id, cache_dir=local_dir)
        print(f"  下载完成，本地路径: {local_path}")
        return local_path
    except ImportError:
        print(f"  ModelScope SDK 未安装。pip install modelscope")
        return None
    except Exception as e:
        print(f"  ModelScope 下载失败: {e}")
        return None

# ─── 确保 bytedance 项目在 Python path 中 ───
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ─── 导入蒸馏框架 ───
from distill import (
    DistillConfig, PruningConfig,
    MinitronDistiller, DistillTrainer,
    inject_lora, merge_lora,
    save_distilled_model, load_distilled_model,
    setup_logger,
)

setup_logger("distill", level=20)  # INFO level

# ═══════════════════════════════════════════════════════════════════
# 配置
# ═══════════════════════════════════════════════════════════════════

# ─── 目录结构 ───
#   ./models/
#     ├── hub/                     ← HuggingFace 模型缓存
#     │   └── models--Qwen--Qwen2.5-7B-Instruct/  (自动创建)
#     ├── distilled_4b/            ← 蒸馏输出 + checkpoint
#     │   ├── final/               ← 最终保存的模型
#     │   └── step_*.pt            ← 训练 checkpoint
#     └── data/                    ← 校准数据缓存
#         └── calibration.pt
MODELS_ROOT = os.path.join(SCRIPT_DIR, "models")
HF_CACHE_DIR = os.path.join(MODELS_ROOT, "hub")      # HF 模型下载到这里
OUTPUT_DIR = os.path.join(MODELS_ROOT, "distilled_4b")  # 蒸馏输出
DATA_CACHE_DIR = os.path.join(MODELS_ROOT, "data")      # 数据集缓存

# 模型选择 — Qwen2.5-7B：Apache 2.0 开源，中文英文均优秀
TEACHER_ID = "Qwen/Qwen2.5-7B-Instruct"

# 剪枝目标 (7B → ~4B)
# Qwen2.5-7B: 28 layers, hidden=3584, intermediate=18944
PRUNE_TARGET_LAYERS = 20           # 28 → 20 (保留 71%)
PRUNE_TARGET_FFN_HIDDEN = 9472     # 18944 → 9472 (保留 50%)
PRUNE_TARGET_HIDDEN = 2560         # 3584 → 2560 (保留 71%)

# 训练参数 (A10 24GB 优化)
BATCH_SIZE = 1                     # 每步 1 条序列
GRADIENT_ACCUM = 8                 # 有效 batch = 1×8 = 8
MAX_STEPS = 3000                   # 总训练步数
SEQUENCE_LENGTH = 1024             # 序列长度（A10 显存受限，用 1K 而非 2K）
LEARNING_RATE = 1e-4
TEMPERATURE = 3.0                  # KD 软标签温度
ALPHA = 0.7                        # KD 损失权重

# LoRA (A10 必须开启)
USE_LORA = True
LORA_RANK = 16
LORA_ALPHA = 32

# 数据
NUM_TRAIN_SAMPLES = 2000           # 训练样本数
CALIB_SAMPLES_FOR_PRUNE = 64       # 剪枝校准样本数

# ═══════════════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════════════

def print_gpu_memory(stage: str = ""):
    """打印当前 GPU 显存使用情况。"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  [GPU] {stage}: allocated={allocated:.1f}GB, "
              f"reserved={reserved:.1f}GB, total={total:.1f}GB")


def count_params(model: nn.Module) -> int:
    """统计模型参数总数。"""
    return sum(p.numel() for p in model.parameters())


def make_calibration_data(
    tokenizer,
    num_samples: int,
    seq_len: int,
    lang: str = "auto",   # "auto" | "zh" | "en" | "mixed"
) -> torch.Tensor:
    """
    生成校准/训练数据。按优先级尝试多个真实数据源：

    数据源回退链：
       1. mixed: WikiText-2 (英文) + BAAI/CCI (中文) 混合    ← 推荐
       2. zh:    BAAI/CCI3-HQ → WikiText-2  → 随机
       3. en:    WikiText-2   → C4          → 随机
       4. auto:  根据 tokenizer 语言自动选择

    所有数据源失败时才回退到随机数据（仅用于管线验证）。
    """
    tokenizer.pad_token = tokenizer.eos_token

    try:
        from datasets import load_dataset
    except ImportError:
        print("  datasets 库未安装，使用随机数据...")
        print("  pip install datasets 以加载真实文本")
        return _random_data(tokenizer, num_samples, seq_len)

    # ── 根据 lang 选择数据源回退链 ──
    if lang == "auto":
        # 简单启发式：检查 tokenizer 是否有中文字符
        test_chars = tokenizer.decode(list(range(min(10000, tokenizer.vocab_size))))
        has_chinese = any('一' <= c <= '鿿' for c in test_chars)
        lang = "mixed" if has_chinese else "en"

    fallback_chain = {
        "mixed": [
            ("WikiText-2 (英文)",  lambda: _load_wikitext(tokenizer, seq_len)),
            ("CCI3-HQ (中文)",     lambda: _load_cci_chinese(tokenizer, seq_len)),
        ],
        "zh": [
            ("CCI3-HQ (中文)",     lambda: _load_cci_chinese(tokenizer, seq_len)),
            ("WikiText-2 (英文)",  lambda: _load_wikitext(tokenizer, seq_len)),
        ],
        "en": [
            ("WikiText-2 (英文)",  lambda: _load_wikitext(tokenizer, seq_len)),
            ("C4 (英文)",          lambda: _load_c4(tokenizer, seq_len)),
        ],
    }.get(lang, [("WikiText-2", lambda: _load_wikitext(tokenizer, seq_len))])

    # ── 逐个尝试数据源 ──
    all_tokens = []
    sources_used = []

    for name, loader_fn in fallback_chain:
        try:
            print(f"  尝试加载: {name}...", end=" ")
            tokens = loader_fn()
            if tokens is not None and len(tokens) > 0:
                all_tokens.extend(tokens)
                sources_used.append(name)
                print(f"✅ ({len(tokens):,} tokens)")
            else:
                print(f"❌ (空数据)")
        except Exception as e:
            print(f"❌ ({e})")

    # ── 如果多个源都成功，交错混合 ──
    if len(sources_used) == 0:
        print(f"  ⚠ 所有真实数据源加载失败，回退到随机数据！")
        print(f"  ⚠ 随机数据仅用于验证管线，实际蒸馏请提供真实文本。")
        return _random_data(tokenizer, num_samples, seq_len)

    token_tensor = torch.tensor(all_tokens, dtype=torch.long)

    # 切成 num_samples 段
    total_needed = num_samples * seq_len
    if len(token_tensor) < total_needed:
        repeats = (total_needed // len(token_tensor)) + 2
        token_tensor = token_tensor.repeat(repeats)
    result = token_tensor[:total_needed].reshape(num_samples, seq_len)

    print(f"  数据 shape: {result.shape}, 来源: {' + '.join(sources_used)}")
    return result


def _random_data(tokenizer, num_samples: int, seq_len: int) -> torch.Tensor:
    """纯随机数据（仅用于管线验证）。"""
    vocab_size = tokenizer.vocab_size
    return torch.randint(1, min(vocab_size, 50000), (num_samples, seq_len))


def _load_wikitext(tokenizer, seq_len: int, max_texts: int = 500):
    """加载 WikiText-2 英文数据集。"""
    from datasets import load_dataset
    dataset = load_dataset(
        "wikitext", "wikitext-2-raw-v1", split="train",
        cache_dir=DATA_CACHE_DIR,
    )
    texts = [t for t in dataset["text"] if len(t.strip()) > 100]
    return _tokenize_texts(texts[:max_texts], tokenizer, seq_len)


def _load_c4(tokenizer, seq_len: int, max_texts: int = 500):
    """加载 C4 英文数据集（Colossal Clean Crawled Corpus）。"""
    from datasets import load_dataset
    dataset = load_dataset(
        "allenai/c4", "en", split="train", streaming=True,
        cache_dir=DATA_CACHE_DIR,
    )
    dataset = dataset.shuffle(seed=42).take(max_texts)
    texts = [item["text"] for item in dataset if len(item.get("text", "")) > 100]
    return _tokenize_texts(texts, tokenizer, seq_len)


def _load_cci_chinese(tokenizer, seq_len: int, max_texts: int = 500):
    """加载中文数据集（BAAI/CCI3-HQ）。"""
    try:
        from datasets import load_dataset
        dataset = load_dataset(
            "BAAI/CCI3-HQ", split="train", streaming=True,
            cache_dir=DATA_CACHE_DIR,
        )
        dataset = dataset.shuffle(seed=42).take(max_texts)
        texts = [item["text"] for item in dataset if len(item.get("text", "")) > 100]
        if len(texts) < 50:
            dataset = load_dataset(
                "BAAI/CCI-Data", split="train", streaming=True,
                cache_dir=DATA_CACHE_DIR,
            )
            dataset = dataset.shuffle(seed=42).take(max_texts)
            texts = [item["text"] for item in dataset if len(item.get("text", "")) > 100]
        return _tokenize_texts(texts, tokenizer, seq_len)
    except Exception:
        try:
            dataset = load_dataset(
                "BAAI/CCI-Data", split="train", streaming=True,
                cache_dir=DATA_CACHE_DIR,
            )
            dataset = dataset.shuffle(seed=42).take(max_texts)
            texts = [item["text"] for item in dataset if len(item.get("text", "")) > 100]
            return _tokenize_texts(texts, tokenizer, seq_len)
        except Exception:
            raise


def _tokenize_texts(texts, tokenizer, seq_len: int):
    """将文本列表 tokenize 并展平为 token 序列列表。"""
    all_tokens = []
    for text in texts:
        tokens = tokenizer.encode(text, truncation=True, max_length=seq_len + 1)
        if len(tokens) >= seq_len // 2:  # 过滤太短的文本
            all_tokens.extend(tokens)
    return all_tokens


# ═══════════════════════════════════════════════════════════════════
# Phase 1: 加载教师 → 剪枝 → 获得学生初始化
# ═══════════════════════════════════════════════════════════════════

def phase1_prune(
    teacher_id: str = TEACHER_ID,
    output_dir: str = OUTPUT_DIR,
    hf_cache_dir: str = HF_CACHE_DIR,
    local_model_path: Optional[str] = None,
    seq_len: int = SEQUENCE_LENGTH,
    **kwargs,
):
    """Phase 1: 结构化剪枝教师模型，创建 ~4B 学生。"""
    print("\n" + "=" * 60)
    print("Phase 1: 剪枝教师 → 创建学生初始化")
    print("=" * 60)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print_gpu_memory("启动前")

    # ── 确定模型加载路径 ──
    if local_model_path is not None and os.path.isdir(local_model_path):
        # ModelScope 已下载到本地，直接离线加载
        load_from = local_model_path
        load_kwargs = {"local_files_only": True}
        print(f"  从本地路径加载模型: {load_from}")
    else:
        # 从 HF Hub / mirror 加载
        load_from = teacher_id
        load_kwargs = {"cache_dir": hf_cache_dir}
        print(f"  模型缓存目录: {hf_cache_dir}")

    # ── 1a. 加载教师 (FP16, GPU) ──
    print(f"\n[1/4] 加载教师模型: {teacher_id}")
    teacher = AutoModelForCausalLM.from_pretrained(
        load_from,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
        **load_kwargs,
    )
    teacher.eval()
    teacher_params = count_params(teacher)
    print(f"  教师参数量: {teacher_params/1e9:.2f}B")
    print_gpu_memory("教师加载后")

    # ── 1b. 加载 tokenizer ──
    tokenizer = AutoTokenizer.from_pretrained(
        load_from, trust_remote_code=True, **load_kwargs,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── 1c. 配置剪枝参数 ──
    prune_cfg = PruningConfig(
        depth_pruning=True,
        target_num_layers=PRUNE_TARGET_LAYERS,
        layer_importance_metric="bi",       # Block Influence

        width_pruning=True,
        target_ffn_hidden_size=PRUNE_TARGET_FFN_HIDDEN,
        target_hidden_size=PRUNE_TARGET_HIDDEN,
        width_importance_metric="l2",       # 权重 L2 norm

        recovery_data_ratio=0.05,
    )

    distill_cfg = DistillConfig(
        method="minitron",
        temperature=TEMPERATURE,
        alpha=ALPHA,
        prune_config=prune_cfg,
        output_dir=output_dir,
    )

    # ── 1d. 准备剪枝校准数据 ──
    print(f"\n[2/4] 准备剪枝校准数据 ({CALIB_SAMPLES_FOR_PRUNE} 样本)...")
    calib_data = make_calibration_data(tokenizer, CALIB_SAMPLES_FOR_PRUNE, seq_len)
    calib_loader = DataLoader(
        TensorDataset(calib_data),
        batch_size=1,
        shuffle=False,
    )

    # ── 1e. 执行剪枝 ──
    print(f"\n[3/4] 分析层重要性 + 执行结构化剪枝...")
    distiller = MinitronDistiller(distill_cfg)
    distiller.register_teacher(teacher)

    t0 = time.time()
    student = distiller.prune_teacher(calib_loader)
    dt = time.time() - t0

    print(f"\n  剪枝完成！耗时: {dt:.0f}s")
    print(distiller.get_compression_summary())
    student_params = count_params(student)
    compression = teacher_params / student_params
    print(f"  压缩比: {compression:.1f}× ({teacher_params/1e9:.2f}B → {student_params/1e9:.2f}B)")
    print_gpu_memory("剪枝后")

    # ── 1f. 清理：释放教师，只保留学生 ──
    print(f"\n[4/4] 释放教师显存，准备蒸馏训练...")
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    print_gpu_memory("教师释放后")

    return distiller, student, tokenizer


# ═══════════════════════════════════════════════════════════════════
# Phase 2: 蒸馏训练 — 学生用教师软标签恢复精度
# ═══════════════════════════════════════════════════════════════════

def phase2_distill(
    distiller: MinitronDistiller,
    student: nn.Module,
    tokenizer,
    teacher_id: str = TEACHER_ID,
    output_dir: str = OUTPUT_DIR,
    hf_cache_dir: str = HF_CACHE_DIR,
    local_model_path: Optional[str] = None,
    max_steps: int = MAX_STEPS,
    batch_size: int = BATCH_SIZE,
    grad_accum: int = GRADIENT_ACCUM,
    use_lora: bool = USE_LORA,
    seq_len: int = SEQUENCE_LENGTH,
    **kwargs,
):
    """Phase 2: 蒸馏训练恢复学生精度。"""
    print("\n" + "=" * 60)
    print("Phase 2: 蒸馏训练 — 恢复精度")
    print("=" * 60)

    # ── 确定模型加载路径 ──
    if local_model_path is not None and os.path.isdir(local_model_path):
        load_from = local_model_path
        load_kwargs = {"local_files_only": True}
    else:
        load_from = teacher_id
        load_kwargs = {"cache_dir": hf_cache_dir}

    # ── 2a. 重新加载教师 (INT8, 省显存) ──
    print(f"\n[1/5] 重新加载教师 (INT8 量化, 用于生成软标签)...")
    from transformers import AutoModelForCausalLM

    try:
        teacher_int8 = AutoModelForCausalLM.from_pretrained(
            load_from,
            load_in_8bit=True,
            device_map="auto",
            trust_remote_code=True,
            **load_kwargs,
        )
        print("  教师加载为 INT8 (~7GB)")
    except (ImportError, RuntimeError) as e:
        print(f"  INT8 加载失败 ({e})，回退到 FP16...")
        print("  ⚠ A10 上可能 OOM，建议: pip install bitsandbytes")
        teacher_int8 = AutoModelForCausalLM.from_pretrained(
            load_from,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
            **load_kwargs,
        )
    teacher_int8.eval()
    print_gpu_memory("教师 INT8 加载后")

    # 替换 distiller 中的教师为 INT8 版本
    distiller.teacher = teacher_int8

    # ── 2b. 注入 LoRA (A10 必需) ──
    if use_lora:
        print(f"\n[2/5] 注入 LoRA 适配器 (rank={LORA_RANK})...")
        student = inject_lora(student, distiller.config)
        trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
        total = count_params(student)
        print(f"  可训练参数: {trainable/1e6:.1f}M / {total/1e9:.2f}B ({trainable/total*100:.1f}%)")
        print_gpu_memory("LoRA 注入后")

    # ── 2c. 准备训练数据 ──
    print(f"\n[3/5] 准备蒸馏训练数据 ({NUM_TRAIN_SAMPLES} 样本)...")
    train_data = make_calibration_data(tokenizer, NUM_TRAIN_SAMPLES, seq_len)

    from torch.utils.data import DataLoader, TensorDataset
    train_loader = DataLoader(
        TensorDataset(train_data, train_data.clone()),
        batch_size=batch_size,
        shuffle=True,
    )
    def collate(batch):
        input_ids = torch.stack([b[0] for b in batch])
        labels = torch.stack([b[1] for b in batch])
        return {"input_ids": input_ids, "labels": labels}
    train_loader.collate_fn = collate

    # ── 2d. 配置训练器 ──
    print(f"\n[4/5] 初始化训练器...")
    train_cfg = distiller.config.copy(
        max_training_steps=max_steps,
        batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=LEARNING_RATE,
        warmup_steps=100,
        max_grad_norm=1.0,
        output_dir=output_dir,
    )
    distiller.config = train_cfg

    trainer = DistillTrainer(distiller, train_cfg)
    print(f"  设备: {trainer.device}")
    print(f"  有效 batch size: {batch_size}×{grad_accum} = {batch_size*grad_accum}")
    print(f"  总步数: {max_steps} (≈ {max_steps * batch_size * grad_accum} tokens)")
    print(f"  AMP: {'✅' if torch.cuda.is_available() else '❌'}")

    # ── 2e. 开始训练 ──
    print(f"\n[5/5] 开始蒸馏训练...")
    t0 = time.time()
    metrics = trainer.train(
        train_loader,
        num_steps=max_steps,
        log_every=50,
        save_every=500,
        checkpoint_dir=output_dir,
        use_amp=torch.cuda.is_available(),
        early_stopping_patience=5,
    )
    dt = time.time() - t0
    final_loss = metrics["metrics"][-1]["loss"] if metrics["metrics"] else float("nan")
    print(f"\n  训练完成！总耗时: {dt/60:.1f} min, 最终 loss: {final_loss:.4f}")
    print_gpu_memory("训练后")
    return trainer


# ═══════════════════════════════════════════════════════════════════
# Phase 3: 保存模型
# ═══════════════════════════════════════════════════════════════════

def phase3_save(
    distiller: MinitronDistiller,
    tokenizer,
    teacher_id: str = TEACHER_ID,
    output_dir: str = OUTPUT_DIR,
    max_steps: int = MAX_STEPS,
    use_lora: bool = USE_LORA,
    **kwargs,
):
    """Phase 3: 合并 LoRA + 保存最终模型。"""
    print("\n" + "=" * 60)
    print("Phase 3: 保存蒸馏模型")
    print("=" * 60)

    student = distiller.get_student()
    student.eval()

    # ── 合并 LoRA ──
    if use_lora:
        print(f"\n[1/3] 合并 LoRA 适配器 → 标准 nn.Linear...")
        merge_lora(student)

    # ── 保存 ──
    final_dir = os.path.join(output_dir, "final")
    print(f"\n[2/3] 保存模型到 {final_dir} ...")
    save_distilled_model(student, tokenizer, distiller.config, final_dir)

    # ── 保存压缩报告 ──
    print(f"\n[3/3] 保存压缩报告...")
    total_params = count_params(student)
    report = {
        "teacher_model": teacher_id,
        "compression_method": "Minitron (depth + width pruning + self-distillation)",
        "teacher_params": 7_600_000_000,
        "student_params": total_params,
        "compression_ratio": round(7_600_000_000 / max(total_params, 1), 1),
        "target_layers": PRUNE_TARGET_LAYERS,
        "target_ffn_hidden": PRUNE_TARGET_FFN_HIDDEN,
        "target_hidden": PRUNE_TARGET_HIDDEN,
        "training_steps": max_steps,
        "temperature": TEMPERATURE,
        "alpha": ALPHA,
        "used_lora": use_lora,
        "gpu": "NVIDIA A10 24GB",
        "output_size_gb": round(total_params * 2 / 1e9, 2),
        "output_size_int4_gb": round(total_params * 0.5 / 1e9, 2),
    }
    with open(os.path.join(output_dir, "compression_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n{'='*60}")
    print(f"✅ 蒸馏完成！")
    print(f"  模型位置: {final_dir}")
    print(f"  参数量: {total_params/1e9:.2f}B")
    print(f"  压缩比: {report['compression_ratio']}×")
    print(f"  FP16 存储: ~{report['output_size_gb']} GB")
    print(f"  INT4 存储: ~{report['output_size_int4_gb']} GB  ← 端侧部署")
    print(f"{'='*60}")


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    # ── 解析命令行参数 ──
    parser = argparse.ArgumentParser(description="7B → 4B 知识蒸馏 (Minitron)")
    parser.add_argument("--teacher", type=str, default=None,
                        help="HuggingFace 教师模型 ID")
    parser.add_argument("--output", type=str, default=None,
                        help="输出目录")
    parser.add_argument("--steps", type=int, default=None,
                        help="蒸馏训练步数")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="每 GPU batch size")
    parser.add_argument("--grad_accum", type=int, default=None,
                        help="梯度累积步数")
    parser.add_argument("--no_lora", action="store_true",
                        help="禁用 LoRA (需要 >24GB 显存)")
    parser.add_argument("--seq_len", type=int, default=None,
                        help="训练序列长度")
    parser.add_argument("--mirror", type=str, default="auto",
                        choices=["auto", "hf-mirror", "modelscope", "direct"],
                        help="模型下载: auto(自动)/hf-mirror(镜像)/modelscope(阿里云SDK)/direct(直连)")
    args = parser.parse_args()

    # ── 设置 HuggingFace 镜像 ──
    if args.mirror == "modelscope":
        # ModelScope 模式: 用 modelscope SDK 下载到本地目录，不设置 HF_ENDPOINT
        hf_endpoint = "modelscope (download to local cache)"
        os.environ.pop("HF_ENDPOINT", None)  # 确保不干扰
    elif args.mirror == "auto":
        hf_endpoint = _detect_hf_endpoint()
        os.environ["HF_ENDPOINT"] = hf_endpoint
    elif args.mirror == "direct":
        hf_endpoint = _HF_DEFAULT
        os.environ["HF_ENDPOINT"] = hf_endpoint
    else:
        hf_endpoint = _HF_MIRRORS.get(args.mirror, _HF_DEFAULT)
        os.environ["HF_ENDPOINT"] = hf_endpoint

    # ── ModelScope 下载（已有缓存则跳过） ──
    local_model_path: Optional[str] = None
    if args.mirror == "modelscope":
        ms_model_id = _MODELSCOPE_TO_HF.get(
            args.teacher or TEACHER_ID, args.teacher or TEACHER_ID
        )
        # 检查是否已下载过
        cached = _find_modelscope_cache(ms_model_id, HF_CACHE_DIR)
        if cached is not None:
            print(f"  ✅ 模型已缓存，跳过下载: {cached}")
            local_model_path = cached
        else:
            print("  通过 ModelScope SDK 下载模型...")
            local_model_path = _download_via_modelscope(
                ms_model_id := args.teacher or TEACHER_ID, HF_CACHE_DIR
            )
            if local_model_path is None:
                print("  ❌ ModelScope 下载失败，尝试切到 hf-mirror 重试...")
                print("  💡 或者直接运行: python distill_7b_to_4b.py --mirror hf-mirror")
                sys.exit(1)

    # ── 用命令行参数覆盖模块级默认值 ──
    teacher_id = args.teacher or TEACHER_ID
    output_dir = args.output or OUTPUT_DIR
    max_steps = args.steps or MAX_STEPS
    batch_size = args.batch_size or BATCH_SIZE
    grad_accum = args.grad_accum or GRADIENT_ACCUM
    use_lora = not args.no_lora
    seq_len = args.seq_len or SEQUENCE_LENGTH

    print("=" * 60)
    print("7B → 4B 知识蒸馏 (Minitron)")
    print("=" * 60)
    print(f"  教师模型:    {teacher_id}")
    print(f"  HF 端点:     {hf_endpoint}")
    print(f"  GPU:         NVIDIA A10 (24GB)")
    print(f"  方法:        结构化剪枝 + 自蒸馏恢复")
    print(f"  输出目录:    {output_dir}")
    print(f"  LoRA:        {'✅ 开启' if use_lora else '❌ 关闭'}")
    print(f"  训练步数:    {max_steps}")
    print(f"  Batch size:  {batch_size} × {grad_accum} (grad accum)")
    print("=" * 60)

    # 检查 GPU
    if not torch.cuda.is_available():
        print("\n⚠️  未检测到 GPU！蒸馏将在 CPU 上进行，速度极慢。")
        print("   建议至少使用一张 A10 或以上 GPU。")
    else:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"\n  GPU: {gpu_name} ({gpu_mem:.0f}GB)")
        if gpu_mem < 22:
            print(f"  ⚠️  显存 < 22GB，可能 OOM。建议减小 --seq_len 或开启 LoRA。")

    # ─── 创建所有目录 ───
    for d in [output_dir, HF_CACHE_DIR, DATA_CACHE_DIR]:
        os.makedirs(d, exist_ok=True)

    print(f"\n  目录结构:")
    print(f"    模型缓存:  {HF_CACHE_DIR}")
    print(f"    蒸馏输出:  {output_dir}")
    print(f"    数据缓存:  {DATA_CACHE_DIR}")

    # ─── 打包运行参数 ───
    run_params = dict(
        teacher_id=teacher_id, output_dir=output_dir,
        hf_cache_dir=HF_CACHE_DIR,
        local_model_path=local_model_path,
        max_steps=max_steps, batch_size=batch_size, grad_accum=grad_accum,
        use_lora=use_lora, seq_len=seq_len,
    )

    # ─── 执行三个 Phase ───
    distiller, student, tokenizer = phase1_prune(**run_params)
    trainer = phase2_distill(distiller, student, tokenizer, **run_params)
    phase3_save(distiller, tokenizer, **run_params)

    print("\n下一步:")
    print(f"  1. 测试模型:  python -c \"from transformers import AutoModelForCausalLM; "
          f"m = AutoModelForCausalLM.from_pretrained('{output_dir}/final', trust_remote_code=True)\"")
    print(f"  2. INT4 量化: 使用 distill.quant 对模型做 INT4 量化 → ~2GB")
    print(f"  3. 端侧部署:   量化后部署到 Jetson / Snapdragon 等端侧 NPU")
    print()


if __name__ == "__main__":
    main()
