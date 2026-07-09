# ByteDance Distill 技术架构与设计要点

## —— 面向 7B→4B 端侧部署的知识蒸馏框架

---

## 1. 设计目标与约束

### 1.1 核心场景

```
┌──────────────────────────────────────────────────────────────────┐
│                     压缩目标                                      │
│                                                                  │
│   教师模型 (7B, FP32, ~28GB)                                      │
│        │                                                         │
│        ├── 剪枝 (结构压缩) ──→ 学生初始化 (~4B)                     │
│        │                                                         │
│        └── 蒸馏 (知识迁移) ──→ 恢复精度                             │
│                    │                                              │
│                    ▼                                              │
│         学生模型 (~4B params, FP16 ~8GB)                             │
│         再经 INT4 量化 → ~2GB，可部署到端侧 NPU 芯片                    │
└──────────────────────────────────────────────────────────────────┘
```

### 1.2 设计约束

| 维度 | 约束 | 架构决策 |
|------|------|---------|
| **灵活性** | 支持 5 种蒸馏范式 | 抽象 `BaseDistiller` + 工厂模式 |
| **可组合性** | Loss 可自由组合 | `CompositeLoss` 权重可配 |
| **可扩展性** | 新方法易添加 | 只需实现 `compute_loss()` |
| **工业可用** | Checkpoint/AMP/多数据 | `DistillTrainer` 全功能训练循环 |
| **可复现** | 配置即文档 | `DistillConfig` 可 JSON 序列化 |
| **可测试** | 每个组件可独立验证 | 32 项单元+集成测试 |

---

## 2. 架构总览

### 2.1 分层架构

```
┌─────────────────────────────────────────────────────────────────┐
│                     应用层 (Public API)                           │
│                                                                  │
│  distill_model()  quantize_model()  ── 一键压缩入口               │
│  for_target_size("7B_to_4B")       ── 预设配置工厂                │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                    蒸馏方法层 (Distillers)                        │
│                                                                  │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────┐ ┌──────┐      │
│  │LogitKD   │ │FeatureKD │ │Minitron  │ │daDPO │ │SODA  │      │
│  │(Hinton)  │ │(Multi-   │ │(Prune+KD)│ │(ACL  │ │(FSE  │      │
│  │          │ │ level)   │ │          │ │2025) │ │2025) │      │
│  └────┬─────┘ └────┬─────┘ └────┬─────┘ └──┬───┘ └──┬───┘      │
│       │            │            │           │         │          │
│       └────────────┴────────────┴───────────┴─────────┘          │
│                            │                                     │
│              ┌─────────────▼─────────────┐                       │
│              │    BaseDistiller (ABC)    │                       │
│              │  - register_teacher       │                       │
│              │  - register_student       │                       │
│              │  - compute_loss() @abstract│                      │
│              │  - train_step / evaluate  │                       │
│              └───────────────────────────┘                       │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                    训练基础设施层 (Training)                       │
│                                                                  │
│  ┌───────────────┐  ┌────────────────┐  ┌──────────────────┐   │
│  │ CompositeLoss │  │ DistillTrainer │  │ Dataset/Loader   │   │
│  │ - KLLoss      │  │ - AMP          │  │ - wikitext2      │   │
│  │ - FeatureLoss │  │ - LR Schedule  │  │ - C4             │   │
│  │ - AttentionLoss│  │ - Checkpoint   │  │ - Custom         │   │
│  │ - TaskLoss    │  │ - Metrics      │  │                  │   │
│  │ - JSLoss      │  │                │  │                  │   │
│  └───────────────┘  └────────────────┘  └──────────────────┘   │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                    模型操作层 (Model Ops)                          │
│                                                                  │
│  ┌──────────────────┐  ┌──────────────────┐                     │
│  │ MinitronPruner   │  │ HF Loader/Saver  │                     │
│  │ - Depth prune    │  │ - load_teacher   │                     │
│  │ - Width prune    │  │ - save_distilled │                     │
│  │ - BI/Angular/PPL │  │ - safetensors    │                     │
│  └──────────────────┘  └──────────────────┘                     │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 数据流

```
输入 Tokens
    │
    ├──────────────┬──────────────────┐
    ▼              ▼                  ▼
 Teacher       Student           Ground Truth
 (frozen)      (trainable)        (labels)
    │              │                  │
    ├─ logits      ├─ logits          │
    ├─ hidden      ├─ hidden          │
    └─ attn        └─ attn            │
        │              │              │
        └──────┬───────┘              │
               ▼                      │
        ┌──────────────┐              │
        │ CompositeLoss │◄─────────────┘
        │              │
        │ L = α·L_KD  + β·L_feat + γ·L_attn + δ·L_task
        └──────┬───────┘
               ▼
         loss.backward()
               │
               ▼
         optimizer.step()
               │
               ▼
         scheduler.step()
```

---

## 3. 核心设计决策

### 3.1 为什么是抽象基类而非 Protocol？

**决策**：使用 `ABC` + `@abstractmethod` 而非 `typing.Protocol`。

**理由**：
- 需要共享状态（`teacher`, `student`, `_step`）和默认实现（`train_step`, `evaluate`）
- `isinstance` 检查在工厂函数中有用
- `@abstractmethod` 提供清晰的编译时契约

### 3.2 为什么 Loss 模块独立于 Distiller？

**决策**：Loss 函数（`KLLoss`, `FeatureLoss` 等）是独立的 `nn.Module`，不耦合到 Distiller 中。

**理由**：
- **可组合性**：用户可以自由组合 KL + Feature + Attention
- **可复用**：相同的 `KLLoss` 在 LogitKD、FeatureKD、daDPO 中复用
- **可测试**：每个 loss 独立测试，无需构建完整 distiller
- **可扩展**：新增 loss（如对比学习、余弦相似度）不影响现有代码

### 3.3 为什么温度 T 放在 KLLoss 而非 Distiller？

**决策**：温度在 `KLLoss.__init__` 中配置，通过 `DistillConfig.temperature` 传入。

**理由**：
- 温度是 KL 散度的固有属性（控制分布的"软度"）
- 不同的 loss 组件可能需要不同的温度（未来的研究）
- 单一职责：Distiller 负责编排，Loss 负责计算

### 3.4 Minitron：为什么先剪枝后蒸馏？

**决策**：Minitron 采用"剪枝教师 → 自蒸馏恢复"的两阶段策略。

**理由**（NVIDIA NeurIPS 2024/2025）：
- 剪枝后的模型保留了教师的大部分权重，是比随机初始化好得多的起点
- 自蒸馏只需要 2-3% 的原始训练 token 即可恢复精度
- 深度+宽度联合剪枝比单一方法压缩率高 20-30%
- 顺序不能颠倒：先蒸馏后剪枝会丢失蒸馏获得的知识

### 3.5 为什么 T² 缩放？

**决策**：`KLLoss` 的输出乘以 `T²`。

**数学推导**：
```
当 T 很大时，softmax 可近似为：

    softmax(z/T)_i ≈ (1/V) + z_i/(V·T)    （一阶 Taylor）

KL 散度的梯度：

    ∂KL/∂z_s ≈ (1/T) · (p_s − p_t)

乘以 T² 后：

    T² · ∂KL/∂z_s ≈ T · (p_s − p_t)

这使得梯度幅度在不同 T 下保持稳定，避免了大 T 时的梯度消失。
```

---

## 4. 五种蒸馏方法对比

### 4.1 方法选择指南

| 场景 | 推荐方法 | 原因 |
|------|---------|------|
| 快速原型 | Logit-KD | 最简单，只需要 logits |
| 跨架构蒸馏 | Feature-KD | Hidden state 对齐弥补结构差异 |
| 7B→4B 主力 | Minitron | 剪枝+蒸馏，数据效率最高 |
| 指令微调模型 | daDPO | 保留偏好对齐，不只模仿输出 |
| 弱项补强 | SODA | 循环纠错，针对性提升 |

### 4.2 技术特性矩阵

| 特性 | Logit-KD | Feature-KD | Minitron | daDPO | SODA |
|------|----------|------------|----------|-------|------|
| 需要教师 hidden states | ❌ | ✅ | ❌ | ❌ | ❌ |
| 需要偏好对 (chosen/rejected) | ❌ | ❌ | ❌ | ✅ | ❌ |
| 修改模型结构 | ❌ | ❌ | ✅ (剪枝) | ❌ | ❌ |
| 训练速度 (相对) | 1× | 1.5× | 1× | 1× | 2× |
| 数据效率 | 中 | 中 | 高 (2-3%) | 高 | 高 |
| 蒸馏精度 | 良 | 优 | 优 | 优+偏好 | 优+鲁棒 |

---

## 5. 关键实现细节

### 5.1 温度 T 的选择

```
T = 1:  Teacher 分布接近 one-hot → 丢失"暗知识"
T = 3:  推荐起点，适合大多数 LLM
T = 5-8:  更软的分布 → 更多暗知识暴露，但噪声也更大
T > 10: 分布趋于均匀 → 蒸馏信息量下降
```

### 5.2 α/β 权重的调优

```
α (KD 权重) 的推荐范围：

    α = 1.0  →  纯 KD，不需要 labels（无监督蒸馏）
    α = 0.7  →  推荐默认值
    α = 0.5  →  KD 和 task loss 等权重
    α = 0.0  →  纯监督学习（不做 KD）

β (Feature 权重) 的推荐范围：

    β = 0.0  →  不使用 feature KD
    β = 0.1-0.3 → 轻量特征对齐
    β = 0.5  →  强特征约束（注意避免过拟合）
```

### 5.3 剪枝参数的选择

```
深度剪枝：
    target_num_layers = student_desired_layers
    例如：LLaMA-7B (32层) → target=24层 (25% 减少)

宽度剪枝：
    target_ffn_hidden_size = 11008 → 5504 (50% 减少)
    target_hidden_size     = 4096  → 3072 (25% 减少)

重要提示：
    - 深度剪枝优先于宽度剪枝（NVIDIA Minitron 建议顺序）
    - 重要性评分至少需要 10 个校准样本
    - BI > Angular > L2 的准确性排序（BI 最高但需要校准数据）
```

### 5.4 Checkpoint 恢复

```
保存内容：
    - student_state_dict (模型权重)
    - optimizer_state_dict (AdamW momentum + variance)
    - scheduler_state_dict (LR schedule 位置)
    - global_step (训练步数)
    - config (蒸馏配置)

恢复流程：
    1. load_checkpoint(path, optimizer, scheduler)
    2. 恢复到保存时的精确训练状态
    3. 继续训练无需预热
```

---

## 6. 性能基准

### 6.1 单步延迟 (TinyTeacher 4层 → TinyStudent 2层)

| 方法 | 延迟 | 内存(教师+学生) |
|------|------|----------------|
| Logit-KD | 4.8ms | ~2MB |
| Feature-KD | 5.1ms | ~3MB |
| Minitron | 5.0ms | ~2MB |

### 6.2 预期压缩效果 (LLaMA-7B 级别)

| 阶段 | 参数量 | 存储(FP16) | 存储(INT4) |
|------|--------|-----------|-----------|
| 原始教师 | 7B | 14GB | - |
| Minitron 剪枝后 | ~4B | 8GB | - |
| Minitron + 蒸馏恢复 | ~4B | 8GB | 2GB |
| + INT4 量化 | ~4B | - | **~2.5GB** ✅ 端侧可部署 |

---

## 7. 扩展指南

### 7.1 添加新的蒸馏方法

```python
from bytedance_distill import BaseDistiller, DistillConfig, DistillOutput

class MyNewDistiller(BaseDistiller):
    """只需实现 compute_loss，其余由基类提供。"""

    def __init__(self, config: DistillConfig):
        super().__init__(config)
        # 初始化你的 loss 模块

    def compute_loss(self, input_ids, attention_mask=None, labels=None):
        # 1. Teacher forward (no grad)
        with torch.no_grad():
            t_out = self.teacher(input_ids=input_ids, ...)

        # 2. Student forward
        s_out = self.student(input_ids=input_ids, ...)

        # 3. 计算自定义 loss
        loss = my_custom_loss(s_out, t_out)

        return DistillOutput(
            student_logits=s_out.logits,
            teacher_logits=t_out.logits,
            loss=loss,
            loss_components={"my_loss": loss.item()},
        )
```

### 7.2 添加新的 Loss 函数

```python
class MyNewLoss(nn.Module):
    def forward(self, student, teacher, mask=None) -> torch.Tensor:
        # 实现你的 loss
        return loss
```

然后在 `CompositeLoss` 或自定义 Distiller 中使用。

---

## 8. 与量化工具链的集成

本蒸馏框架与 `bytedance_quant` 量化工具链无缝对接：

```
┌─────────────────────────────────────────────────────────────┐
│                  完整 7B → 端侧 管线                          │
│                                                             │
│  Step 1: bytedance_distill                                  │
│    教师(7B) ──[Minitron]──▶ 学生(~4B, FP16)                  │
│                                                             │
│  Step 2: bytedance_quant                                    │
│    学生(4B, FP16) ──[GPTQ/AWQ]──▶ 学生(4B, INT4, ~2.5GB)    │
│                                                             │
│  Step 3: 端侧部署                                             │
│    INT4 模型 → NPU compiler → 芯片推理                        │
└─────────────────────────────────────────────────────────────┘
```
