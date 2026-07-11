# AI技术知识体系
数据-->训练-->压缩-->部署-->推理（压缩处于训练之后部署之前，我觉得既可以放在训练阶段，也可以放在部署阶段）
AI infra： 数据工程，训练加速，模型压缩，模型部署，推理加速


# 端侧大模型部署技术栈调研报告

## —— 面向7B→4B参数压缩与专用芯片部署的前沿技术综述

---

> **背景**：端侧AI模型参数量约7B，需部署到仅支持约4B参数量的端侧专用芯片上。本报告围绕模型压缩、端侧部署、推理加速三大核心技术栈，系统梳理2025-2026年行业前沿技术方案，兼顾广度覆盖与深度剖析。

---

## 目录

1. [问题定义与技术全景](#1-问题定义与技术全景)
2. [模型压缩技术](#2-模型压缩技术)
   - 2.1 量化 (Quantization)
   - 2.2 剪枝 (Pruning)
   - 2.3 知识蒸馏 (Knowledge Distillation)
   - 2.4 低秩分解 (Low-Rank Factorization)
   - 2.5 混合压缩策略 (Hybrid Compression)
3. [推理加速技术](#3-推理加速技术)
   - 3.1 投机解码 (Speculative Decoding)
   - 3.2 KV缓存优化
   - 3.3 注意力机制优化
   - 3.4 算子融合与图优化
   - 3.5 批处理与调度优化
4. [端侧部署框架与工具链](#4-端侧部署框架与工具链)
5. [端侧AI芯片平台](#5-端侧ai芯片平台)
6. [端到端部署方案与最佳实践](#6-端到端部署方案与最佳实践)
7. [未来展望与挑战](#7-未来展望与挑战)
8. [参考文献](#8-参考文献)

---

## 1. 问题定义与技术全景

### 1.1 核心约束

| 维度 | 约束条件 | 技术含义 |
|------|---------|---------|
| **模型规模** | 7B 参数 → 4B 芯片容量 | 需压缩约 40-50% 参数/存储 |
| **硬件平台** | 端侧专用芯片（NPU/DSP） | 算子支持受限，需针对性适配 |
| **推理延迟** | 实时交互要求 | 首Token延迟 + 生成速度双重约束 |
| **功耗** | 电池/散热限制 | 能效比是核心优化目标 |
| **精度保持** | 业务可用性要求 | 压缩后精度损失需控制在可接受范围 |

### 1.2 技术全景图

```
┌─────────────────────────────────────────────────────────────────────┐
│                        端侧大模型部署技术栈                            │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐              │
│  │  模型压缩     │  │  推理加速     │  │  端侧部署     │              │
│  │  (Model      │  │  (Inference  │  │  (Edge       │              │
│  │  Compression)│  │  Accel.)     │  │  Deployment) │              │
│  ├──────────────┤  ├──────────────┤  ├──────────────┤              │
│  │ • 量化       │  │ • 投机解码    │  │ • 推理引擎    │              │
│  │ • 剪枝       │  │ • KV缓存优化  │  │ • 芯片适配    │              │
│  │ • 知识蒸馏    │  │ • 注意力优化  │  │ • 模型格式    │              │
│  │ • 低秩分解    │  │ • 算子融合    │  │ • 编译优化    │              │
│  │ • 混合策略    │  │ • 批处理调度  │  │ • 端云协同    │              │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘              │
│         │                 │                 │                       │
│         └─────────────────┼─────────────────┘                       │
│                           ▼                                         │
│              ┌─────────────────────────┐                            │
│              │     端侧专用AI芯片        │                            │
│              │  (NPU / CIM / DSP+DSA)  │                            │
│              └─────────────────────────┘                            │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 2. 模型压缩技术

模型压缩是解决 7B→4B 参数差距的首要环节。2025-2026年的主流策略不再是单一技术，而是**复合压缩管线**：剪枝 → 恢复训练（蒸馏）→ 量化 → 部署。

### 2.1 量化 (Quantization)

量化通过降低数值精度来减少模型存储和计算开销，是端侧部署的**必选项**。

#### 2.1.1 量化精度与存储对照

| 精度格式 | 每参数位数 | 7B模型存储 | 理论加速比 | 典型方案 |
|---------|-----------|-----------|-----------|---------|
| FP32 | 32 bit | ~28 GB | 1× (基线) | — |
| FP16/BF16 | 16 bit | ~14 GB | 2× | 标准推理 |
| INT8 | 8 bit | ~7 GB | 4× | SmoothQuant, LLM.int8() |
| INT4 | 4 bit | ~3.5 GB | 8× | GPTQ, AWQ |
| FP8 | 8 bit | ~7 GB | 2× | NVIDIA ModelOpt |
| 混合精度 | 混合 | ~4-6 GB | 3-5× | 选择性量化 |

#### 2.1.2 后训练量化 (PTQ) —— 主流方案

**GPTQ (2023, 持续演进)**
- 基于最优脑外科(OBS)的逐层量化方法
- 7B模型INT4量化后存储约3.5-4GB，适用于4GB显存设备
- 针对长上下文任务有较好精度保持

**AWQ (Activation-aware Weight Quantization)**
- 核心发现：仅约1%的显著权重通道对模型性能至关重要
- 通过分析激活值分布识别关键权重通道，对其保护性量化
- 在长上下文推理场景下精度优于GPTQ
- 已成为vLLM等框架的默认量化方案

**SmoothQuant**
- 将量化难度从激活值转移到权重：通过数学等价的平滑因子迁移量化误差
- 支持W8A8（权重INT8、激活INT8），推理加速显著
- 适用于LLaMA、OPT、BLOOM等主流架构

**LLM.int8()**
- 混合精度分解：对异常值特征维度使用FP16，其余使用INT8
- 零精度损失的INT8推理方案
- 内存占用约为FP16的75%

#### 2.1.3 量化感知训练 (QAT)

对于极低比特（<4-bit）场景，PTQ精度损失较大，QAT通过训练中模拟量化效应来保持精度：

- **QLoRA**：在4-bit量化基座上通过LoRA低秩适配器进行微调，内存占用极小
- **LLM-QAT**：使用原始模型作为教师，在量化训练中保留输出分布
- 代价是额外的训练计算资源，适用于有微调条件的场景

#### 2.1.4 前沿量化方向

| 方向 | 代表工作 | 要点 |
|------|---------|------|
| **2-bit量化** | KIVI, QuIP# | 非对称量化+通道分组，接近4-bit精度 |
| **FP8量化** | NVIDIA ModelOpt | 原生硬件支持，1.8×延迟/吞吐改善 |
| **KV缓存量化** | KVQuant, Lynx | 支持百万级上下文长度 |
| **选择性量化** | NVIDIA方案 | 自注意力和Mamba层保持BF16，其余FP8——100%中位精度恢复 |
| **1.58-bit / 三元量化** | BitNet b1.58 | {-1, 0, +1}值+缩放因子，极端压缩前沿 |

> **实践洞察**：ICML 2025 ACBench研究表明，4-bit量化在困惑度(PPL)上仅下降1-3%，但在真实应用场景（工具调用、长上下文推理）中准确率可能下降10-15%。**不能仅依赖PPL评估量化效果**，需结合实际业务场景进行端到端评测。

---

### 2.2 剪枝 (Pruning)

剪枝通过移除冗余参数直接缩减模型规模，分为非结构化剪枝（权重级别）和结构化剪枝（层级/头级）两大类。

#### 2.2.1 结构化剪枝 —— 端侧部署主流

结构化剪枝移除整个神经元、注意力头或Transformer层，生成稠密规整的子网络，**无需专用稀疏硬件即可获得实际加速**，是端侧部署的首选方案。

**深度剪枝 (Depth Pruning) —— 移除层**

| 方案 | 技术路线 | 代表成果 |
|------|---------|---------|
| **ShortGPT** | 基于Block Influence (BI) 评分移除低重要性层 | 仅需5%原始数据即可恢复95%+性能 |
| **LLaVA-Pruner** | 结合隐藏状态蒸馏的层级剪枝 | 在3B-7B VLM上有效 |
| **CoMe (NeurIPS 2025)** | 层级拼接融合+分层蒸馏 | 剪枝30%参数，保留83%平均准确率 |

**宽度剪枝 (Width Pruning) —— 压缩维度**

| 方案 | 技术路线 | 代表成果 |
|------|---------|---------|
| **LLM-Pruner** | 剪枝注意力头+MLP中间通道 | 在低资源场景下**优于**深度剪枝 |
| **NVIDIA Minitron** | 宽度+深度联合剪枝+KD恢复 | 8B→4B，2×加速，SOTA精度 |
| **Wanda** | 权重×激活值作为重要性度量 | 无需训练数据，免校准 |

**CoMe核心创新**：
- 提出通道敏感度度量（结合激活强度和权重范数）实现细粒度通道选择
- 使用**拼接融合**（非传统线性加权）合并相邻层，精确度提升>2%
- 分层蒸馏协议进行剪枝后恢复

#### 2.2.2 非结构化剪枝

- 移除单个权重连接，可达到90%+稀疏率
- 缺点是生成不规则稀疏模式，需专用稀疏硬件（如NVIDIA A100的2:4稀疏）才能加速
- **SparseGPT**：将GPTQ的量化框架推广至剪枝，单次前向即可实现50-60%稀疏率
- **Wanda**：基于权重幅值×输入激活范数的免校准剪枝

#### 2.2.3 剪枝恢复策略

剪枝后模型需通过微调恢复精度，2025-2026年最佳实践：

| 恢复方式 | 数据需求 | 效果 |
|---------|---------|------|
| **自蒸馏（KL散度）** | 无标注数据 | IEEE 2025研究：匹配甚至超越SFT |
| **隐藏状态蒸馏** | 少量数据 | IJCV 2026：各剪枝级别下的最优恢复 |
| **监督微调 (SFT)** | 标注数据 | 经典方案，数据成本高 |
| **仅5%数据恢复** | 极少数据 | 多次验证：5%数据→95%+性能保持 |

> **关键洞察**：IEEE 2025研究表明，在OLMo2-7B-SFT上，使用教师模型logits的自蒸馏（KL散度）可以达到甚至超越监督微调的恢复效果，且**无需标注数据**。这对于端侧离线部署场景尤为重要。

---

### 2.3 知识蒸馏 (Knowledge Distillation)

知识蒸馏使用大型教师模型指导小型学生模型的训练，可独立使用，也可与剪枝协同作为恢复机制。

#### 2.3.1 蒸馏范式分类

| 范式 | 技术路线 | 代表工作 | 关键特点 |
|------|---------|---------|---------|
| **Logit级蒸馏** | 最小化学生-教师输出分布KL散度 | Minitron-SSM | 最常用，简洁有效 |
| **特征级蒸馏** | 对齐中间层隐藏状态/注意力图 | LLaVA-Pruner | 传递更丰富知识 |
| **分布感知蒸馏** | 利用教师完整概率分布 | daDPO (ACL 2025) | 指令跟随/对话任务更强 |
| **自蒸馏** | 教师=原始模型，学生=剪枝版 | IEEE 2025方案 | 无需额外教师模型 |
| **分层蒸馏** | 多级特征对齐+剪枝先验 | CoMe (NeurIPS 2025) | 高效知识传递 |
| **自步蒸馏** | 循环递进：纠错→反馈→更新 | SODA (FSE 2025) | 针对性补强学生弱点 |

#### 2.3.2 NVIDIA Minitron系列 —— 7B→4B的标杆方案

**Minitron-SSM (NeurIPS 2025)** 代表了当前SOTA水平：

- **压缩目标**：Nemotron-H 8B → 4B
- **核心技术**：针对Mamba2层设计的组感知SSM剪枝 + Logit级KD
- **训练效率**：仅需从头训练2-3%的Token量即可恢复精度
- **推理性能**：模型体积减半，推理速度2×提升
- **适用架构**：混合Mamba-Transformer模型

**NVIDIA TensorRT Model Optimizer 生产管线**：

```bash
# 深度剪枝：36层 → 24层 (8B → ~6B)
torchrun --nproc_per_node 2 gpt_prune.py \
  --restore_path Qwen3-8B \
  --target_num_layers 24

# 宽度剪枝：压缩FFN和Embedding维度
torchrun --nproc_per_node 2 gpt_prune.py \
  --restore_path Qwen3-8B \
  --target_ffn_hidden_size 9216 \
  --target_hidden_size 3584

# 蒸馏恢复训练
torchrun --nproc_per_node 8 gpt_train.py \
  --model_path pruned-model \
  --teacher_path original-teacher \
  --max_steps 40 --lr 1e-4
```

**效果**：6B剪枝+蒸馏模型相比同级别4B原生模型**吞吐提升30%，MMLU高出2.5分**。

#### 2.3.3 蒸馏的关键发现

- **教师性能≠学生效果**（ACL 2025 Findings）：教师模型的原始性能对学生的影响远小于教师的任务专业度
- **KD提升小型模型更显著**：0.5B模型KD可提升10%，7B模型KD提升仅~1.3%（边际递减）
- **准确率≠推理保真度**：KD提升了准确率，但不一定能保留教师的结构化推理过程
- **daDPO突破**：20%剪枝的Vicuna1.5-7B仅下降7.3%偏好率；Qwen2.5-1.5B甚至有时**以14%胜率超越7B教师**

---

### 2.4 低秩分解 (Low-Rank Factorization)

低秩分解通过矩阵分解将大权重矩阵表示为两个或多个小矩阵的乘积，降低参数量和计算量。

#### 2.4.1 核心技术

| 技术 | 原理 | 适用场景 |
|------|------|---------|
| **SVD分解** | 权重矩阵$W = U\Sigma V^T$，保留前k个奇异值 | MLP层、Attention投影层 |
| **张量分解** | Tucker/CP分解高维张量 | 适合更高阶参数结构 |
| **LoRA** | 冻结原始权重，添加低秩旁路$W + BA$ | 参数高效微调，非直接压缩 |

#### 2.4.2 有效秩低秩近似 (IEEE 2025)

基于信息论有效秩的训练免调优方案：

- 使用**白化域分解**确定每层最优秩，LLaMA-2-7B上PPL 8.02 vs 直接分解8.38
- **层间异质性发现**：Gate/Up投影更易被低秩近似；Down投影更敏感
- 可作为**统一接口**：低秩分解后为后续量化、剪枝、蒸馏提供"干净"起点

#### 2.4.3 LoRA与压缩的协同

LoRA不仅用于微调，也在压缩管线中发挥作用：
- **QLoRA**：4-bit基座+低秩适配器，用于压缩后领域适应
- **Delta-LoRA**：同时更新权重矩阵和低秩矩阵
- 剪枝后使用LoRA进行轻量恢复训练，大幅减少微调开销

---

### 2.5 混合压缩策略 (Hybrid Compression)

**2025-2026年的核心趋势是复合压缩管线**：

```
┌──────────────────────────────────────────────────────────────┐
│              推荐混合压缩管线 (7B → ~4B)                        │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  Step 1           Step 2           Step 3          Step 4   │
│  ┌──────┐        ┌──────┐         ┌──────┐        ┌──────┐  │
│  │结构化  │  ──▶  │蒸馏恢复│  ──▶   │ 量化  │  ──▶  │硬件适配│  │
│  │剪枝   │        │训练   │         │      │        │      │  │
│  └──────┘        └──────┘         └──────┘        └──────┘  │
│                                                              │
│  深度/宽度剪枝     Logit+特征蒸馏   INT4/AWQ/GPTQ    NPU编译   │
│  移除30-50%参数    仅需原Token2-3%   存储降至~3.5GB   算子映射  │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

**已验证的有效组合**：

| 组合方案 | 效果 | 来源 |
|---------|------|------|
| 剪枝 → 隐藏状态蒸馏 → 4/8-bit量化 | 最优恢复+最小存储 | IJCV 2026 |
| 剪枝 → QLoRA → 知识蒸馏 | 50%参数减少，97-100%质量保持 | IWSLT 2025 |
| 有效秩SVD → 量化 → 剪枝 → 蒸馏 | 统一多技术接口 | IEEE 2025 |
| 剪枝 → Logit蒸馏 (Minitron) | SOTA，仅需2-3%训练Token | NeurIPS 2025 |

> **核心原则**：单一压缩技术通常不足以弥补7B→4B的差距。多技术协同可产生**叠加增益**——剪枝减少参数量，蒸馏恢复精度，量化降低存储和计算，三者互补。

---

## 3. 推理加速技术

推理加速关注模型压缩之后的运行时优化，在**不改变模型结构**的前提下提升推理速度和吞吐。

### 3.1 投机解码 (Speculative Decoding)

投机解码是2025-2026年最活跃的推理加速研究方向之一，核心思想是**用小模型快速生成候选序列，大模型并行验证**。

#### 3.1.1 基本原理

```
传统自回归解码：         大模型逐个生成Token（慢）
                         T0 → T1 → T2 → T3 → ...

投机解码：              小模型(草稿)快速生成K个候选Token
                         T0 → [T1',T2',T3',T4'] (并行)
                                          ↓
                         大模型(目标)  单次前向验证所有候选
                                          ↓
                         接受正确Token → 拒绝第一个错误Token及之后
```

#### 3.1.2 2025-2026年前沿方案

| 方案 | 创新点 | 性能提升 |
|------|--------|---------|
| **Nightjar (2026)** | 上下文多臂赌博机动态调整投机长度；高负载时主动关闭投机并卸载草稿模型 | 吞吐+14.76%，延迟-20.18% |
| **VSD (ICLR 2026)** | 变分目标：直接优化序列级接受率而非Token级似然 | 接受率+4-8个百分点 |
| **Dustin (ICML 2026)** | 草稿增强稀疏验证：用草稿前瞻信号+目标模型历史注意力识别关键Token | 72B上解码加速9.17× |
| **SSV (2026)** | 稀疏投机验证：解决动态稀疏注意力与投机验证的结构不匹配 | H100上吞吐最高3.49× |
| **PEARL** | 预验证+后验证并行架构：预验证过滤明显错误候选 | 长序列接受率78-80% |
| **AASD** | 多模态投机解码：KV投影器压缩多模态缓存+注意力对齐 | 推理加速最高2×无精度损失 |

#### 3.1.3 端侧适配考量

投机解码在端侧面临特殊挑战：
- **草稿模型存储开销**：额外存储一个小模型（通常0.1-0.5B），在存储紧张的端侧芯片上需权衡
- **Nightjar的自适应策略**对端侧尤为关键——低负载时启用投机，高负载时卸载草稿模型释放内存
- **自投机解码**：用量化版本（如4-bit）作为草稿模型，复用同一套权重，零额外存储（QuantSpec）

---

### 3.2 KV缓存优化

KV缓存是自回归推理中用于存储历史Key/Value状态的机制，其内存占用随序列长度线性增长，是长上下文推理的**首要瓶颈**。

#### 3.2.1 KV缓存量化

| 方案 | 精度 | 关键技术 | 效果 |
|------|------|---------|------|
| **KIVI** | 2-bit | Key按通道量化，Value按Token量化；免调优非对称量化 | 单A100支持1M上下文 |
| **KVQuant** | <4-bit | 每通道非均匀量化+敏感度感知 | 支持10M+上下文 |
| **QuantSpec** | 4-bit | 分级量化：不同注意力层采用不同精度 | 70B缓存减少60%，接受率76% |
| **Lynx (2026.07)** | 混合 | 渐进式投机传输：优先传输高位Anchor流即开始解码 | TTFT为激进4-bit水平+BF16精度 |

#### 3.2.2 KV缓存管理

| 技术 | 原理 | 代表实现 |
|------|------|---------|
| **PagedAttention** | 将KV缓存按页管理（类OS虚拟内存），减少碎片，提升吞吐 | vLLM |
| **缓存驱逐策略** | 根据注意力分数/频率选择性保留或丢弃KV条目 | StreamingLLM, H2O |
| **跨请求缓存复用** | 多轮对话/多请求共享公共前缀的KV缓存 | SGLang, RelayCaching |
| **RelayCaching** | 协作LLM管道中上下游Agent间传递KV缓存 | 多轮对话重用率>88%，TTFT降低4.7× |

#### 3.2.3 架构级KV优化

- **Multi-Query Attention (MQA)**：所有注意力头共享一组KV，KV缓存减至原来的1/h（h为头数）
- **Grouped-Query Attention (GQA)**：MQA和MHA的折中——分组共享KV，兼顾效率和精度（LLaMA2/3、Mistral等主流架构已采用）
- **Multi-Head Latent Attention (MLA)**：DeepSeek-V2/V3提出的低秩KV压缩，将KV缓存压缩到潜在空间

---

### 3.3 注意力机制优化

注意力计算是Transformer的$O(n^2)$瓶颈，多项技术致力于降低其复杂度。

| 技术 | 核心思想 | 效果 |
|------|---------|------|
| **FlashAttention-2/3** | IO感知的精确注意力：分块计算减少HBM读写 | 2-3×加速，显存显著降低 |
| **FlashAttention-4** | 国内NPU厂商积极适配中 | 针对专用硬件的进一步优化 |
| **Ring Attention** | 序列维度分布式注意力 | 支持超长序列跨设备 |
| **Sparse Attention** | 仅计算部分Token间注意力 | 线性或接近线性复杂度 |
| **NSA (DeepSeek)** | 原生稀疏注意力：动态选择关键Token | 训练加速+推理高效 |
| **Sliding Window** | 固定窗口注意力+少数全局Token | Mistral等架构采用 |

**端侧关键**：FlashAttention系列在NPU上的落地是关键优化方向。国科微、安谋科技等国内厂商正在探索在NPU增强型脉动阵列上高效实现FlashAttention。

---

### 3.4 算子融合与图优化

推理引擎通过**计算图优化**消除冗余操作和内存访问：

| 优化类型 | 操作 | 收益 |
|---------|------|------|
| **算子融合** | LayerNorm+Attention、残差连接+激活函数融合 | 减少Kernel启动+内存读写 |
| **内存规划** | 预分配+内存复用，避免动态分配 | 降低峰值内存 |
| **常量折叠** | 编译期计算固定表达式 | 减少运行时计算 |
| **并行化** | Tensor并行+Pipeline并行 | 多核算力利用 |

**主流引擎实现**：
- **TensorRT-LLM**：提供最激进的融合策略，Graph Optimization → Kernel Auto-Tuning
- **ONNX Runtime**：通用图优化+Execution Provider机制适配不同硬件后端
- **llama.cpp**：CPU友好的手工优化算子，GGUF格式+内存映射

---

### 3.5 批处理与调度优化

| 技术 | 原理 | 代表实现 |
|------|------|---------|
| **Continuous Batching** | 动态增删批处理中的请求，不等整个批次完成 | vLLM, TensorRT-LLM |
| **Iteration-Level Scheduling** | 以迭代而非请求为调度粒度 | Orca |
| **Chunked Prefill** | 将长Prefill拆分为多个Chunk，与Decode混合调度 | SARATHI, vLLM |
| **Disaggregated Prefill/Decode** | Prefill和Decode分节点部署 | Splitwise, DistServe |

> **端侧注意**：单用户场景下批处理优化收益有限。端侧更关注**单请求延迟优化**（TTFT + TPOT）而非吞吐。

---

## 4. 端侧部署框架与工具链

### 4.1 主流推理引擎对比

| 引擎 | 定位 | 优势 | 端侧适用性 | 代表硬件后端 |
|------|------|------|-----------|-------------|
| **TensorRT-LLM** | NVIDIA GPU/NPU优化推理 | 极致算子融合，FP8/INT4量化 | ★★★★ Jetson系列 | NVIDIA GPU, Jetson Thor |
| **ONNX Runtime** | 跨平台通用推理 | 硬件抽象层，多EP支持 | ★★★★★ 最广泛 | CPU, GPU, NPU, QNN, OpenVINO |
| **llama.cpp** | CPU推理极致优化 | GGUF格式，内存映射，量化丰富 | ★★★★ CPU/NPU | ARM/x86 CPU, Apple Silicon |
| **OpenVINO** | Intel硬件优化推理 | Intel CPU/GPU/NPU深度优化 | ★★★ Intel平台 | Intel Core Ultra, Arc GPU |
| **MediaPipe / LiteRT** | Google移动端推理 | TF Lite演进，Android/iOS原生 | ★★★★ Android | Android NN API, Google Edge TPU |
| **MNN / ncnn / TNN** | 国内移动端推理 | 轻量级，ARM优化好 | ★★★★★ 手机NPU | 高通/联发科/麒麟NPU |
| **ExecuTorch** | PyTorch移动端推理 | PyTorch原生导出，委托机制 | ★★★★ 移动+嵌入式 | XNNPACK, Core ML, QNN |

### 4.2 模型格式与转换管线

```
PyTorch/HuggingFace 原始模型
        │
        ▼
┌──────────────────────────────────┐
│  导出格式选择                      │
│  • ONNX (最通用)                  │
│  • TorchScript (PyTorch生态)      │
│  • GGUF (llama.cpp生态)           │
│  • MLIR/StableHLO (编译器生态)     │
└──────────────┬───────────────────┘
               │
               ▼
┌──────────────────────────────────┐
│  量化与优化                        │
│  • 引擎内置量化 (TRT/OV/QNN)       │
│  • 独立量化工具 (GPTQ/AWQ/llama)  │
│  • 算子融合 + 常量折叠              │
└──────────────┬───────────────────┘
               │
               ▼
┌──────────────────────────────────┐
│  硬件后端编译                      │
│  • NPU SDK编译 (RKNN/高通QNN等)   │
│  • 算子映射 + 内存分配              │
│  • 硬件感知Auto-Tuning            │
└──────────────┬───────────────────┘
               │
               ▼
         端侧芯片推理
```

### 4.3 关键工具链

| 环节 | 工具 | 说明 |
|------|------|------|
| **压缩** | NVIDIA ModelOpt, Intel Neural Compressor, SparseML | 统一压缩工具 |
| **转换** | ONNX, Core ML Tools, ExecuTorch | 跨框架模型转换 |
| **量化** | GPTQ, AutoGPTQ, AutoAWQ, bitsandbytes, llama.cpp quantize | 格式特定量化 |
| **编译** | TVM (Apache), IREE, MLIR | 编译器级优化 |
| **部署** | Triton Inference Server, BentoML, Ollama | 服务化部署 |
| **基准测试** | MLPerf Inference, llama.cpp benchmark | 标准化性能评估 |

---

## 5. 端侧AI芯片平台

### 5.1 国际主流平台

| 芯片平台 | 算力 | 适用模型规模 | 关键特性 |
|---------|------|-------------|---------|
| **NVIDIA Jetson Orin Nano 8GB** | ~40 TOPS (INT8) | INT4量化后≤10B | Nemotron 3 Nano 4B @ Q4_K_M：18 tok/s；内存优化后可运行10B模型 |
| **NVIDIA Jetson Thor** | ~100+ TOPS | FP8量化4B-8B | Nemotron Edge 4B v2.1 + vLLM；视觉Agent场景专用 |
| **AMD Ryzen AI (NPU+iGPU)** | NPU ~50 TOPS | 4B级 | NPU处理Prefill + iGPU处理Decode混合执行；Qwen3-4B优化 |
| **Qualcomm SA8255P** | — | 3B-4B级 | 骁龙平台NPU，广和通已完成Qwen3.5适配 |
| **Apple Neural Engine** | ~35 TOPS | 3B-4B级 | Core ML + ANE，iPhone/iPad/Mac端侧推理 |
| **Google Edge TPU** | 4 TOPS (INT8) | 轻量级 | Coral系列，功耗极低，TFLite优化 |
| **Intel Meteor/Lunar Lake NPU** | 10-48 TOPS | 3B-4B级 | OpenVINO深度优化，x86平台AI PC |

### 5.2 4B级端侧模型 (2025-2026)

| 模型 | 参数量 | 架构 | 关键创新 | 端侧表现 |
|------|--------|------|---------|---------|
| **NVIDIA Nemotron 3 Nano 4B** | 4B | 混合Mamba-Transformer | Nemotron Elastic剪枝，9B→4B | 18 tok/s (Jetson Orin Nano Q4_K_M) |
| **NVIDIA Nemotron Edge 4B v2.1** | 4B | Transformer (Qwen3基) | FP8量化，视觉Agent优化 | DGX Spark + Jetson Thor部署 |
| **Qwen3-4B** | 4B | Transformer | 256K上下文，AMD/NPU优化基准 | AMD Ryzen AI示范部署 |
| **Phi-3.5-mini / Phi-4-mini** | 3.8-4B | Transformer | 微软Edge浏览器端侧AI | Prompt/Writing API已在Edge上线 |
| **Microsoft Aion-1.0-Instruct** | <4B | — | Phi-4-mini的更小更快继任者 | 预计2026年7月开源 |
| **Gemma-2-2B** | 2.6B | Transformer | Google移动端优化 | 已在Pixel 8上验证可运行 |

### 5.3 国内端侧AI芯片生态

| 厂商/平台 | 产品 | 架构特色 | 大模型能力 | 应用场景 |
|----------|------|---------|-----------|---------|
| **安谋科技** | 周易X3 NPU | DSP+DSA，单Cluster最高4 Core | 8-80 FP8 TFLOPS；Llama2-7B Prefill算力利用率72% | AI PC/AI手机/座舱/ADAS |
| **国科微** | GKNPU→MLPU | 增强脉动阵列+FlashAttention-4探索 | 0.5T-8T NPU→MLPU 2026量产 | 端侧多模态大模型 |
| **瑞芯微** | RK3588 / RV1126B | 专用NPU+混合精度量化 | RV1126B：3TOPS@INT8，可流畅运行2B模型 | IPC/智能家居/轻量推理 |
| **全志科技** | 多核异构SoC | CPU+GPU+NPU+DSP | 低功耗端侧推理 | 消费电子/IPC/门铃 |
| **光羽芯辰** | EdgeAIon® | 3D堆叠+存算一体 | 首款芯片已流片，预计2026年底量产 | AI PC/AI手机/AI座舱 |
| **广和通** | 高通平台FiboVLA | VLA框架NPU适配 | Qwen3.5高通NPU端侧部署→平均2.6×加速 | 具身智能/机器人 |

### 5.4 端侧芯片架构趋势

| 趋势 | 说明 | 代表 |
|------|------|------|
| **从CNN到Transformer原生** | NPU架构全面转向兼顾CNN与Transformer | 安谋周易X3、国科微MLPU |
| **存算一体 (CIM)** | 打破内存墙，3D堆叠近存计算 | 光羽芯辰EdgeAIon®、EdgeCIM |
| **多精度融合** | int4-int32/fp4-fp32全覆盖 | 安谋周易X3 |
| **硬件解压** | 自研解压硬件（WDC）→15-20%额外等效带宽 | 安谋周易X3 |
| **DSP+DSA混合** | 灵活可编程+固定功能加速 | 安谋周易X3 |
| **Chiplet异构集成** | 多Die封装，突破单芯片功耗墙 | 行业趋势 |
| **软硬协同设计** | 硬件感知编译、自动分块、自动向量化 | 所有主流厂商SDK |

---

## 6. 端到端部署方案与最佳实践

### 6.1 7B→4B端侧部署推荐路线图

```
阶段1: 模型压缩（离线，服务端/云端进行）
┌────────────────────────────────────────────────┐
│ 7B 原始模型                                     │
│   │                                            │
│   ├─ 步骤1: 重要性评估 (Wanda/BI评分)            │
│   ├─ 步骤2: 结构化剪枝 (深度+宽度联合)             │
│   ├─ 步骤3: 蒸馏恢复 (Logit KD + 特征蒸馏)        │
│   └─ 步骤4: INT4/AWQ量化                        │
│                    ↓                            │
│            ~3.5-4GB 压缩模型                     │
└────────────────────────────────────────────────┘

阶段2: 格式转换与编译（离线）
┌────────────────────────────────────────────────┐
│ 压缩模型 (PyTorch/HF)                            │
│   │                                            │
│   ├─ ONNX导出 → NPU SDK编译                     │
│   ├─ 或 GGUF转换 → llama.cpp                    │
│   ├─ 或 ExecuTorch导出 → 委托机制                │
│   └─ 硬件感知优化 (Auto-Tuning)                  │
│                    ↓                            │
│           芯片原生格式模型                        │
└────────────────────────────────────────────────┘

阶段3: 端侧运行时优化（在线）
┌────────────────────────────────────────────────┐
│ 推理引擎加载 → FlashAttention → KV缓存管理        │
│   │                                            │
│   ├─ 投机解码（可选，视场景而定）                  │
│   ├─ 内存池优化                                  │
│   └─ 端云协同（可选）                            │
└────────────────────────────────────────────────┘
```

### 6.2 不同硬件平台的具体方案

#### 方案A：NVIDIA Jetson 平台
```
HuggingFace模型 → TensorRT Model Optimizer (剪枝+蒸馏+量化)
                → TensorRT-LLM 编译
                → Jetson Orin Nano/Thor 部署
推荐精度: FP8 / INT4
代表成果: Nemotron 3 Nano 4B @ 18 tok/s
```

#### 方案B：高通骁龙 NPU 平台
```
HuggingFace模型 → ONNX导出
                → 高通QNN SDK (模型转换+混合精度量化)
                → 高通NPU后端编译
                → 骁龙平台部署
推荐精度: W8A8 / W4A16 混合精度
代表成果: 广和通 Qwen3.5 高通NPU适配
```

#### 方案C：国产NPU平台 (瑞芯微/安谋)
```
HuggingFace模型 → ONNX导出 / 原生PyTorch
                → NPU SDK转换 (RKNN / Compass AI)
                → 混合精度量化 (INT8/INT4)
                → 算子映射 + Auto-Tuning
                → 国产NPU部署
推荐精度: INT8 / W4A8
代表成果: RK3588 NPU 3.7×加速比; 周易X3 72%算力利用率
```

#### 方案D：CPU/混合推理平台
```
HuggingFace模型 → GGUF格式转换 (llama.cpp)
                → Q4_K_M 量化
                → ARM/x86 CPU 推理
推荐精度: Q4_K_M (INT4混合)
代表成果: Gemma-2-2B在Pixel 8上运行
```

### 6.3 端侧优化的关键决策点

| 决策点 | 选项 | 建议 |
|--------|------|------|
| **剪枝 vs 蒸馏优先** | 仅剪枝 / 仅蒸馏 / 剪枝+蒸馏 | **剪枝+蒸馏**——数据效率最高 |
| **量化精度** | INT8 / INT4 / FP8 | 优先**INT4**，如NPU不支持则**INT8/W8A8** |
| **推理引擎** | TensorRT / ONNX Runtime / llama.cpp | 视**NPU SDK支持度**选择 |
| **投机解码** | 启用 / 禁用 | 单用户低负载启用，高负载禁用 |
| **KV缓存精度** | 全精度 / 量化 | **INT8 KV量化**——端侧内存紧张场景必选 |
| **端云协同** | 纯端侧 / 端+云 | 延迟敏感→纯端侧；复杂推理→端云协同 |

### 6.4 业务影响评估框架 —— ALEM协议

学术界提出的**ALEM协议**（Accuracy, Latency, Energy, Memory）可作为端侧部署的综合评估框架：

| 维度 | 评估指标 | 端侧目标 |
|------|---------|---------|
| **Accuracy** | 任务准确率 / PPL | 压缩后精度损失 < 5-10% |
| **Latency** | TTFT + TPOT | TTFT < 2s, TPOT > 10 tok/s |
| **Energy** | 每次推理能耗 (J/token) | 满足移动设备续航要求 |
| **Memory** | 峰值内存占用 | < 芯片可用内存的80% |

---

## 7. 未来展望与挑战

### 7.1 技术演进方向

| 方向 | 预期进展 | 对7B→4B场景的影响 |
|------|---------|-------------------|
| **专用芯片算力提升** | NPU算力持续翻倍，2026-2027年4B原生支持成为可能 | 降低对极度压缩的依赖 |
| **CIM存算一体** | EdgeCIM、光羽芯辰等落地，能效比数倍提升 | 改变端侧推理功耗/性能比 |
| **1-2 bit极端量化** | BitNet类模型原生训练+推理 | 7B模型可能仅需~1GB存储 |
| **混合架构(Mamba+Transformer)** | 更多混合架构模型发布 | 推理效率天然优于纯Transformer |
| **AutoML for Compression** | 自动化搜索最优压缩策略 | 减少人工调优成本 |
| **联邦学习+端侧更新** | 端侧持续学习，个性化适配 | 压缩+个性化双重挑战 |
| **Agent框架端侧化** | 工具调用/多步推理在端侧运行 | 对模型能力的新要求 |

### 7.2 关键挑战

1. **压缩精度天花板**：7B→4B压缩后，在复杂推理、长上下文、Agent场景中的精度损失仍是核心瓶颈。ICML 2025 ACBench显示4-bit量化在真实Agent任务中可能下降10-15%准确率。

2. **硬件碎片化**：不同NPU的算子支持、精度格式、内存架构差异大，跨平台部署适配成本高。目前大部分NPU缺乏对FlashAttention等关键算子的原生支持。

3. **离线场景限制**：端侧完全离线场景下，蒸馏恢复训练不可行，需在服务端完成全部压缩，对压缩管线要求更高。

4. **评估体系不完善**：传统PPL指标与真实应用效果存在显著偏差，缺乏统一的端侧压缩模型业务评估标准。

5. **功耗与性能平衡**：投机解码等高级加速技术在提升速度的同时增加功耗（草稿模型额外计算），需场景化权衡。

6. **安全与隐私**：端侧模型在量化/剪枝后的鲁棒性和安全性评估不足，对抗攻击下的表现缺乏研究。

---

## 8. 参考文献

### 综述类
1. Girija et al. "Optimizing LLMs for Resource-Constrained Environments: A Survey of Model Compression Techniques." IEEE COMPSAC, 2025.
2. "A Review of State-of-the-Art Techniques for Large Language Model Compression." Complex & Intelligent Systems, Springer, Vol. 11, 2025.
3. Cao et al. "A Review of Optimization Techniques for Large Language Model Inference." KSEM, 2025.
4. Chen et al. "On-Device Large Language Models: A Survey of Model Compression and System Optimization." 2025.
5. "Empowering Large Language Models to Edge Intelligence: A Survey of Edge Efficient LLMs and Techniques." Computer Science Review, Vol. 57, 2025.

### 量化
6. Frantar et al. "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers." ICLR, 2023.
7. Lin et al. "AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration." MLSys, 2024.
8. Xiao et al. "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models." ICML, 2023.
9. Dettmers et al. "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale." NeurIPS, 2022.
10. Dettmers et al. "QLoRA: Efficient Finetuning of Quantized Language Models." NeurIPS, 2023.

### 剪枝与蒸馏
11. "CoMe: Layer Concatenation and Hierarchical Distillation for Compressing LLMs." NeurIPS, 2025.
12. "Structural Pruning of Large Vision Language Models." IJCV 2026 / GCPR 2025 (Oral).
13. "Pruning and Distilling LLMs Using NVIDIA TensorRT Model Optimizer." NVIDIA Technical Blog, 2025.
14. "Minitron-SSM: Efficient Hybrid Language Model Compression through Group-Aware SSM Pruning." NeurIPS, 2025.
15. Zhang et al. "daDPO: Distribution-Aware DPO for Distilling Conversational Abilities." ACL Findings, 2025.
16. Chen et al. "SODA: Self-Paced Knowledge Distillation." FSE, 2025.
17. "Effective Rank-Based Layer-Wise Low-Rank Approximation for LLMs." IEEE, November 2025.

### 推理加速
18. "Nightjar: Dynamic Adaptive Speculative Decoding for Large Language Models Serving." ScienceDirect, 2026.
19. "Lynx: Progressive Speculative Quantization for Accelerating KV Transfer in Long-Context Inference." arXiv:2607.01831, 2026.
20. "SSV: Sparse Speculative Verification for Efficient LLM Inference." arXiv:2605.19893, 2026.
21. "Dustin: Draft-Augmented Sparse Verification for Efficient Long-Context Generation." ICML, 2026.
22. Dao et al. "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning." 2023.
23. Kwon et al. "Efficient Memory Management for Large Language Model Serving with PagedAttention." SOSP, 2023.

### 端侧芯片与部署
24. "EdgeCIM: A Hardware-Software Co-Design for CIM-Based Acceleration of Small Language Models." arXiv:2604.11512, 2026.
25. "Accelerating LLM Startup on AMD Ryzen AI with Two-Phase Custom Op Initialization." AMD Developer, 2026.
26. "Nemotron 3 Nano 4B: A Compact Hybrid Model for Efficient Local AI." NVIDIA HuggingFace Blog, 2026.
27. "Expanding On-Device AI in Microsoft Edge." Microsoft Edge Blog, June 2026.
28. NVIDIA Jetson Memory Optimization Guide, 2025-2026.
29. "端侧AI芯片技术架构演进." IoT World, 2025-2026.
30. 安谋科技 "周易" X3 NPU 发布资料, 2025.
31. 国科微 MLPU 芯片架构发布, 2026.

### 评估与基准
32. Dong et al. "Can Compressed LLMs Truly Act? An Empirical Evaluation of Agentic Capabilities in LLM Compression." ICML, 2025 (ACBench).
33. "Generalization vs. Fidelity Paradox in Knowledge Distillation." ACL Findings, 2025.
34. MLCommons MLPerf Inference Benchmark Suite.

---

> **报告撰写日期**：2026年7月8日
>
> **技术时效性**：本报告涵盖2025-2026年最新研究进展，重点关注已在生产环境验证或经过严格学术评审的技术方案。由于AI芯片和模型压缩领域发展迅速，建议每季度更新关键数据（芯片规格、模型基准测试结果）。
