# 模型量化技术体系全景

## —— 从数学原理到端侧部署的系统性指南

---

> **面向读者**：具备深度学习基础的工程师和研究人员，希望系统掌握 LLM 量化的理论、算法与工程实践。
>
> **覆盖范围**：从 IEEE 754 浮点数表示到 2025-2026 年 INT4/FP8/1.58-bit 前沿量化方法。

---

## 目录

1. [为什么需要量化](#1-为什么需要量化)
2. [数值表示基础](#2-数值表示基础)
3. [量化数学基础](#3-量化数学基础)
4. [量化范式分类](#4-量化范式分类)
5. [GPTQ：基于 Hessian 的最优脑外科量化](#5-gptq基于-hessian-的最优脑外科量化)
6. [AWQ：激活感知权重量化](#6-awq激活感知权重量化)
7. [其他重要量化方法](#7-其他重要量化方法)
8. [量化粒度与分组策略](#8-量化粒度与分组策略)
9. [校准数据策略](#9-校准数据策略)
10. [推理引擎与 Kernel 优化](#10-推理引擎与-kernel-优化)
11. [端侧部署实战](#11-端侧部署实战)
12. [评估与调试](#12-评估与调试)
13. [前沿方向](#13-前沿方向)
14. [参考文献](#14-参考文献)

---

## 1. 为什么需要量化

### 1.1 存储与带宽瓶颈

对于一个典型的 7B 参数 LLM（注意：量化不减少参数量，只减少每个参数的位宽）：

```
FP32 (32-bit):   7B × 4 bytes  = 28.0 GB    ← 单卡 A100 (80GB) 勉强
FP16 (16-bit):   7B × 2 bytes  = 14.0 GB    ← 单卡 A100 OK
INT8 (8-bit):    7B × 1 byte   =  7.0 GB    ← 包含 scales 约 7.03 GB
INT4 (4-bit):    7B × 0.5 bytes = 3.5 GB    ← + scales 约 3.51 GB (g=128)
                                             ← 端侧芯片 (4-8GB) 可用 ←── 目标
```

> **scales 开销**：实际部署中还需要存储 per-group 的 FP16 scale 值。以 group_size=128 为例，scale 开销约为权重数据的 0.4%，对总存储影响很小。

### 1.2 计算的量化收益

```
INT4 矩阵乘法 vs FP16：

内存带宽：   4× 减少 (4 vs 16 bits)
计算吞吐：   2-4× 提升 (INT4 Tensor Core vs FP16)
能效比：     5-10× 提升 (端侧 NPU 原生 INT4 推理)

对于 7B 模型，INT4 推理的 decode 阶段（memory-bound）可获 ~3× 加速。
```

### 1.3 量化的代价

| 位宽 | 存储 (7B) | PPL 退化 (WikiText-2) | 量化方法 |
|------|----------|----------------------|---------|
| FP32 | 28 GB | 0.00 (基线) | — |
| FP16 | 14 GB | ~0.00 | 直接转换 |
| INT8 | 7 GB | +0.02-0.05 | SmoothQuant, LLM.int8() |
| INT4 | 3.5 GB | +0.3-0.5 | GPTQ, AWQ |
| INT3 | 2.6 GB | +0.8-1.5 | GPTQ (3-bit) |
| INT2 | 1.8 GB | +2.0-5.0 | QuIP#, 需 QAT |

---

## 2. 数值表示基础

### 2.1 IEEE 754 浮点数

```
FP32 (Single Precision):
┌───────┬──────────┬─────────────────────────┐
│ sign  │ exponent │ mantissa (significand)  │
│ 1 bit │  8 bits  │       23 bits           │
└───────┴──────────┴─────────────────────────┘
值 = (-1)^sign × 2^(exponent-127) × (1 + mantissa/2^23)

FP16 (Half Precision):
┌───────┬──────────┬─────────────────────────┐
│ 1 bit │  5 bits  │       10 bits           │
└───────┴──────────┴─────────────────────────┘
范围：±65504，最小正规数：~6.1×10^(-5)

BF16 (Brain Float):
┌───────┬──────────┬─────────────────────────┐
│ 1 bit │  8 bits  │        7 bits           │
└───────┴──────────┴─────────────────────────┘
范围同 FP32，精度低但范围广（对 LLM 推理友好）
```

### 2.2 INT4 表示范围

```
对称 INT4 (signed):
    范围：[-8, 7]
    精度：16 个离散值
    零点固定为 0
    公式：q = clamp(round(w/s), -8, 7),  Ŵ = q·s

非对称 INT4 (unsigned offset):
    范围：[0, 15]
    零点可变（存储为额外参数）
    精度：16 个离散值
    公式：q = clamp(round(w/s + z), 0, 15),  Ŵ = (q - z)·s

对比：
    对称：  存储 1.00× ，无 zero-point 开销，NPU 友好
    非对称：存储 1.01× ，zero-point 需额外存储，精度略高 (~+0.05 PPL)
    推荐：  端侧部署优先用对称（大多数 NPU 只支持对称 INT4）
```

### 2.3 FP8 格式（新增于 Hopper 架构）

```
FP8 E4M3 (更多精度):
┌───────┬──────────┬─────────┐
│ 1 bit │  4 bits  │ 3 bits  │
└───────┴──────────┴─────────┘
范围：±448，精度：2^(-3) ≈ 0.125
适合：权重和前向传播

FP8 E5M2 (更多范围):
┌───────┬──────────┬─────────┐
│ 1 bit │  5 bits  │ 2 bits  │
└───────┴──────────┴─────────┘
范围：±57344，精度：2^(-2) ≈ 0.25
适合：梯度（范围优先于精度）
```

### 2.4 NF4 格式（NormalFloat4，QLoRA 使用）

NF4 是一种**非均匀** 4-bit 格式，其量化级别经过优化以最小化标准正态分布 N(0,1) 的量化误差。与均匀 INT4 不同，NF4 的值在 0 附近更密集：

```
均匀 INT4：  [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7]
              ↑ 等间距

NF4：        [-1.0, -0.696, -0.525, -0.395, -0.284, -0.188, -0.101, -0.021,
               0.0,  0.021,  0.101,  0.188,  0.284,  0.395,  0.525,  0.696, 1.0]
              ↑ 零附近密集，尾部稀疏（匹配正态分布）
```

优势：对符合正态分布的 LLM 权重，NF4 比均匀 INT4 减少 ~20% 量化误差
使用：QLoRA 使用 NF4 量化基座模型，再通过 LoRA 微调

### 2.5 量化误差的根源

量化本质上是一个**有损压缩**操作。对于每个权重 $w$：

$$
\hat{w} = \text{clamp}\left(\text{round}\left(\frac{w}{s}\right), q_{min}, q_{max}\right) \times s
$$

误差来源于两个方面：
1. **舍入误差** (Round-off)：连续值映射到离散值的信息损失
2. **截断误差** (Clipping)：超出 $[q_{min}, q_{max}]$ 范围的异常值被截断

**LLM 的量化挑战**：LLM 权重中存在**异常值通道**（outlier channels），其幅值是普通通道的 10-100 倍。如果使用全局 scale，这些异常值主导 scale 计算，导致大部分正常权重的量化极粗（大舍入误差）。

---

## 3. 量化数学基础

### 3.1 量化函数

以下公式针对 per-tensor 量化（整个矩阵共享一组 scale/zero-point）。
Per-channel 和 per-group 量化将矩阵划分为子组，每组独立使用这些公式。

**对称量化**（symmetric）：

$$
\begin{aligned}
s &= \frac{\max(|W|)}{2^{b-1} - 1} \\
q &= \text{clamp}\left(\text{round}\left(\frac{W}{s}\right), -(2^{b-1}-1), 2^{b-1}-1\right) \\
\hat{W} &= q \times s
\end{aligned}
$$

**非对称量化**（asymmetric）：

$$
\begin{aligned}
s &= \frac{\max(W) - \min(W)}{2^b - 1} \\
z &= \text{round}\left(-\frac{\min(W)}{s}\right) \\
q &= \text{clamp}\left(\text{round}\left(\frac{W}{s} + z\right), 0, 2^b-1\right) \\
\hat{W} &= (q - z) \times s
\end{aligned}
$$

### 3.2 静态量化 vs 动态量化

这是量化实践中的一个关键区分：

| 类型 | 校准时机 | 适用对象 | 代表 |
|------|---------|---------|------|
| **静态量化** | 离线（校准数据） | 权重（分布固定） | GPTQ, AWQ |
| **动态量化** | 运行时（每个输入） | 激活值（分布变化） | 动态 INT8 量化 |

**为什么激活值需要动态量化？**
- 权重是**静态的**：训练完成后不变，可以离线分析其分布
- 激活值是**动态的**：每个输入产生不同的激活分布
- 使用离线校准数据计算的 scale 可能不适用于未见过的输入
- 动态量化在每次推理时实时计算 min/max，精度更高但有额外开销

LLM 推理中的常见选择：
- **W4A16**（GPTQ/AWQ）：权重 INT4 静态量化 + 激活保持 FP16（不需要量化激活）
- **W8A8**（SmoothQuant）：权重 INT8 静态 + 激活 INT8 动态（每次推理时计算 scale）
- **W8A8 静态**（LLM.int8()）：权重 INT8 静态 + 激活 INT8 静态（依赖校准数据）

### 3.2 量化目标函数

权重后训练量化（PTQ）的核心优化问题：

$$
\arg\min_{\hat{W}} \|WX - \hat{W}X\|_2^2
$$

即：最小化量化引入的**输出重建误差**（不是权重重建误差）。

### 3.3 Taylor 展开视角

在已训练收敛的网络上（$\nabla L \approx 0$），量化引入的损失变化：

$$
\Delta L = L(\hat{W}) - L(W) \approx \frac{1}{2}(\hat{W} - W)^T \cdot H \cdot (\hat{W} - W)
$$

其中 $H = \nabla^2_W L(W)$ 是 Hessian 矩阵。对于线性层 $Y = XW^T$，有 $H = 2X^TX$。

这就是 GPTQ 的核心洞察：**Hessian 矩阵编码了不同权重对最终损失的重要性**。

---

## 4. 量化范式分类

### 4.1 按量化时机

```
┌──────────────────────────────────────────────────────────────┐
│                    量化范式分类                                │
│                                                              │
│  ┌─────────────────┐  ┌─────────────────┐  ┌──────────────┐ │
│  │ 训练后量化 (PTQ) │  │ 量化感知训练     │  │ 训练时量化    │ │
│  │ Post-Training    │  │ (QAT)           │  │ (QAT full)   │ │
│  ├─────────────────┤  ├─────────────────┤  ├──────────────┤ │
│  │ • 无需重新训练   │  │ • 少量微调       │  │ • 从头训练    │ │
│  │ • 分钟-小时级    │  │ • 校准数据       │  │ • 天-周级     │ │
│  │ • GPTQ, AWQ     │  │ • LLM-QAT       │  │ • BitNet      │ │
│  │ • 适合 4-8 bit  │  │ • 适合 2-4 bit   │  │ • 适合 1-2 bit│ │
│  └─────────────────┘  └─────────────────┘  └──────────────┘ │
└──────────────────────────────────────────────────────────────┘
```

### 4.2 按量化对象

| 类型 | 量化内容 | 存储节省 | 推理加速 | 代表方法 |
|------|---------|---------|---------|---------|
| **Weight-only** | 仅权重 | 4× (INT4) | 2-3× (memory-bound) | GPTQ, AWQ |
| **Weight+Activation** | 权重+激活 | 4× + 4× | 4-8× (compute-bound) | SmoothQuant, LLM.int8() |
| **KV Cache only** | 仅 KV 缓存 | 2-4× (KV cache) | 长上下文加速 | KVQuant, KIVI |

### 4.3 主流方法矩阵

| 方法 | 年份 | 类型 | 量化精度 | 核心创新 |
|------|------|------|---------|---------|
| **GPTQ** | 2023 | W-only PTQ | INT2-8 | Hessian+OBS+Lazy Update |
| **AWQ** | 2024 | W-only PTQ | INT4 | 激活感知缩放因子搜索 |
| **SmoothQuant** | 2023 | W8A8 PTQ | INT8 | 平滑因子迁移量化难度 |
| **LLM.int8()** | 2022 | W8A8 PTQ | INT8 | 混合精度分解+异常值处理 |
| **QLoRA** | 2023 | W-only QAT | INT4 | NF4量化+LoRA微调 |
| **QuIP#** | 2024 | W-only PTQ | INT2-4 | 格点量化+非相干处理 |
| **KVQuant** | 2024 | KV Cache PTQ | <4-bit | 每通道非均匀量化 |
| **BitNet b1.58** | 2024 | Full QAT | 1.58-bit | 三元量化 {-1,0,1} |

---

## 5. GPTQ：基于 Hessian 的最优脑外科量化

### 5.1 思想渊源

GPTQ 的数学核心可追溯到上世纪 90 年代的最优脑外科（OBS）框架：

| 工作 | 年份 | 贡献 |
|------|------|------|
| OBD (LeCun et al.) | 1990 | 用 Hessian 对角线近似衡量权重重要性 |
| OBS (Hassibi & Stork) | 1993 | 完整的二阶近似 + 拉格朗日乘数求解 |
| OBQ (Frantar et al.) | 2022 | 将 OBS 推广到量化场景 |
| **GPTQ** (Frantar et al.) | **2023** | **三大创新使 OBS 可扩展到 175B 模型** |

### 5.2 OBS 框架

**问题**：在量化权重 $w_q$ 的约束下，如何调整其余权重以最小化 $\Delta L$？

**模型**：

$$
\min_{\delta w} \frac{1}{2} \delta w^T H \delta w \quad \text{s.t.} \quad e_q^T \delta w + (w_q - \text{quant}(w_q)) = 0
$$

**解**（拉格朗日乘数法）：

$$
\delta w = -\frac{w_q - \text{quant}(w_q)}{[H^{-1}]_{qq}} \cdot H^{-1}_{:,q}
$$

**解读**：量化一个权重的误差可以通过调整剩余权重来"吸收"——调整的方向由 $H^{-1}$ 的第 q 列给出，步长由误差除以 $[H^{-1}]_{qq}$ 给出。

### 5.3 GPTQ 的三大创新

#### 创新 1：固定量化顺序

OBS 每次贪心选择"最优量化"的权重（最小误差增加）。GPTQ 发现对于大规模模型，**固定顺序**（从左到右按列）几乎同样有效。

```
复杂度：O(d_row · d_col³) → O(max(d_row · d_col², d_col³))
加速：~d_row 倍
```

#### 创新 2：延迟批量更新

将列分成大小为 B=128 的块。块内逐列密集更新，块外一次性矩阵乘更新。

```
逐列全局更新：    O(d_row · d_col²)     —— GPU 利用率 < 10%
Lazy Batch：      O(d_row · d_col² / B)  —— GPU 利用率 > 80%
加速：~B 倍
```

#### 创新 3：Cholesky 重构

利用 Cholesky 分解预计算所有需要的 $H^{-1}$ 行向量，避免反复的 rank-1 更新。

```
数值实验：对于 7B 模型，直接求逆约 30% 概率产生非正定矩阵
Cholesky 重构：零失败率
```

### 5.4 GPTQ 的优势与局限

**优势**：
- 理论保证：基于严格的二阶 Taylor 近似
- 多精度支持：INT2/3/4/8 都可用
- 成熟生态：vLLM/TensorRT-LLM/ExLlama 原生支持
- 大多数开源 INT4 checkpoint 使用 GPTQ 格式

**局限**：
- 需要 Hessian 计算（校准时间比 AWQ 长 3-5×）
- 可能过拟合校准数据（需要足够的校准样本）
- 不支持量化感知训练（纯 PTQ）

---

## 6. AWQ：激活感知权重量化

### 6.1 核心洞察

AWQ 基于一个简洁的观察：

> LLM 权重中约 **1%** 的通道对应于异常大的激活值。这些"显著通道"对量化误差极其敏感——它们的量化误差会被大幅放大（因为 $y = Wx$，x 很大）。

### 6.2 等价变换技巧

AWQ 使用一个巧妙的数学等价变换：

$$
y = Wx = (W \cdot \text{diag}(s)) \cdot (\text{diag}(s)^{-1} \cdot x)
$$

其中 $s = s_X^\alpha$，$s_X$ 是每通道激活值的平均幅值。

**缩放效应**：
- 显著通道 (s >> 1)：W 被放大 → 量化相对误差 ∝ 1/s → **减小**
- 非显著通道 (s ≈ 1)：几乎不变

### 6.3 α 搜索

$$
\alpha^* = \arg\min_{\alpha \in [0,1]} \|Q(W \cdot \text{diag}(s_X^\alpha)) \cdot \text{diag}(s_X^\alpha)^{-1} - W\|_F^2
$$

在 [0, 1] 区间均匀采样 20 个点，选择重建误差最小的 α。

**α 的含义**：
- α = 0：无缩放（普通量化）
- α = 1：最大缩放（可能过度）
- 最优值通常在 **0.3-0.7**

### 6.4 AWQ vs GPTQ 对比

| 维度 | AWQ | GPTQ |
|------|-----|------|
| **优化方法** | 网格搜索（一维） | 二阶优化（Hessian） |
| **速度** | 2-3× 更快 | 较慢 |
| **精度** | INT4 最佳 | INT2/3/4/8 广泛 |
| **校准过拟合** | 较少 | 可能 |
| **推理开销** | 零 (Scale Folding) | 零 |
| **Kernel 支持** | AutoAWQ, TinyChat | vLLM, ExLlama, TensorRT |
| **最佳场景** | 快速 INT4 量化 | 多精度、追求极致 |

---

## 7. 其他重要量化方法

### 7.1 SmoothQuant (W8A8)

**问题**：激活值的量化比权重量化更难——激活值中存在系统性的异常值通道。

**方案**：通过数学等价的平滑因子，将量化难度从激活值转移到权重：

$$
Y = (X \cdot \text{diag}(s)^{-1}) \cdot (\text{diag}(s) \cdot W)
$$

**效果**：实现 W8A8（权重 INT8 + 激活 INT8），推理加速 1.5-2×。

### 7.2 LLM.int8() (混合精度)

**观察**：LLM 中约 0.1% 的特征维度包含异常大的激活值。

**方案**：
- 异常值特征维度：使用 FP16 矩阵乘（零精度损失）
- 其余 99.9% 维度：使用 INT8 矩阵乘（4× 内存节省）

**效果**：零精度损失的 INT8 推理，内存占用 ~75% of FP16。

### 7.3 QLoRA (量化+微调)

**方案**：
- 基座模型用 NF4（NormalFloat4，一种针对正态分布优化的 4-bit 格式）量化
- 通过 LoRA 低秩适配器进行微调
- 量化权重冻结，只训练 LoRA 参数

**效果**：在 4-bit 量化模型上进行微调，显存需求降低 4×。

### 7.4 QuIP# (极端低位量化)

**核心思想**：
- **格点量化**：使用 E8 格点而非均匀量化，在高维空间中更高效
- **非相干处理**：随机正交变换使权重和 Hessian 非相干，使误差分布均匀

**效果**：2-bit 量化下接近 4-bit GPTQ 的精度。

### 7.5 KV 缓存量化

**问题**：KV 缓存随序列长度线性增长，是长上下文推理的首要瓶颈。

| 方法 | 精度 | 关键技术 |
|------|------|---------|
| KIVI | 2-bit | Key 按通道量化，Value 按 token 量化 |
| KVQuant | <4-bit | 每通道非均匀量化 + 密集-稀疏分解 |
| Lynx | 混合 | 渐进式传输：先传高位，即开始解码 |

### 7.6 为什么激活量化比权重量化更难？

这是 LLM 量化领域的一个核心认知：

```
权重分布：                          激活分布：
    ╱╲                                  ╱╲
   ╱  ╲╱╲                             ╱  ╲
  ╱      ╲                           ╱    ╲──────╮  ← 长尾异常值
 ╱        ╲╱╲                       ╱            ╰──
─────────────────                  ────────────────────
大致正态，范围可控                   存在系统性异常值通道 (~0.1%)
max(|W|) ≈ 0.1-0.5                 max(|X|) ≈ 10-100× 均值
```

**权重友好的原因**：
- 训练后的权重近似正态分布 N(0, σ²)，最大值通常 ≤ 3σ
- 量化范围可预测，per-channel scale 有效

**激活值困难的原因**：
- LLM 的激活中存在**涌现异常值**（emergent outliers）——随着模型规模增大，某些固定特征维度的激活幅值急剧增大（可达 100× 均值）
- 这些异常值通道在**每个 token 上都出现**，在同一特征维度上系统性存在
- 如果按这些异常值设置 scale，99.9% 的正常激活值量化极粗

**解决方案**：
- SmoothQuant：将量化难度从激活迁移到权重（数学等价变换）
- LLM.int8()：异常值维度保留 FP16，其余 INT8
- 动态量化：每个输入实时计算 scale，避免校准数据不匹配

---

## 8. 量化粒度与分组策略

### 8.1 三种粒度

```
Per-Tensor（全局）：
    整个权重矩阵共享 1 个 scale
    ┌───────────────────┐
    │   W (d_row×d_col) │  ← 1 scale
    └───────────────────┘
    精度：最低 | 开销：最小

Per-Channel（通道级）：
    每行共享 1 个 scale
    ┌───────────────────┐
    │ row 0             │  ← scale[0]
    │ row 1             │  ← scale[1]
    │ ...               │
    └───────────────────┘
    精度：中等 | 开销：小 (d_row × FP16)

Per-Group（分组级）：
    每 group_size 列共享 1 个 scale
    ┌──┬──┬──┬──┬──┬──┬──┐
    │g0│g1│g2│g3│g4│g5│g6│  ← scales[0,0..6]
    └──┴──┴──┴──┴──┴──┴──┘
    精度：最高 | 开销：中等
```

### 8.2 group_size 的选择

| group_size | Scale 开销 | 典型 PPL 退化 (INT4) | 推荐场景 |
|-----------|-----------|----------------------|---------|
| -1 (per-channel) | ~0.02% | +0.5-1.0 | 极致压缩 |
| 256 | ~0.2% | +0.3-0.5 | 通用推荐 |
| **128** | **~0.4%** | **+0.2-0.4** | **默认最佳** |
| 64 | ~0.8% | +0.1-0.3 | 精度优先 |
| 32 | ~1.6% | +0.05-0.2 | 移动端 NPU |

大多数端侧 NPU 推荐 group_size=128 或 32。

---

## 9. 校准数据策略

### 9.1 校准数据的角色

```
GPTQ：校准数据用于计算 Hessian 矩阵 H = 2X^TX
      需要代表推理时的输入分布

AWQ： 校准数据用于计算激活统计 s_X = mean(|X|)
      需要覆盖显著通道
```

### 9.2 数据选择指南

| 数据集 | 大小 | 适用场景 |
|--------|------|---------|
| **WikiText-2** | ~2M tokens | 通用英文文本 |
| **C4** | 可配置 | 更广泛领域覆盖 |
| **The Pile** | 可配置 | 学术/代码/多领域 |
| **领域特定** | 自定义 | 医疗/法律/金融专用模型 |

### 9.3 样本量建议

| 模型规模 | 推荐样本量 | 推荐序列长度 |
|---------|-----------|-------------|
| <1B | 64-128 | 512 |
| 1-7B | 128-256 | 1024-2048 |
| >7B | 256-512 | 2048-4096 |

**经验法则**：样本量超过 256 后，GPTQ 的 PPL 改善趋于饱和，AWQ 的 α 选择趋于稳定。

---

## 10. 推理引擎与 Kernel 优化

### 10.1 核心 Kernel

| Kernel | 所属引擎 | 精度 | 硬件 | 性能 |
|--------|---------|------|------|------|
| **GPTQ Marlin** | vLLM | INT4 | Ampere+ | 最快通用 INT4 kernel |
| **ExLlamaV2** | ExLlama | INT4 | Ampere+ | 支持 act-order 和多种量化格式 |
| **AWQ GEMM** | AutoAWQ | INT4 | Ampere+ | AWQ 专用，pack 格式不同 |
| **GGUF Q4_K_M** | llama.cpp | INT4 | CPU/Apple Silicon | 内存映射加载，CPU 推理首选 |
| **TensorRT-LLM** | NVIDIA | INT4/FP8 | Hopper/Blackwell | 硬件感知 Auto-Tuning |

### 10.2 融合算子

端侧推理中，算子融合是关键优化：

```
未融合：
    Dequantize INT4 → FP16 (kernel 1)
    MatMul FP16 × FP16    (kernel 2)
    → 2 次 kernel launch + 2 次 HBM 读写

融合（GPTQ Marlin）：
    Fused INT4 Dequant + MatMul (kernel 1)
    → 1 次 kernel launch + 1 次 HBM 读写
    → ~2× 加速
```

### 10.3 内存带宽分析

LLM 推理的 decode 阶段是 **memory-bound**（每生成一个 token，需要读取全部权重但只做少量计算）。

**为什么 decode 是 memory-bound？**
```
每次 decode 步骤的计算量和数据量：

Prefill（并行处理所有 prompt tokens）：
    计算：O(S²·d)  ← 计算密集
    数据：读取权重 1 次
    → compute-bound

Decode（逐 token 生成）：
    计算：O(S·d)   ← S 很小 (~1)，计算量少
    数据：仍需读取全部权重（~14GB for 7B FP16）
    → memory-bound（受限于内存带宽）
```

**延迟估算**（batch_size=1, decode 阶段）：

```
Token 生成延迟 ≈ 模型大小(GB) / 内存带宽(GB/s) + KV Cache 读写开销

Jetson Orin Nano (68 GB/s):
    7B INT4 模型 (3.5 GB): ~51ms/token → ~20 tok/s
    注：实际受 KV Cache 和 Attention 计算影响，约为 18 tok/s

高端 GPU (A100, 2 TB/s):
    7B INT4 模型 (3.5 GB): ~2ms/token → ~500 tok/s
    注：实际受 kernel launch 和内存延迟影响

Apple M4 (120 GB/s):
    7B INT4 模型 (3.5 GB): ~29ms/token → ~34 tok/s
```

端侧芯片的**内存带宽是主要瓶颈**，因此 INT4 量化（减少 4× 数据量）在端侧带来的加速比远高于云端 GPU。

---

## 11. 端侧部署实战

### 11.1 部署管线

```
Step 1: 模型准备
    PyTorch/HF model
        │
        ▼
Step 2: 量化 (bytedance_quant)
    GPTQ/AWQ → INT4 权重 + FP16 scales
        │
        ▼
Step 3: 格式转换
    ONNX export / GGUF convert / NPU SDK compile
        │
        ▼
Step 4: 推理引擎部署
    TensorRT-LLM / llama.cpp / QNN / RKNN / Core ML
        │
        ▼
Step 5: 端侧推理
    Jetson / Snapdragon / Apple ANE / Rockchip / 周易 NPU
```

### 11.2 硬件平台适配矩阵

| 平台 | 推荐精度 | 推荐引擎 | 典型性能 |
|------|---------|---------|---------|
| NVIDIA Jetson Orin Nano | INT4, g=128 | TensorRT-LLM | Nemotron 4B: 18 tok/s |
| Qualcomm Snapdragon 8 Gen 3 | INT4, g=32 | QNN | Qwen3.5 适配中 |
| AMD Ryzen AI | INT4, g=128 | ONNX Runtime | Qwen3-4B: 优化中 |
| Apple A17 Pro / M4 | INT4, g=64 | Core ML | Phi-3-mini: ~15 tok/s |
| 瑞芯微 RK3588 | INT8, g=- | RKNN | 2B 模型流畅运行 |
| 安谋科技 周易 X3 | INT4/FP8 | Compass AI | Llama2-7B Prefill 72% 利用率 |

### 11.3 常见部署问题

| 问题 | 原因 | 解决方案 |
|------|------|---------|
| 量化后推理结果为空 | INT4 clamp 范围错误 | 检查 signed/unsigned |
| NPU 编译失败 | 不支持的算子 | 检查 NPU SDK 算子白名单 |
| 推理速度无提升 | 软件反量化路径 | 确认使用了 NPU 原生 INT4 kernel |
| 精度崩溃 (>1.0 PPL) | 校准数据不匹配 | 使用领域内数据重新校准 |
| OOM | scales 未考虑 | 检查 group_size 的 scale 开销 |

---

## 12. 评估与调试

### 12.1 标准评估指标

| 指标 | 公式 / 工具 | 说明 |
|------|------------|------|
| **Perplexity (PPL)** | exp(CrossEntropy) | 语言模型困惑度，越低越好 |
| **Weight MSE** | ‖Ŵ − W‖²₂ / n | 权重重建误差 |
| **Output MSE** | ‖ŴX − WX‖²₂ / n | 输出重建误差（更重要） |
| **Cosine Similarity** | cos(W, Ŵ) | 权重方向相似度 |
| **MLPerf Inference** | 标准化基准 | 跨硬件平台可比较 |

### 12.2 调试技巧

**检查量化后的权重分布**：
```python
# 量化后权重的直方图应近似均匀分布在 [-7, 7]
import matplotlib.pyplot as plt
plt.hist(q_weight.flatten().numpy(), bins=16)
```

**检查 per-channel 误差**：
```python
# 某些通道可能量化损失特别大（异常值通道）
per_channel_mse = ((deq_w - original_w)**2).mean(dim=1)
worst_channels = torch.topk(per_channel_mse, k=10)
print(f"Worst channels: {worst_channels.indices} MSE={worst_channels.values}")
```

**检查校准数据覆盖**：
```python
# Hessian 对角线 = 输入特征的重要性
diag_H = torch.diag(H)
print(f"Hessian diag range: [{diag_H.min():.1f}, {diag_H.max():.1f}]")
# 如果所有值都很接近 → 校准数据可能太均匀，缺乏多样性
```

---

## 13. 前沿方向

### 13.1 2025-2026 前沿

| 方向 | 关键进展 | 对 7B→4B 场景的影响 |
|------|---------|-------------------|
| **FP8 训练+推理** | NVIDIA H100/B200 原生支持 | 训练和推理统一精度格式 |
| **1.58-bit (三元)** | BitNet b1.58: {-1,0,1} | 7B 模型仅需 ~1.5GB |
| **MX 格式** | Micro-scaling: 块级共享指数，每 32 个元素共享 1 个 8-bit scale | Blackwell 原生支持，精度/开销精细平衡 |
| **Hadamard 变换** | QuIP# 证明随机正交变换使权重量化误差均匀分布 | 2-bit 量化接近 4-bit GPTQ 精度 |
| **存算一体 (CIM)** | EdgeCIM: 9.95× 高于 SA8255P | 颠覆性能效比 |
| **混合精度量化** | 不同层/通道不同位宽 | 精度与效率的精细平衡 |
| **KV Cache 压缩** | KIVI 2-bit: 单 A100 支持 1M 上下文 | 长上下文端侧化 |
| **ACBench 评估** | ICML 2025：4-bit 量化的 Agent 能力可能下降 10-15% | 需要超越 PPL 的评估指标 |

### 13.2 MX (Micro-scaling) 格式详解

MX 格式是 OCP (Open Compute Project) 推动的下一代低精度标准，核心思想是**块级共享指数**：

```
传统 INT4：       每个权重独立 4-bit 尾数 + 1 个 scale/group
MXFP4：          每 32 个权重共享 1 个 8-bit 指数 + 各自 4-bit 尾数

存储对比（per 32 elements）：
    传统 INT4：32×4 + 1×16  = 144 bits → 4.5 bits/elem
    MXFP4：   32×4 + 1×8   = 136 bits → 4.25 bits/elem
    
精度对比：
    MXFP4 的共享指数提供更大的动态范围（8-bit 指数 vs 固定 scale）
    对异常值通道更鲁棒
```

Blackwell (B200) 和后续 GPU 将原生支持 MX 格式，可能成为下一代推理精度标准。

### 13.3 Hadamard 变换与非相干处理

QuIP# 的核心思想来自信息论中的**率失真理论**：

```
问题：量化误差在 Hessian 度量下不是均匀分布的
     — 某些方向的误差被大幅放大

Hadamard 变换：
    H_n = 随机正交矩阵（Hadamard 矩阵 × 随机符号对角矩阵）
    W' = H · W · H^T        ← 权重变换到非相干基
    在变换后的空间中量化 W'
    推理时：y = H^T · Q(H · W · H^T) · H · x  ← 变换回原始空间

效果：量化误差在所有方向上均匀分布 → 极端低位 (2-bit) 下仍可用
代价：每次推理需要额外的矩阵乘（H 的快速变换 O(n log n)）
```

### 13.4 超越 PPL：端侧量化的完整评估

传统量化研究仅关注 Perplexity (PPL)，但 ICML 2025 的 **ACBench** 表明这不够：

```
PPL 视角（传统）：    4-bit GPTQ  → ΔPPL +0.3   ✅ "精度保持良好"
Agent 视角（ACBench）：4-bit GPTQ  → 工具调用准确率 -15%  ❌ "功能退化严重"
```

**ACBench 的关键发现**：
- 4-bit 量化对 workflow generation 和 tool use 影响 1-3%
- 但对真实应用场景的准确率影响可达 10-15%
- 量化后的模型在长上下文推理、多步规划中退化更明显

**推荐的端侧评估协议（ALEM）**：
- **A**ccuracy：任务准确率（不仅是 PPL）
- **L**atency：TTFT + TPOT
- **E**nergy：每 token 能耗
- **M**emory：峰值内存占用

### 13.2 未来 2-3 年展望

1. **量化和蒸馏的联合优化**：不是先压缩再量化，而是统一目标函数
2. **自适应位宽**：根据运行时负载动态切换精度
3. **量化安全对齐**：确保量化后的模型仍遵循安全准则
4. **端云协同推理**：轻量推理在端侧，复杂推理在云端
5. **NPU 原生 Transformer**：芯片架构从 CNN 加速转向 Transformer 原生

---

## 14. 参考文献

### 量化理论基础

1. **LeCun, Y., Denker, J., & Solla, S.** (1990). "Optimal Brain Damage." *NeurIPS*. — Hessian 对角线衡量权重重要性。
2. **Hassibi, B. & Stork, D.** (1993). "Optimal Brain Surgeon and General Network Pruning." *IEEE ICNN*. — OBS 完整框架。
3. **Nagel, M., et al.** (2020). "A White Paper on Neural Network Quantization." *arXiv:2106.08295*. — 量化实践白皮书。

### LLM 量化核心

4. **Frantar, E., et al.** (2023). "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers." *ICLR*. — GPTQ 算法。
5. **Lin, J., et al.** (2024). "AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration." *MLSys* (Best Paper). — AWQ 算法。
6. **Xiao, G., et al.** (2023). "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models." *ICML*. — W8A8 量化。
7. **Dettmers, T., et al.** (2022). "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale." *NeurIPS*. — 混合精度 INT8。
8. **Dettmers, T., et al.** (2023). "QLoRA: Efficient Finetuning of Quantized Language Models." *NeurIPS*. — NF4 + LoRA。
9. **Tseng, A., et al.** (2024). "QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks." *ICML*. — 极端低位量化。

### 推理系统

10. **Kwon, W., et al.** (2023). "Efficient Memory Management for Large Language Model Serving with PagedAttention." *SOSP*. — vLLM 的 KV 缓存管理。
11. **Dao, T., et al.** (2022). "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness." *NeurIPS*. — IO 感知注意力。
12. **Liu, Z., et al.** (2024). "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache." *ICML*. — 2-bit KV 缓存。

### 端侧部署与硬件

13. **EdgeCIM** (2026). "A Hardware-Software Co-Design for CIM-Based Acceleration of Small Language Models." *arXiv:2604.11512*.
14. **NVIDIA** (2025). "Accelerating LLM Startup on AMD Ryzen AI with Two-Phase Custom Op Initialization."
15. **安谋科技** (2025). 周易 X3 NPU 发布资料。
16. **国科微** (2026). MLPU 芯片架构发布。

---

> **文档版本**：v1.0
> **最后更新**：2026年7月
> **维护者**：ByteDance Quant & Distill Team
