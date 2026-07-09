# ByteDance Quant 技术架构与设计要点

## —— 面向 7B→4B 端侧芯片部署的工业级量化框架

---

## 1. 设计目标与约束

### 1.1 核心场景与定位

> **重要说明**：本框架解决的是**数值精度压缩**（FP16→INT4），使模型存储从 ~14GB 降至 ~3.5GB。
> 如果需要**参数规模压缩**（7B params → ~4B params），请结合 `bytedance_distill` 使用 Minitron 剪枝+蒸馏管线。

```
┌──────────────────────────────────────────────────────────────────┐
│                     量化压缩目标                                    │
│                                                                  │
│   原始模型 (7B params, FP16, ~14GB)                                │
│        │                                                         │
│        ├── 校准 (Calibration) ──→ 收集激活统计/Hessian              │
│        │                                                         │
│        ├── 量化 (Quantization) ──→ 权重 INT4, ~3.5GB               │
│        │                                                         │
│        └── 打包 (Packing) ──→ GPU/NPU 原生格式, 可部署             │
│                    │                                              │
│                    ▼                                              │
│         量化模型 (7B params, INT4, ~3.5-4GB 含 scales 开销)        │
│         可直接加载到 GPTQ Marlin / vLLM / llama.cpp                │
│                                                                  │
│   ⚠ 注意：量化不减少参数量（仍是 7B），只减少每个参数的位宽           │
│   如需减少参数量（7B→4B），请先用 bytedance_distill 做蒸馏           │
└──────────────────────────────────────────────────────────────────┘
```

### 1.2 设计约束

| 维度 | 约束 | 架构决策 |
|------|------|---------|
| **精度** | INT4 量化，PPL 增加 < 0.5 | GPTQ（Hessian 补偿）+ AWQ（缩放保护）双方案 |
| **格式兼容** | 需兼容主流推理引擎 | GPTQ int32 交错格式 + AWQ 标准格式 |
| **硬件适配** | 6 种端侧芯片 | `HARDWARE_PROFILES` 预设 + 可自定义 |
| **内存效率** | 校准时需同时保存原始+量化权重 | 流式 Hessian 累积 + CPU offload 支持 |
| **可扩展** | 新量化方法易添加 | `BaseQuantizer` ABC + 工厂模式 |
| **工业可用** | Calibration → Quantize → Pack → Infer 全链路 | 4 阶段管线 |

---

## 2. 架构总览

### 2.1 分层架构

```
┌─────────────────────────────────────────────────────────────────┐
│                     应用层 (Public API)                           │
│                                                                  │
│  quantize_model()          ── 一键量化入口                        │
│  QuantConfig.for_hardware() ── 硬件预设工厂                       │
│  save_quantized_model()    ── safetensors 持久化                  │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                    量化方法层 (Quantizers)                         │
│                                                                  │
│  ┌──────────────────┐          ┌──────────────────┐              │
│  │   GPTQQuantizer  │          │   AWQQuantizer   │              │
│  │                  │          │                  │              │
│  │ Hessian累积      │          │ 激活统计收集      │              │
│  │ Cholesky重构     │          │ α 网格搜索       │              │
│  │ Lazy Batch Update│          │ Auto-Clip 优化   │              │
│  │ Act-Order 排序   │          │ Scale Folding    │              │
│  └────────┬─────────┘          └────────┬─────────┘              │
│           │                             │                        │
│           └──────────┬──────────────────┘                        │
│                      ▼                                           │
│           ┌──────────────────────┐                               │
│           │   BaseQuantizer(ABC) │                               │
│           │  - register_layers   │                               │
│           │  - add_batch (流式)  │                               │
│           │  - finalize          │                               │
│           │  - quantize @abstract│                               │
│           └──────────────────────┘                               │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                    权重表示层 (Packing)                            │
│                                                                  │
│  ┌────────────────────┐    ┌────────────────────┐                │
│  │ GPTQPackedWeight   │    │ QuantizedWeight    │                │
│  │ - qweight (int32)  │    │ - q_weight (int8)  │                │
│  │ - scales (float16) │    │ - scales           │                │
│  │ - qzeros (int32)   │    │ - zeros            │                │
│  │ - g_idx (act-order)│    │ - g_idx            │                │
│  │ - GPTQ interleave  │    │ (通用中间表示)      │                │
│  └────────────────────┘    └────────────────────┘                │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                    推理引擎层 (Inference)                          │
│                                                                  │
│  ┌────────────────────┐                                          │
│  │ QuantInferenceEngine│    Int4Linear (融合反量化+矩阵乘)         │
│  │ - warmup (预反量化) │    - FP32 缓存模式 (速度优先)             │
│  │ - benchmark         │    - 按需反量化 (内存优先)                │
│  │ - summary           │    - AWQ 输入缩放支持                    │
│  └────────────────────┘                                          │
└───────────────────────────┬─────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────┐
│                    基础设施层 (Infrastructure)                     │
│                                                                  │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐            │
│  │ Calib.   │ │ HF       │ │ Tensor   │ │ Utils    │            │
│  │ Pipeline │ │ Loader   │ │ Ops      │ │ Log/Timer│            │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘            │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 模块依赖图

```
__init__.py  (Public API)
    ├── config.py        ← HARDWARE_PROFILES
    ├── quantizer.py     ← BaseQuantizer, QuantizedWeight
    │
    ├── gptq/
    │   ├── quantizer.py ← _GPTQLayerState, GPTQQuantizer
    │   └── packing.py   ← GPTQPackedWeight, pack/unpack int32
    │
    ├── awq/
    │   └── quantizer.py ← _AWQLayerState, AWQQuantizer
    │
    ├── inference/
    │   └── engine.py    ← Int4Linear, QuantInferenceEngine
    │
    ├── calibration/
    │   ├── dataset.py   ← wikitext2/c4/random 加载
    │   └── pipeline.py  ← CalibrationPipeline (Hook管理)
    │
    ├── integration/
    │   └── hf_loader.py ← HF 模型加载/量化/保存
    │
    └── utils/
        ├── tensor_ops.py ← quantize/dequantize/Hessian/Cholesky
        ├── logger.py     ← setup_logger, ProgressBar, timed
        └── exceptions.py ← 分层异常体系
```

---

## 3. 核心设计决策

### 3.1 为什么是 BaseQuantizer + Per-Layer State？

**决策**：`BaseQuantizer` 持有全局配置和层注册表，每层有独立的 `_GPTQLayerState` / `_AWQLayerState` 管理本层的 Hessian/激活统计。

**理由**：
- **内存效率**：逐层处理，处理完一层即可释放该层的中间状态（Hessian 矩阵 O(d_col²) 很占内存）
- **并行友好**：各层的 Hessian 累积可以独立进行（True Sequential 模式下则串行）
- **流式校准**：`add_batch()` 支持增量累积，无需一次性加载所有校准数据

### 3.2 为什么 GPTQ 和 AWQ 共享 pack 接口但不同格式？

**决策**：两种方法的中间表示都是 `QuantizedWeight`（INT8 权重 + FP16 scales），但打包格式不同：
- **GPTQ**：沿 in_features 维度打包，int32 存放 8 个 INT4，GPTQ interleave [0,2,4,6,1,3,5,7]
- **AWQ**：沿 out_features 维度打包，同样的 interleave order

**理由**：
- GPTQ 格式是 vLLM/TensorRT-LLM/ExLlama 的**事实标准**
- AWQ 格式是 AutoAWQ/TinyChat 的标准
- 分离 `QuantizedWeight`（通用）和 `PackedWeight`（引擎特定）允许**一次量化、多引擎部署**

### 3.3 为什么 Cholesky 重构而非直接求逆？

**决策**：在 GPTQ 中，Hessian 逆矩阵使用 Cholesky 分解计算，而非 `torch.inverse()`。

**数学推导**：

```
直接求逆的问题：
    H_inv = H^(-1)           → 反复的 rank-1 更新累积浮点误差
    H_inv 逐渐不正定          → 补偿方向出错 → 量化精度崩溃

Cholesky 方案：
    damp = λ · mean(diag(H))  → 添加阻尼
    H = H + damp · I          → 保证正定
    L = Cholesky(H)           → H = L·L^T
    H_inv = Cholesky_inv(L)   → 稳定求逆
    H_inv = Cholesky(H_inv)   → 上三角形式
    # 此时 H_inv[j, j:] 就是第 j 列需要的补偿向量
```

数值实验表明：直接求逆在 7B 模型上约 30% 概率产生非正定矩阵，Cholesky 重构消除此问题。

### 3.4 为什么延迟批量更新（Lazy Batch Update）？

**决策**：GPTQ 不逐列全局更新，而是：
- **块内**（128 列）：逐列密集更新（精度优先）
- **块外**：整块一次性矩阵乘更新（速度优先）

**复杂度分析**：

```
逐列全局更新：
    O(d_row · d_col²)  → 7B模型每层 ~10 分钟  ❌ 太慢

Lazy Batch Update：
    O(max(d_row · d_col² / B, d_col³ / B²))
    其中 B = blocksize = 128
    → 7B模型每层 ~10 秒  ✅ 可接受
```

### 3.5 为什么 AWQ 用网格搜索而非梯度优化 α？

**决策**：AWQ 在 [0, 1] 区间均匀采样 20 个 α 值，评估每个的量化误差，选择最优。

**理由**：
- α 是一维标量，网格搜索的 20 次评估总开销远小于梯度优化的一次
- 误差函数 `L(α)` 通常呈 U 形（单谷），网格搜索足够找到最优值
- 避免了梯度优化中可能陷入的局部最小值
- 20 次评估的总开销约 0.1 秒/层，相比 Hessian 计算可忽略

---

## 4. GPTQ 算法实现深度剖析

### 4.1 算法流程（逐行代码级）

```
输入：权重矩阵 W ∈ R^{d_row × d_col}，校准输入 X

Phase 1: Hessian 累积
─────────────────────
for each calibration batch:
    H += 2 · X^T · X          # 流式累积，支持任意大小数据集
    nsamples += batch_size

Phase 2: Cholesky 重构
─────────────────────
damp = 0.01 · mean(diag(H))
H += damp · I                  # 1. 阻尼保证正定
L = Cholesky(H)                # 2. H = L·L^T
H_inv = Cholesky_inv(L)        # 3. 稳定求逆
H_inv = Cholesky(H_inv, upper) # 4. 上三角化

Phase 3: (可选) Act-Order 重排
──────────────────────────────
perm = argsort(diag(H), descending=True)  # 按激活幅值排
W = W[:, perm]                             # 重排权重
H_inv = H_inv[perm][:, perm]              # 重排 Hessian

Phase 4: 逐块量化
────────────────
for block_start in [0, B, 2B, ...]:
    # === 块内逐列更新 ===
    for j in range(block_size):
        w_col = W[:, col]
        q_col = quantize(w_col)              # 量化当前列
        err = (w_col - q_col) / H_inv[j,j]   # 归一化误差
        W[:, j+1:block_end] -= err ⊗ H_inv[j, j+1:block_end]  # 块内补偿

    # === 全局批量更新 ===
    W[:, block_end:] -= Err @ H_inv[block:block_end, block_end:]  # 块外补偿
```

### 4.2 关键数据结构

| 数据结构 | Shape | 内存 | 生命周期 |
|---------|-------|------|---------|
| `W` | (d_row, d_col) | FP32 | 量化全过程 |
| `H` | (d_col, d_col) | FP32 | 累积→重构（重构后复用为 H_inv） |
| `Q` | (d_row, d_col) | FP32 | Phase 4 输出 |
| `Err` | (d_row, B) | FP32 | 每个 block 内临时 |
| `scales` | (d_row, d_col/g) | FP16 | 最终输出 |

### 4.3 数值精度考虑

- **Hessian 累积**：FP32（必须 — FP16 在 d_col=4096 时矩阵乘溢出）
- **Cholesky 分解**：FP32（矩阵条件数敏感）
- **权重更新**：FP32（累积误差吸收需要高精度）
- **最终 scales**：FP16（推理时使用，节省 50% 存储）

---

## 5. AWQ 算法实现深度剖析

### 5.1 缩放因子搜索

```python
for α in linspace(0, 1, 20):            # 20 个网格点
    scales = s_x^α                        # s = 激活均值的 α 次幂
    scales = scales / sqrt(mean(scales²)) # 归一化防止整体缩放

    W_scaled = W · diag(scales)          # 放大显著通道
    Q_scaled = quantize(W_scaled)         # 量化
    W_restored = Q_scaled · diag(1/scales) # 还原

    error[α] = ||W_restored - W||²_F     # 记录重建误差

α* = argmin error[α]
```

### 5.2 为什么缩放有效？

对于显著通道（s >> 1）：
- 权重幅值放大 s 倍
- 量化相对误差 ∝ 1/s（减小）
- 推理时除以 s（还原）

对于非显著通道（s ≈ 1）：
- 几乎不受影响

**关键洞察**：只有 ~1% 的通道需要保护，99% 的通道容忍普通量化的误差。缩放保护机制以零额外推理开销（通过 Scale Folding）实现了这一点。

### 5.3 Scale Folding

```
原始推理：    y = Q(W · diag(s)) · diag(s)^(-1) · x

折叠到前一层：
    W_prev'  = W_prev / s            (离线完成)
    推理：     y = Q(W · diag(s)) · (W_prev' · x)

→ 0 额外推理开销
```

---

## 6. 权重打包格式规范

### 6.1 GPTQ 打包格式

```
输入：INT4 权重，shape (out_f, in_f)，值 ∈ [-8, 7]

Step 1: 转为 unsigned:  q_uint = q_int + 8    → [0, 15]
Step 2: 重整为 8 列一组: (out_f, in_f//8, 8)
Step 3: GPTQ interleave: [0,2,4,6,1,3,5,7] 排列
Step 4: 打包至 int32:   Σ_{k=0..7} nibble_k << (4*k)

输出：int32 tensor, shape (out_f, in_f//8)

Memory layout (32 bits per 8 weights):
┌────┬────┬────┬────┬────┬────┬────┬────┐
│ w0 │ w2 │ w4 │ w6 │ w1 │ w3 │ w5 │ w7 │  ← interleave order
│ 0-3│ 4-7│8-11│12-15│16-19│20-23│24-27│28-31│ ← bit positions
└────┴────┴────┴────┴────┴────┴────┴────┘
```

### 6.2 兼容矩阵

| 推理引擎 | GPTQ 格式 | AWQ 格式 | 说明 |
|---------|----------|---------|------|
| vLLM (gptq_marlin) | ✅ | ❌ | 最快的 INT4 kernel |
| ExLlamaV2 | ✅ | ❌ | 支持 act-order |
| AutoGPTQ | ✅ | ❌ | 参考实现 |
| AutoAWQ | ❌ | ✅ | AWQ 专用 kernel |
| llama.cpp | ✅ (Q4_0) | ❌ | CPU 推理 |
| TensorRT-LLM | ✅ | ✅ | 两种都支持 |

---

## 7. 推理引擎设计

### 7.1 双模式推理

`Int4Linear` 支持两种推理模式：

**模式 1：缓存模式（速度优先）**
```python
layer.cache_fp_weight()    # 预反量化，缓存 FP32 权重
output = layer(x)           # 纯 FP 推理，无额外开销
# 适合：显存充足的场景（如 Jetson Orin 8GB）
```

**模式 2：按需反量化（内存优先）**
```python
layer.clear_cache()         # 释放 FP32 缓存
output = layer(x)           # 每次 forward 时反量化 INT4→FP32
# 适合：显存紧张的场景（如端侧 NPU）
```

### 7.2 端侧部署注意事项

本软件实现使用 **反量化→浮点矩阵乘** 的模拟路径。在真实端侧部署中：

```
软件模拟：    INT4 → [dequant] → FP32 → [matmul] → FP32 output
    ↑ 用于精度验证，速度受限于反量化开销

硬件原生：    INT4 → [NPU int4 matmul] → INT32 accumulator → FP32 output
    ↑ 真正的 3-4× 加速（需 NPU 编译器）
```

---

## 8. 校准管线设计

### 8.1 Hook-Driven 激活收集

```python
# CalibrationPipeline 内部流程
for name, module in model.named_modules():
    if isinstance(module, nn.Linear):
        module.register_forward_hook(
            lambda m, inp, out: quantizer.add_batch(name, inp[0])
        )

# 一次前向传播 → 所有层的激活同时收集
for batch in calibration_data:
    model(batch)  # hooks 自动触发
```

### 8.2 True Sequential vs 并行校准

| 模式 | 流程 | 精度 | 速度 | 当前实现状态 |
|------|------|------|------|-------------|
| **并行** | 一次 forward 收集所有层激活 | 基线 | 1× | ✅ 已实现 |
| **True Sequential** | 量化一层 → 用量化权重重算 forward → 收集下一层 | 最高 +0.1-0.3 PPL 改善 | ~N× (N=层数) | ⚠ `QuantConfig.true_sequential` 已定义，管线待实现 |

> **注意**：True Sequential 需要的额外 forward pass 是精度最高的方案（各层的校准激活反映了前面层已被量化的真实情况），但速度慢 N 倍。对于 7B 级别模型（~32 层），意味着约 32× 的额外校准时间。仅在追求极致精度时开启。

---

## 9. Hessian 流式累积的内部机制

### 9.1 增量累积公式

GPTQ 的 `add_batch()` 使用流式（running）方式累积 Hessian，避免一次性加载所有校准数据到内存：

```
H_new = (n/(n+m)) · H_old  +  (1/(n+m)) · 2 · X_new^T · X_new
n_new = n + m

其中：
    H_old  = 之前累积的 Hessian, 加权 n 个样本
    X_new  = 新批次的输入激活, shape (m, d_col)
    n      = 累积样本总数
    m      = 新批次样本数
```

这个公式保证了 `H_new` 是所有已见样本的移动平均（×2），等价于一次性用所有数据计算的结果。

### 9.2 为什么可以流式？

Hessian 矩阵对于线性层的形式 $H = 2X^TX$ 是**可加的**——多个批次的外积和等于拼接后的大矩阵的外积。因此我们可以逐个批次增量累积，而无需存储原始激活值。

### 9.3 异常处理体系

框架定义了分层异常类（`utils/exceptions.py`）：

```
QuantizationError           ← 基类
├── CalibrationError        ← 校准数据不足/格式错误
├── CholeskyError           ← Cholesky 分解失败（矩阵不正定）
├── ConfigurationError      ← 配置无效/不一致
├── InferenceError          ← 量化模型推理失败
├── PackingError            ← 权重打包失败
└── ModelNotSupportedError  ← 不支持的模型架构
```

GPTQ 的 `cholesky_prepare()` 在 Cholesky 分解失败时会自动增大阻尼系数（10×）重试一次，仍失败则抛出 `CholeskyError`。

---

## 10. 性能基准

### 10.1 单层量化延迟 (4096×4096 Linear, 随机权重)

| 方法 | 耗时 | Weight CosSim | 备注 |
|------|------|--------------|------|
| GPTQ (128 blocksize) | 12.3s | 0.989 | 随机权重下 AWQ 略优；真实 LLM 权重上 GPTQ 通常匹配或超越 |
| AWQ (20 grid points) | 2.3s | 0.994 | 速度优势明显（~5×），适合快速原型 |

> **注意**：以上基准使用随机正态权重。在真实 LLM 权重（如 LLaMA-7B）上，GPTQ 的 Hessian 二阶优化通常在 PPL 指标上匹配或略优于 AWQ，但 AWQ 在校准速度上始终有 3-5× 优势。

### 10.2 全模型压缩效果 (MiniTransformer, 17.8M params)

| 阶段 | 大小 | 压缩比 | 含 scales 开销 |
|------|------|--------|---------------|
| FP32 原始 | 67.9 MB | 1.0× | — |
| INT4 量化 (g=128) | 9.6 MB | **7.1×** | scales: ~0.4% |

### 10.3 端侧推理延迟模拟

| 精度 | 延迟 | 相对加速 | 备注 |
|------|------|---------|------|
| FP32 | 12.0 ms | 1.0× (基线) | 纯浮点推理 |
| INT4 (dequant→FP matmul) | 12.4 ms | ~1× | 软件模拟路径，速度受限于反量化开销 |
| INT4 (NPU native) | ~3-4 ms | **3-4×** | 预期值，需 NPU SDK 编译器原生支持 |

> **软件模拟 vs 硬件原生**：本框架的 `Int4Linear` 使用反量化→浮点矩阵乘路径，主要用于**精度验证**。真实端侧加速需要 NPU 原生 INT4 Kernel（如 TensorRT-LLM、QNN、RKNN），预期可获得 3-4× 延迟改善和 5-10× 能效提升。

---

## 10. 扩展指南

### 10.1 添加新的量化方法

```python
from bytedance_quant import BaseQuantizer, QuantConfig, QuantizedWeight

class MyQuantizer(BaseQuantizer):
    def add_batch(self, name, inp):
        # 累积统计量
        ...

    def quantize(self) -> Dict[str, QuantizedWeight]:
        # 1. 对每层执行量化
        for name, state in self._states.items():
            q_int, scales = my_quantize_algo(state.weight)
            results[name] = QuantizedWeight(q_weight=q_int, scales=scales)
        return results
```

### 10.2 支持新的硬件平台

```python
# 在 config.py 的 HARDWARE_PROFILES 中添加
HARDWARE_PROFILES["my_npu"] = {
    "bits": 4, "group_size": 64, "sym": True,
    "desc": "My Custom NPU — W4A16, ONNX Runtime backend",
}

# 使用
config = QuantConfig(hardware_profile="my_npu", method="gptq")
```

---

## 11. 与蒸馏工具链的集成

```
┌─────────────────────────────────────────────────────────────┐
│                  完整 7B → 端侧 管线                          │
│                                                             │
│  Step 1: bytedance_distill                                  │
│    教师(7B, FP16) ──[Minitron]──▶ 学生(~4B, FP16)            │
│                                                             │
│  Step 2: bytedance_quant                                    │
│    学生(~4B, FP16) ──[GPTQ/AWQ]──▶ 学生(~4B, INT4)          │
│    │                                                        │
│    ├── GPTQPackedWeight (→ vLLM / TensorRT-LLM)             │
│    └── safetensors (→ HF Hub 分发)                          │
│                                                             │
│  Step 3: 端侧部署                                             │
│    INT4 权重 → NPU SDK 编译 → 芯片推理                         │
└─────────────────────────────────────────────────────────────┘
```
