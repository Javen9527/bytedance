"""
=============================================================================
 GPTQ & AWQ 量化算法完整实现 —— 面向端侧大模型部署的学术级教学代码
=============================================================================

本文件实现了两种主流的后训练权重量化(PTQ)算法：

1. GPTQ (Gradient Post-Training Quantization)
   - 基于 Hessian 矩阵的二阶优化方法
   - 核心思想：利用 Optimal Brain Surgeon (OBS) 框架，在量化每个权重后，
     通过 Hessian 逆矩阵将量化误差补偿到剩余未量化的权重上
   - 论文：Frantar et al., "GPTQ: Accurate Post-Training Quantization for
           Generative Pre-trained Transformers", ICLR 2023

2. AWQ (Activation-aware Weight Quantization)
   - 基于激活感知的缩放因子优化方法
   - 核心思想：通过分析激活值分布识别"显著"权重通道（约1%），
     对其缩放以降低量化误差，再通过网格搜索找到最优缩放因子
   - 论文：Lin et al., "AWQ: Activation-aware Weight Quantization for LLM
           Compression and Acceleration", MLSys 2024 (Best Paper)

两种方法的关系：
- GPTQ 是"逐权重补偿"范式：量化→计算误差→补偿到其他权重
- AWQ 是"缩放保护"范式：识别重要通道→放大→量化→推理时还原

=============================================================================
 理论背景：从 OBS 到 GPTQ 的数学推导
=============================================================================

【OBS (Optimal Brain Surgeon) 框架】

对于已训练收敛的网络（梯度▽L≈0），权重量化引入的损失变化可由二阶泰勒展开近似：

    ΔL = (1/2) · δwᵀ · H · δw

其中：
  - δw = 量化前后权重的变化量
  - H  = Hessian 矩阵（损失函数对权重的二阶偏导）

OBS 解决的核心问题：在"将权重 w_q 量化为 quant(w_q)"的约束下，
                    如何调整其余权重以最小化 ΔL？

使用拉格朗日乘数法求解约束优化问题：

    最优更新量:  δw = -( (w_q - quant(w_q)) / [H⁻¹]_qq ) · H⁻¹_{:,q}
    损失增加量:  L_q = (1/2) · (w_q - quant(w_q))² / [H⁻¹]_qq

【GPTQ 的三大创新】

1. 固定量化顺序：OBQ 贪心选择"最容易量化"的权重，GPTQ 发现对大规模模型，
   固定顺序（如从左到右按列）几乎等同——将复杂度从 O(d_row·d_col³) 降为
   O(max(d_row·d_col², d_col³))

2. 延迟批量更新 (Lazy Batch Update)：将列分成块(block_size=128)，块内逐列更新，
   块完成后再全局更新——大幅提高计算密度

3. Cholesky 重构：反复更新 H⁻¹ 会累积数值误差，GPTQ 用 Cholesky 分解预计算
   所有需要的信息，确保数值稳定

【AWQ 的核心创新 —— 缩放因子搜索】

观察：LLM 权重中约 1% 的通道对应异常大的激活值，这些"显著权重"对量化更敏感。

核心技巧 —— 等价变换：

    原始计算:  Y = W · X
    等价变换:  Y = (W · diag(s)) · (diag(s)⁻¹ · X) = W' · X'

    其中 s = s_X^α，s_X 是每通道激活值的平均幅值

缩放后的量化：

    - 显著通道(s>1)：W 被放大 → 量化相对误差 ∝ 1/s 减小
    - 非显著通道(s≈1)：几乎不变
    - 推理时：W' 反量化后除以 s 恢复原始幅值，或吸收到下一层权重中

α 的最优值通过网格搜索确定，最小化激活加权的量化误差：

    L(α) = || Q(W·diag(s_X^α)) · diag(s_X^α)⁻¹ · X - W·X ||²_F
"""

import math
import time
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict
from dataclasses import dataclass, field


# =============================================================================
# 第一部分：基础工具函数
# =============================================================================

@dataclass
class QuantizeConfig:
    """量化配置，GPTQ 和 AWQ 共用"""
    bits: int = 4                        # 量化位宽
    group_size: int = 128                # 分组大小（每组独立的 scale/zero）
    sym: bool = True                     # 是否对称量化
    percdamp: float = 0.01              # Hessian 阻尼系数（GPTQ）
    blocksize: int = 128                 # GPTQ 块大小
    act_order: bool = True              # 是否启用激活排序（GPTQ）
    num_grid_points: int = 20            # AWQ alpha 网格搜索点数
    use_auto_clip: bool = True           # AWQ 自动裁剪


def quantize_tensor(w: torch.Tensor,
                    bits: int = 4,
                    sym: bool = True,
                    group_size: int = -1) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    基础量化函数：将浮点张量量化为 INT4/INT8

    对称量化：
        scale = max(|w|) / (2^(bits-1) - 1)  # 对称范围，zero_point = 0
        q(w) = clamp(round(w / scale), -(2^(bits-1)-1), 2^(bits-1)-1)
        w_hat = q(w) * scale

    非对称量化：
        scale = (max(w) - min(w)) / (2^bits - 1)
        zero_point = round(-min(w) / scale)
        q(w) = clamp(round(w / scale + zero_point), 0, 2^bits-1)
        w_hat = (q(w) - zero_point) * scale

    Args:
        w: 输入权重张量，shape (d_row, d_col)
        bits: 量化位宽
        sym: 对称量化 or 非对称量化
        group_size: 分组大小，-1 表示按整行分组（per-channel），0 表示全局（per-tensor）

    Returns:
        q_weight: 量化后的整数权重
        scales: 每组的 scale
        zeros: 每组的 zero_point（对称量化时全为 0）
    """
    if sym:
        max_val = 2 ** (bits - 1) - 1       # INT4: 7, INT8: 127
        min_val = -(2 ** (bits - 1))        # INT4: -8, INT8: -128
    else:
        max_val = 2 ** bits - 1             # INT4: 15, INT8: 255
        min_val = 0

    shape = w.shape
    d_row, d_col = shape

    if group_size <= 0:
        # ---- Per-Channel 量化（每行一组）----
        w_flat = w.reshape(d_row, -1)
        if sym:
            w_max = w_flat.abs().max(dim=1, keepdim=True)[0].clamp(min=1e-8)
            scales = w_max / max_val
            zeros = torch.zeros(d_row, 1, device=w.device, dtype=w.dtype)
        else:
            w_min = w_flat.min(dim=1, keepdim=True)[0]
            w_max = w_flat.max(dim=1, keepdim=True)[0]
            scales = (w_max - w_min).clamp(min=1e-8) / max_val
            zeros = torch.round(-w_min / scales).clamp(min_val, max_val)

        q_w = torch.clamp(torch.round(w_flat / scales) + zeros, min_val, max_val)
        r_w = (q_w - zeros) * scales
        return q_w.reshape(shape), scales, zeros

    else:
        # ---- Group 量化（每 group_size 列一组）----
        w_flat = w.reshape(d_row, -1)
        num_groups = (d_col + group_size - 1) // group_size
        scales = torch.zeros(d_row, num_groups, device=w.device, dtype=w.dtype)
        zeros = torch.zeros(d_row, num_groups, device=w.device, dtype=w.dtype)
        q_w = torch.zeros_like(w_flat)

        for g in range(num_groups):
            start = g * group_size
            end = min(start + group_size, d_col)
            w_group = w_flat[:, start:end]

            if sym:
                w_max = w_group.abs().max(dim=1, keepdim=True)[0].clamp(min=1e-8)
                scales[:, g:g+1] = w_max / max_val
                zeros[:, g:g+1] = 0
            else:
                w_min = w_group.min(dim=1, keepdim=True)[0]
                w_max = w_group.max(dim=1, keepdim=True)[0]
                scales[:, g:g+1] = (w_max - w_min).clamp(min=1e-8) / max_val
                zeros[:, g:g+1] = torch.round(-w_min / scales[:, g:g+1]).clamp(min_val, max_val)

            q_w[:, start:end] = (torch.round(w_group / scales[:, g:g+1]) +
                                 zeros[:, g:g+1]).clamp(min_val, max_val)

        return q_w.reshape(shape), scales, zeros


def dequantize_tensor(q_weight: torch.Tensor,
                      scales: torch.Tensor,
                      zeros: torch.Tensor,
                      group_size: int = -1) -> torch.Tensor:
    """
    反量化：将量化后的整数权重恢复为浮点数

    Formula: w_hat = (q - zero) * scale
    """
    shape = q_weight.shape
    d_row, d_col = shape
    w_flat = q_weight.reshape(d_row, -1)

    if group_size <= 0:
        r_w = (w_flat - zeros) * scales
    else:
        num_groups = scales.shape[1]
        r_w = torch.zeros_like(w_flat)
        for g in range(num_groups):
            start = g * group_size
            end = min(start + group_size, d_col)
            r_w[:, start:end] = (w_flat[:, start:end] - zeros[:, g:g+1]) * scales[:, g:g+1]

    return r_w.reshape(shape)


# =============================================================================
# 第二部分：GPTQ 算法实现
# =============================================================================

class GPTQ:
    """
    GPTQ: Gradient Post-Training Quantization

    算法流程：
    ┌─────────────────────────────────────────────────────────────────┐
    │ 步骤1: 前向校准数据，收集每层的输入激活 X                          │
    │ 步骤2: 计算 Hessian 矩阵 H = 2XX^T + λI                          │
    │ 步骤3: Cholesky 分解 H⁻¹，确保数值稳定                            │
    │ 步骤4: (可选) Act-Order: 按 Hessian 对角线大小重排列               │
    │ 步骤5: 逐块量化：                                                │
    │        5a. 取一个 block (128列)                                   │
    │        5b. 逐列量化，每量化一列后将误差补偿到 block 内的剩余列       │
    │        5c. Block 完成后，将累积误差一次性补偿到 block 外的剩余列    │
    │ 步骤6: 恢复原始列顺序，输出量化权重                                │
    └─────────────────────────────────────────────────────────────────┘

    关键数据结构：
    - H (d_col × d_col): Hessian 矩阵，衡量输入特征间的相关性
    - H_inv (d_col × d_col): Cholesky 重构后的 H 逆矩阵（上三角）
    - Q (d_row × d_col): 量化结果
    - E (d_row × blocksize): 当前 block 的量化误差矩阵
    """

    def __init__(self, layer: nn.Linear, config: QuantizeConfig = None):
        self.layer = layer
        self.config = config or QuantizeConfig()
        self.W = layer.weight.data.clone().float()  # (d_row, d_col)
        self.d_row, self.d_col = self.W.shape
        self.H = torch.zeros(self.d_col, self.d_col, device=self.W.device)
        self.nsamples = 0
        self.quantized = False

    def add_batch(self, inp: torch.Tensor):
        """
        累积 Hessian 矩阵信息

        对于线性层 Y = XW^T（PyTorch 的 nn.Linear），输入 X 形状为 (..., d_col)
        Hessian 矩阵 H = 2 * X^T X，衡量输入特征的二阶统计量

        数学解释：
        ──────────
        对于权重矩阵的每一行 w_i，其输出 y_i = X · w_i
        量化引入误差 δw_i，输出变化为 X · δw_i
        平方误差 = δw_i^T · (X^T X) · δw_i = δw_i^T · H · δw_i

        即：H = 2 * X^T * X（在 GPTQ 中使用归一化版本 H = 2 * X^T X / n）

        为什么是所有行共享同一个 H？
        ────────────────────────────
        因为 H 仅依赖输入 X（权重无关），所有行使用相同的输入，
        所以所有行共享同一个 Hessian 矩阵！
        """
        # 输入形状处理：(batch, seq_len, d_col) → (batch*seq_len, d_col)
        if inp.dim() == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
        # 限制样本数，避免内存爆炸
        inp = inp[:self.config.blocksize * 10] if inp.shape[0] > self.config.blocksize * 10 else inp
        # 累加 H = 2 * X^T X
        tmp = inp.shape[0]
        inp = math.sqrt(2 / tmp) * inp.float()  # 归一化因子
        self.H += inp.t().matmul(inp)            # (d_col, d_col)
        self.nsamples += 1

    def _hessian_cholesky_reformulation(self):
        """
        Cholesky 重构 —— GPTQ 数值稳定性的关键

        问题：为什么需要 Cholesky 重构？
        ────────────────────────────────
        在量化过程中，每量化一列就需要更新 H⁻¹ 的对应行列。
        反复的 rank-1 更新会累积浮点误差，导致 H⁻¹ 不再保持正定。
        一旦 H⁻¹ 不正定，误差补偿的方向就会出错。

        GPTQ 的巧妙观察：
        ────────────────
        在按列顺序量化的过程中，对于第 j 列：
        - 只需要 H⁻¹ 的第 j 行（从对角线开始）的信息
        - 这个信息可以在量化开始前，通过 Cholesky 分解一次性预计算

        实现步骤：
        ─────────
        1. H_damped = H + λ·mean(diag(H))·I   # 加阻尼防止奇异
        2. L = Cholesky(H_damped)              # H = LL^T
        3. H_inv = Cholesky_inverse(L)         # 通过三角求解得到 H⁻¹
        4. H_inv = Cholesky(H_inv)             # 对 H⁻¹ 再做 Cholesky 得到上三角
                                              # 此时 H_inv[j, j:] 就是后续需要的行向量
        """
        # 阻尼：沿对角线加一个小量，防止奇异矩阵
        damp = self.config.percdamp * torch.mean(torch.diag(self.H))
        diag_indices = torch.arange(self.d_col, device=self.H.device)
        self.H[diag_indices, diag_indices] += damp

        # Cholesky 分解: H = L @ L^T
        # 需要 H 对称正定，加阻尼就是为了保证这一点
        try:
            self.H = torch.linalg.cholesky(self.H)
        except RuntimeError:
            # Cholesky 失败（矩阵不正定），增大阻尼重试
            print("  [GPTQ] Cholesky failed, increasing damping...")
            self.H[diag_indices, diag_indices] += damp * 10
            self.H = torch.linalg.cholesky(self.H)

        # Cholesky 逆: H⁻¹ = (L⁻¹)^T @ L⁻¹
        self.H = torch.cholesky_inverse(self.H)

        # 对 H⁻¹ 再做 Cholesky，得到上三角形式
        # 这步之后，H[j, j:] = H_inv[j, j:] / H_inv[j, j] 的比例关系
        # 使得后续量化时可以直接用 H[j, j:] 作为补偿方向
        self.H = torch.linalg.cholesky(self.H, upper=True)
        self.H_inv = self.H  # H 现在是上三角的 "等效逆矩阵"

    def _maybe_act_order(self):
        """
        Act-Order（激活排序）

        核心思想：
        ──────────
        Hessian 矩阵的对角线元素 H[i,i] 反映了第 i 个输入特征的重要性（激活幅值）。
        将列按 H[i,i] 从大到小重排，使得高重要性的列先被量化——
        此时还有更多未量化的权重可以吸收误差。

        效果：相当于一种"免费"的列顺序优化，几乎不增加计算开销。

        返回：perm（排序列→原始列的映射）和 invperm（反向映射）
        """
        if not self.config.act_order:
            return None, None

        # 按 Hessian 对角线降序排
        diag = torch.diag(self.H)
        perm = torch.argsort(diag, descending=True)
        invperm = torch.argsort(perm)

        # 重排权重和 Hessian
        self.W = self.W[:, perm]
        self.H = self.H[perm][:, perm]
        # H⁻¹ 也需要重排
        if hasattr(self, 'H_inv'):
            self.H_inv = self.H_inv[perm][:, perm]

        return perm, invperm

    def _restore_order(self, Q: torch.Tensor, invperm: torch.Tensor):
        """恢复原始列顺序"""
        if invperm is not None:
            return Q[:, invperm]
        return Q

    def quantize(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        执行 GPTQ 量化

        算法核心（逐块 lazy update）：
        ────────────────────────────
        for block_start in [0, B, 2B, ...]:
            # === 块内处理（密集更新） ===
            for j in range(block_size):
                # 1. 量化第 j 列: Q_col = round(W_col / scale) * scale
                # 2. 计算缩放误差: E_col = (W_col - Q_col) / H_inv[j,j]
                # 3. 补偿块内剩余列: W[:, j+1:block_end] -= E_col * H_inv[j, j+1:block_end]

            # === 全局更新（一次性）===
            # 4. 补偿块外剩余列: W[:, block_end:] -= E * H_inv[block_start:block_end, block_end:]

        为什么块内逐列、块外批量？
        ──────────────────────────
        - 块内逐列：最大化误差补偿精度（每个权重的量化误差立即被周围权重吸收）
        - 块外批量：提高计算密度（矩阵乘法而非逐向量外积），GPU 友好

        为什么除以 H_inv[j,j]？
        ──────────────────────────
        回顾 OBS 公式: δw = -((w_q - quant(w_q)) / [H⁻¹]_qq) · H⁻¹_{:,q}
        除以 [H⁻¹]_qq 是因为 H⁻¹_{:,q} 包含了"如果改变第 q 个权重，其他权重应该如何响应"
        的完整信息，而除以对角元素相当于归一化这个方向的步长。
        """
        W = self.W.clone()
        d_row, d_col = W.shape
        Q = torch.zeros_like(W)
        bits = self.config.bits
        group_size = self.config.group_size

        # 预计算 Hessian 信息
        self._hessian_cholesky_reformulation()
        # Act-Order 重排
        perm, invperm = self._maybe_act_order()
        # 重读（可能已被重排）
        W = self.W.clone()
        H_inv = self.H_inv.clone()  # 上三角形式
        Dead = torch.diag(H_inv)     # 对角线，用于归一化

        # 块处理
        blocksize = self.config.blocksize
        Losses = torch.zeros_like(W)

        for i in range(0, d_col, blocksize):
            i_end = min(i + blocksize, d_col)
            count = i_end - i
            W_block = W[:, i:i_end].clone()

            # 块内误差矩阵：d_row × count
            Err = torch.zeros(d_row, count, device=W.device, dtype=W.dtype)
            Losses_block = torch.zeros(d_row, count, device=W.device)

            for j in range(count):
                col_idx = i + j  # 全局列索引
                w_col = W_block[:, j]

                # ---- 量化当前列 ----
                # 使用 group_size 进行更细粒度的量化
                # 将列重塑为 (d_row//group_size, group_size) 以支持 group 量化
                q_col, scales_col = self._quantize_column(w_col, bits, group_size)

                # ---- 计算误差 ----
                Q[:, col_idx] = q_col
                err = (w_col - q_col) / Dead[col_idx].clamp(min=1e-8)
                Err[:, j] = err
                Losses_block[:, j] = (w_col - q_col) ** 2 / Dead[col_idx].clamp(min=1e-8)

                # ---- 块内补偿（仅当前 block 内 j+1 到 i_end）----
                # 利用 H_inv[j, j+1:count] 更新 block 内的剩余列
                block_remain = count - j - 1
                if block_remain > 0:
                    # (d_row,) × (block_remain,) → 外积后 (d_row, block_remain)
                    W_block[:, j+1:] -= (err.unsqueeze(1) *
                                         H_inv[col_idx, col_idx+1:i_end].unsqueeze(0))

            # ---- 全局补偿（block 外所有剩余列）----
            # 将 block 内所有误差一次性传播到 block 外的列
            global_remain = d_col - i_end
            if global_remain > 0:
                # Err: (d_row, count), H_inv_slice: (count, global_remain)
                # (d_row, count) @ (count, global_remain) = (d_row, global_remain)
                W[:, i_end:] -= Err @ H_inv[i:i_end, i_end:]

            Losses[:, i:i_end] = Losses_block

        # 恢复列顺序
        Q = self._restore_order(Q, invperm)
        if invperm is not None:
            W = W[:, invperm]  # 也恢复 W 用于损失计算

        self.Q = Q
        self.quantized = True

        # 计算最终的量化损失
        total_loss = torch.sum((self.W if invperm is None else self.W[:, invperm]) - Q) ** 2
        # 按通道计算每行的量化损失
        per_channel_loss = torch.mean(Losses, dim=1)

        # 打包成量化格式（q_weight, scales, zeros）
        q_weight, scales, zeros = self._pack_quantized_format(Q)

        return q_weight, scales, zeros

    def _quantize_column(self, w_col: torch.Tensor, bits: int,
                         group_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        量化一列权重，支持 group-wise 量化

        Args:
            w_col: 权重列，shape (d_row,)
        Returns:
            q_col: 量化+反量化后的浮点值
            scales: 每组 scale
        """
        d_row = w_col.shape[0]
        maxq = 2 ** (bits - 1) - 1 if self.config.sym else 2 ** bits - 1
        minq = -(2 ** (bits - 1)) if self.config.sym else 0

        q_col = torch.zeros_like(w_col)

        if group_size <= 0 or group_size >= d_row:
            # Per-channel: 整列一个 scale
            if self.config.sym:
                scale = w_col.abs().max().clamp(min=1e-8) / maxq
                z = 0.0
            else:
                w_min, w_max = w_col.min(), w_col.max()
                scale = (w_max - w_min).clamp(min=1e-8) / maxq
                z = -w_min / scale
            q_int = torch.clamp(torch.round(w_col / scale + z), minq, maxq)
            q_col = (q_int - z) * scale
            return q_col, scale
        else:
            # Group-wise: 每 group_size 行一个 scale
            num_groups = (d_row + group_size - 1) // group_size
            for g in range(num_groups):
                g_start = g * group_size
                g_end = min(g_start + group_size, d_row)
                w_group = w_col[g_start:g_end]
                if self.config.sym:
                    scale = w_group.abs().max().clamp(min=1e-8) / maxq
                    z = 0.0
                else:
                    scale = (w_group.max() - w_group.min()).clamp(min=1e-8) / maxq
                    z = -w_group.min() / scale
                q_int = torch.clamp(torch.round(w_group / scale + z), minq, maxq)
                q_col[g_start:g_end] = (q_int - z) * scale
            return q_col, torch.zeros(num_groups)

    def _pack_quantized_format(self, Q: torch.Tensor):
        """将量化结果打包为标准格式（scales, zeros, q_weight）"""
        return quantize_tensor(Q, self.config.bits, self.config.sym, self.config.group_size)


# =============================================================================
# 第三部分：AWQ 算法实现
# =============================================================================

class AWQ:
    """
    AWQ: Activation-aware Weight Quantization

    核心理念（"缩放保护"范式）：
    ──────────────────────────────
    GPTQ 的思路是"逐权重补偿误差"（需要 Hessian，计算量大）。
    AWQ 采用更简洁的思路：

    1. 观察：LLM 权重中 ~1% 的通道对应异常大的激活值（"显著权重"）
    2. 方案：在量化前对这些通道的权重进行放大（乘以 scale），
            量化后再还原（除以 scale）。放大后量化相对误差减小约 1/scale。
    3. 实现：找到最优缩放因子 s = s_X^α，其中 s_X 来自激活值统计

    等价变换（关键数学技巧）：
    ──────────────────────────────────
    原始计算:  y = Wx
    等价变换:  y = (W · diag(s)) · (diag(s)⁻¹ · x)
                = W_scaled · x_scaled

    由于 (W_scaled)_ij = W_ij * s_j，显著通道被放大，
    量化时这些通道的相对误差减小。

    推理时如何还原？
    ─────────────────
    方案1 (Scale Merging / Folding): 将 diag(s)⁻¹ 合并到前一层或当前层的 bias
         Y = XW^T = X · (W·S)^T · S⁻¹
         实际部署时将 S⁻¹ 的作用合并到前一层输出或下一层输入
    方案2 (MulLinear): 在推理图中插入额外的乘法操作，开销 < 5%

    算法流程：
    ┌─────────────────────────────────────────────────────────────────┐
    │ 步骤1: 前向校准数据，收集每层的输入激活 X                          │
    │ 步骤2: 计算每通道激活均值 s_X = mean(|X|, dim=通道)               │
    │ 步骤3: 网格搜索最优 α ∈ [0,1]，最小化量化误差                     │
    │        s = s_X^α                                                │
    │        W_scaled = W · diag(s)                                   │
    │        X_scaled = diag(s)⁻¹ · X                                 │
    │        Error(α) = ||Q(W_scaled) · X_scaled - W · X||²_F         │
    │ 步骤4: 使用最优 α 完成缩放量化，输出结果                           │
    └─────────────────────────────────────────────────────────────────┘
    """

    def __init__(self, layer: nn.Linear, config: QuantizeConfig = None):
        self.layer = layer
        self.config = config or QuantizeConfig()
        self.W = layer.weight.data.clone().float()  # (d_row, d_col)
        self.d_row, self.d_col = self.W.shape
        # 累积激活值统计（用于计算每通道平均幅值）
        self.activation_stats = torch.zeros(self.d_col, device=self.W.device)
        self.nsamples = 0
        self.quantized = False

    def add_batch(self, inp: torch.Tensor):
        """
        累积激活统计量 s_X

        对于每个输入通道 j，记录 |x_j| 的均值：
            s_X[j] = (1/n) * Σ_i |x_i,j|

        这个值反映了该通道的"显著程度"——值越大，对应的权重越重要

        为什么用绝对值均值而非方差？
        ──────────────────────────────
        AWQ 论文发现绝对值均值在实践中更稳定，且与权重的量化敏感性
        有更好的相关性。
        """
        if inp.dim() == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
        inp = inp[:self.config.blocksize * 10] if inp.shape[0] > self.config.blocksize * 10 else inp

        # 按输入特征维度（列）计算绝对值均值
        self.activation_stats += inp.float().abs().mean(dim=0)  # (d_col,)
        self.nsamples += 1

    def _get_best_scales(self) -> torch.Tensor:
        """
        网格搜索最优缩放因子

        搜索空间：
        ──────────
        s = s_X^α,  α ∈ [α_min, α_max], 默认 20 个网格点

        评估函数：
        ──────────
        L(α) = || Q(W·diag(s_X^α))·diag(s_X^α)⁻¹·X - W·X ||²_F

        即：缩放→量化→反缩放 后的重建误差

        为什么范围是 [0, 1]？
        ─────────────────────
        - α = 0: s = 1（无缩放），相当于普通量化
        - α = 1: s = s_X（最大缩放），显著通道被大幅放大
        - 最优值通常在 0.3-0.7 之间，取决于模型和层

        搜索策略：
        ──────────
        最简单的做法是在均匀网格上评估所有 α 值，选最优。
        更高级的做法可以用二分搜索或贝叶斯优化，但均匀网格在实践中足够了。

        本实现为教学清晰起见使用均匀网格搜索。生产代码（如 llm-compressor）
        还支持自动裁剪 (auto_clip) 来进一步优化量化范围。
        """
        # 激活值统计归一化
        s_x = self.activation_stats / self.nsamples  # shape (d_col,)
        s_x = s_x.clamp(min=1e-8)

        # 生成 α 搜索网格
        n_grid = self.config.num_grid_points
        best_alpha = 0.0
        best_error = float('inf')
        best_scales = torch.ones_like(s_x)

        # 生成一些校准输入（实际使用时会从缓存中取）
        # 这里用简化方法：直接基于权重和激活统计计算期望误差
        for alpha in torch.linspace(0, 1, n_grid):
            # 计算缩放因子
            scales = s_x.pow(alpha)  # s = s_X^α
            scales = scales / scales.sqrt().mean()  # 归一化，防止整体缩放

            # 缩放权重
            W_scaled = self.W * scales.unsqueeze(0)  # (d_row, d_col)

            # 量化→反量化
            q_W, _, _ = quantize_tensor(W_scaled, self.config.bits,
                                        self.config.sym, self.config.group_size)
            # 反缩放
            W_reconstructed = q_W / scales.unsqueeze(0).clamp(min=1e-8)

            # 计算重建误差（平方 Frobenius 范数）
            error = torch.sum((W_reconstructed - self.W) ** 2).item()

            if error < best_error:
                best_error = error
                best_alpha = alpha.item()
                best_scales = scales.clone()

        self.best_alpha = best_alpha
        self.best_error = best_error

        return best_scales

    def _auto_clip(self, W: torch.Tensor, scales: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        自动裁剪优化（Auto-Clip）

        在找到最优 α 后，进一步优化每组的量化范围（min/max 裁剪值）

        问题：
        ─────
        量化时使用 min-max 范围，但极端的离群值可能会拉大范围，
        导致大部分正常值的量化精度下降。

        解决方案：
        ─────────
        对每组权重，在 [min, max] 范围内搜索最优裁剪值，
        裁剪掉少量离群值后量化，可以获得更好的整体精度。

        Returns:
            W_clipped: 裁剪后的权重
            clip_factors: 每组的裁剪因子
        """
        if not self.config.use_auto_clip:
            return W, torch.ones(W.shape[0], 1, device=W.device)

        d_row = W.shape[0]
        clip_factors = torch.ones(d_row, 1, device=W.device)

        # 简化的 auto-clip: 对每行权重尝试不同的裁剪比例
        for i in range(d_row):
            w_row = W[i]
            w_abs = w_row.abs()
            w_max = w_abs.max()

            if w_max < 1e-8:
                continue

            best_clip = 1.0
            best_err = float('inf')
            for clip_alpha in torch.linspace(0.85, 1.0, 10):
                clip_val = w_max * clip_alpha
                w_clipped = w_row.clamp(-clip_val, clip_val)
                err = ((w_clipped - w_row) ** 2).sum().item()
                if err < best_err:
                    best_err = err
                    best_clip = clip_alpha

            clip_factors[i] = best_clip

        # 应用裁剪
        for i in range(d_row):
            if clip_factors[i] < 1.0:
                clip_val = W[i].abs().max() * clip_factors[i].item()
                W[i] = W[i].clamp(-clip_val, clip_val)

        return W, clip_factors

    def quantize(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        执行 AWQ 量化

        完整流程：
        1. 计算激活统计 s_X
        2. 网格搜索最优 α → 得到最优缩放因子 s = s_X^α
        3. 缩放权重 W' = W · diag(s)
        4. (可选) Auto-Clip 优化裁剪范围
        5. 量化 W'
        6. 输出量化格式（scale 在推理时需要吸收到下一层）
        """
        W = self.W.clone()

        # Step 1-2: 搜索最优缩放因子
        scales = self._get_best_scales()

        # Step 3: 缩放权重
        W_scaled = W * scales.unsqueeze(0)  # (d_row, d_col)

        # Step 4: Auto-clip（可选）
        W_scaled, clip_factors = self._auto_clip(W_scaled, scales)

        # Step 5: 量化
        q_weight, q_scales, q_zeros = quantize_tensor(
            W_scaled, self.config.bits, self.config.sym, self.config.group_size
        )

        # 存储缩放因子，供推理时还原
        self.awq_scales = scales  # 推理时需要除以这些 scale
        self.clip_factors = clip_factors
        self.Q = q_weight

        # 计算等效的量化权重（已包含缩放因子，推理时需处理）
        # 推理时的等价操作:
        #   y = Wx = (W·S) · (S⁻¹·x)
        #   实际使用了 Q(W·S)，所以:
        #   y ≈ Q(W·S) · (S⁻¹·x)
        #   或等价地在加载权重时: W_deploy = Q(W·S) / S

        self.quantized = True
        return q_weight, q_scales, q_zeros

    def get_dequantized_weight(self) -> torch.Tensor:
        """获取推理时的等效反量化权重（已除以缩放因子）"""
        if not self.quantized:
            raise RuntimeError("Must call quantize() first")
        q_W, _, _ = quantize_tensor(
            self.W * self.awq_scales.unsqueeze(0),
            self.config.bits, self.config.sym, self.config.group_size
        )
        return q_W / self.awq_scales.unsqueeze(0).clamp(min=1e-8)


# =============================================================================
# 第四部分：完整的量化包装器（支持 GPTQ 和 AWQ）
# =============================================================================

class QuantizedLinear(nn.Module):
    """
    量化线性层，模拟端侧推理行为

    支持两种模式：
    - "gptq": 使用 GPTQ 量化
    - "awq":  使用 AWQ 量化

    使用方法：
        1. 创建 QuantizedLinear 包装原始 Linear 层
        2. 通过 calibrate() 方法传入校准数据进行量化
        3. 调用 forward() 进行推理（使用量化权重）

    注意：这里模拟的是端侧推理的真实情况——
    权重以 INT4 格式存储，前向时先反量化到浮点再计算。
    在真实端侧芯片（NPU）上，int4 matmul 可以原生执行，
    无需反量化步骤，这里为教学清晰起见使用反量化方式。
    """

    def __init__(self, layer: nn.Linear, config: QuantizeConfig = None,
                 method: str = "gptq"):
        super().__init__()
        self.config = config or QuantizeConfig()
        self.method = method.lower()
        self.in_features = layer.in_features
        self.out_features = layer.out_features
        self.bias = layer.bias is not None

        # 保留原始权重用于对比
        self.register_buffer('original_weight', layer.weight.data.clone())

        # 量化后的参数
        if self.bias:
            self.register_buffer('bias_data', layer.bias.data.clone())
        else:
            self.bias_data = None

        # 量化器
        if self.method == "gptq":
            self.quantizer = GPTQ(layer, config)
        elif self.method == "awq":
            self.quantizer = AWQ(layer, config)
        else:
            raise ValueError(f"Unknown method: {method}, use 'gptq' or 'awq'")

        # 量化参数（执行 calibrate() 后填充）
        self.register_buffer('q_weight', None)
        self.register_buffer('scales', None)
        self.register_buffer('zeros', None)
        self._calibrated = False

    def add_batch(self, x: torch.Tensor):
        """累积校准数据（在校准阶段调用）"""
        self.quantizer.add_batch(x)

    def calibrate(self):
        """
        执行量化校准，将权重从 FP16/FP32 转为 INT4

        这一步模拟端侧部署的"离线压缩"阶段
        """
        q_weight, scales, zeros = self.quantizer.quantize()

        self.register_buffer('q_weight', q_weight)
        self.register_buffer('scales', scales)
        self.register_buffer('zeros', zeros)
        self._calibrated = True

        # 计算压缩统计
        original_bits = 32  # FP32
        compressed_bits = self.config.bits
        # 加上 scales 和 zeros 的存储开销
        n_elements = self.original_weight.numel()
        n_groups = self.scales.numel() if self.scales.dim() > 1 else self.scales.shape[0]
        original_bytes = n_elements * original_bits / 8
        # 量化后的存储 = 权重int + scales(float) + zeros(float)
        compressed_bytes = (n_elements * compressed_bits / 8 +
                           n_groups * 32 / 8 +
                           n_groups * 32 / 8)
        self.compression_ratio = original_bytes / compressed_bytes

        return q_weight, scales, zeros

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播（模拟端侧推理）

        对于 GPTQ: 权重量化格式不依赖激活值，直接反量化→计算
        对于 AWQ:  推理时需除以缩放因子: y = Q(W·S) · (S⁻¹·x)
                   等价于在 x 进入前乘上 1/s，或在权重加载时除以 s

        在真实端侧部署中，INT4 矩阵乘法可以原生执行，
        这里模拟了量化→反量化→浮点计算的等价行为。
        """
        if not self._calibrated:
            raise RuntimeError("Must call calibrate() before forward()")

        # 反量化权重
        deq_weight = dequantize_tensor(
            self.q_weight, self.scales, self.zeros, self.config.group_size
        )

        # AWQ 额外处理：推理时除以缩放因子
        if self.method == "awq" and hasattr(self.quantizer, 'awq_scales'):
            # W_deploy = Q(W·S) / S
            deq_weight = deq_weight / self.quantizer.awq_scales.unsqueeze(0).clamp(min=1e-8)

        return F.linear(x, deq_weight, self.bias_data)

    def get_weight_error(self) -> Dict[str, float]:
        """计算量化误差指标"""
        if not self._calibrated:
            raise RuntimeError("Must call calibrate() first")

        original_w = self.original_weight

        # 重建权重
        reconstructed = dequantize_tensor(
            self.q_weight, self.scales, self.zeros, self.config.group_size
        )
        if self.method == "awq" and hasattr(self.quantizer, 'awq_scales'):
            reconstructed = reconstructed / self.quantizer.awq_scales.unsqueeze(0).clamp(min=1e-8)

        diff = reconstructed - original_w

        return {
            "mse": (diff ** 2).mean().item(),
            "mae": diff.abs().mean().item(),
            "max_error": diff.abs().max().item(),
            "cosine_sim": F.cosine_similarity(
                reconstructed.flatten(), original_w.flatten(), dim=0
            ).item(),
            "compression_ratio": self.compression_ratio,
            "method": self.method,
        }


# =============================================================================
# 第五部分：Demo —— 对比 GPTQ 和 AWQ
# =============================================================================

def demo_single_layer():
    """
    Demo 1: 在单个线性层上对比 GPTQ 和 AWQ

    展示两种方法的：
    - 权重重建精度
    - 输出误差（使用校准数据评估）
    - 压缩比
    """
    print("=" * 70)
    print("Demo 1: 单层线性层量化 —— GPTQ vs AWQ")
    print("=" * 70)

    torch.manual_seed(42)

    # 模拟一个 7B 模型的典型层的尺寸
    # LLMs like LLaMA-7B: d_model=4096, intermediate=11008
    in_features = 4096
    out_features = 4096   # Attention QKV projection
    config = QuantizeConfig(bits=4, group_size=128, sym=True,
                            blocksize=128, act_order=True)

    # 创建原始层
    original_layer = nn.Linear(in_features, out_features, bias=False)
    # 模拟真实权重分布（近似正态）
    original_layer.weight.data = torch.randn(out_features, in_features) * 0.02

    # 生成校准数据（模拟激活值，带一些异常大值模拟真实LLM的outlier特征）
    n_calib = 32
    calib_data = torch.randn(n_calib, 512, in_features)  # 512 tokens per sample
    # 人为制造一些 outlier 通道（模拟 LLM 真实激活分布）
    outlier_channels = torch.randint(0, in_features, (64,))
    calib_data[:, :, outlier_channels] *= 5.0

    # ---- GPTQ ----
    print("\n[GPTQ] Calibrating...")
    gptq_layer = QuantizedLinear(original_layer, config, method="gptq")

    t0 = time.time()
    for i in range(n_calib // 4):
        gptq_layer.add_batch(calib_data[i*4:(i+1)*4])
    gptq_layer.calibrate()
    gptq_time = time.time() - t0

    gptq_error = gptq_layer.get_weight_error()
    print(f"  Time: {gptq_time:.2f}s")
    print(f"  Weight MSE: {gptq_error['mse']:.6f}")
    print(f"  Weight MAE: {gptq_error['mae']:.6f}")
    print(f"  Max Error:  {gptq_error['max_error']:.6f}")
    print(f"  Cosine Sim: {gptq_error['cosine_sim']:.6f}")
    print(f"  Compression: {gptq_error['compression_ratio']:.1f}x")

    # ---- AWQ ----
    print("\n[AWQ] Calibrating...")
    awq_layer = QuantizedLinear(original_layer, config, method="awq")

    t0 = time.time()
    for i in range(n_calib // 4):
        awq_layer.add_batch(calib_data[i*4:(i+1)*4])
    awq_layer.calibrate()
    awq_time = time.time() - t0

    awq_error = awq_layer.get_weight_error()
    print(f"  Time: {awq_time:.2f}s")
    print(f"  Best alpha: {awq_layer.quantizer.best_alpha:.3f}")
    print(f"  Weight MSE: {awq_error['mse']:.6f}")
    print(f"  Weight MAE: {awq_error['mae']:.6f}")
    print(f"  Max Error:  {awq_error['max_error']:.6f}")
    print(f"  Cosine Sim: {awq_error['cosine_sim']:.6f}")
    print(f"  Compression: {awq_error['compression_ratio']:.1f}x")

    # ---- 前向输出对比 ----
    test_input = calib_data[0:1]  # (1, 512, 4096)
    with torch.no_grad():
        orig_output = original_layer(test_input)
        gptq_output = gptq_layer(test_input)
        awq_output = awq_layer(test_input)

    gptq_out_err = (gptq_output - orig_output).abs().mean().item()
    awq_out_err = (awq_output - orig_output).abs().mean().item()
    print(f"\n  Output Error:")
    print(f"    GPTQ: {gptq_out_err:.6f} | AWQ: {awq_out_err:.6f}")

    # ---- 小结 ----
    print("\n" + "-" * 70)
    print("对比总结：")
    print(f"  | 指标          | GPTQ         | AWQ          |")
    print(f"  |----------------|--------------|--------------|")
    print(f"  | 耗时           | {gptq_time:.2f}s       | {awq_time:.2f}s       |")
    print(f"  | 权重 MSE       | {gptq_error['mse']:.6f}  | {awq_error['mse']:.6f}  |")
    print(f"  | 输出误差        | {gptq_out_err:.6f}  | {awq_out_err:.6f}  |")
    print(f"  | 余弦相似度      | {gptq_error['cosine_sim']:.6f} | {awq_error['cosine_sim']:.6f} |")
    print(f"  | 压缩比          | {gptq_error['compression_ratio']:.1f}x          | {awq_error['compression_ratio']:.1f}x          |")
    print("-" * 70)


def demo_mini_transformer():
    """
    Demo 2: 在一个 mini Transformer 模型上应用量化和端到端评估

    展示：
    - 完整的 Transformer 模型量化管线
    - 各层的压缩效果
    - 端到端输出质量对比
    - 模拟端侧推理延迟
    """
    print("\n" + "=" * 70)
    print("Demo 2: Mini Transformer 全模型量化")
    print("=" * 70)

    torch.manual_seed(42)

    class MiniTransformer(nn.Module):
        """简化的 Transformer Decoder（模拟 LLaMA 结构）"""
        def __init__(self, d_model=512, n_heads=8, n_layers=4, ffn_dim=2048):
            super().__init__()
            self.d_model = d_model
            self.embed = nn.Embedding(1000, d_model)

            self.layers = nn.ModuleList()
            for _ in range(n_layers):
                layer = nn.ModuleDict({
                    'self_attn': nn.ModuleDict({
                        'q_proj': nn.Linear(d_model, d_model, bias=False),
                        'k_proj': nn.Linear(d_model, d_model, bias=False),
                        'v_proj': nn.Linear(d_model, d_model, bias=False),
                        'o_proj': nn.Linear(d_model, d_model, bias=False),
                    }),
                    'mlp': nn.ModuleDict({
                        'gate_proj': nn.Linear(d_model, ffn_dim, bias=False),
                        'up_proj': nn.Linear(d_model, ffn_dim, bias=False),
                        'down_proj': nn.Linear(ffn_dim, d_model, bias=False),
                    }),
                    'input_layernorm': nn.LayerNorm(d_model),
                    'post_attention_layernorm': nn.LayerNorm(d_model),
                })
                self.layers.append(layer)

            self.norm = nn.LayerNorm(d_model)
            self.lm_head = nn.Linear(d_model, 1000, bias=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            x = self.embed(input_ids)
            for layer in self.layers:
                # Self-attention
                residual = x
                x = layer['input_layernorm'](x)
                q = layer['self_attn']['q_proj'](x)
                k = layer['self_attn']['k_proj'](x)
                v = layer['self_attn']['v_proj'](x)
                # Simplified attention (no multi-head reshape)
                attn = F.scaled_dot_product_attention(
                    q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), is_causal=True
                ).squeeze(0)
                x = layer['self_attn']['o_proj'](attn) + residual

                # MLP
                residual = x
                x = layer['post_attention_layernorm'](x)
                gate = F.silu(layer['mlp']['gate_proj'](x))
                up = layer['mlp']['up_proj'](x)
                x = layer['mlp']['down_proj'](gate * up) + residual

            x = self.norm(x)
            return self.lm_head(x)

    model = MiniTransformer(d_model=512, n_heads=8, n_layers=4, ffn_dim=2048)
    config = QuantizeConfig(bits=4, group_size=128, sym=True,
                            blocksize=128, act_order=True)

    # 统计参数
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total model parameters: {total_params:,}")

    # 生成校准数据
    calib_input = torch.randint(0, 1000, (16, 64))  # 16 samples, 64 tokens

    # 收集校准激活值（前向传播+HOOK）
    print("\n  Collecting calibration activations...")
    layer_inputs = {}  # {layer_name: {sub_name: activations}}

    def make_hook(name):
        def hook(module, input, output):
            if name not in layer_inputs:
                layer_inputs[name] = []
            layer_inputs[name].append(input[0].detach())
        return hook

    hooks = []
    linear_count = 0
    for i, layer in enumerate(model.layers):
        for proj_name in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
            full_name = f"layer{i}.self_attn.{proj_name}"
            h = layer['self_attn'][proj_name].register_forward_hook(make_hook(full_name))
            hooks.append(h)
            linear_count += 1
        for proj_name in ['gate_proj', 'up_proj', 'down_proj']:
            full_name = f"layer{i}.mlp.{proj_name}"
            h = layer['mlp'][proj_name].register_forward_hook(make_hook(full_name))
            hooks.append(h)
            linear_count += 1
    print(f"  Registered hooks on {linear_count} linear layers")

    # 前向收集激活值
    with torch.no_grad():
        for i in range(len(calib_input)):
            _ = model(calib_input[i:i+1])

    # 移除 hooks
    for h in hooks:
        h.remove()

    # ---- GPTQ 量化 ----
    print("\n" + "=" * 40)
    print("GPTQ Quantization:")
    print("=" * 40)

    q_layers_gptq = {}
    t0 = time.time()
    for i, layer in enumerate(model.layers):
        for proj_name in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
            full_name = f"layer{i}.self_attn.{proj_name}"
            act = torch.cat(layer_inputs[full_name], dim=0)
            ql = QuantizedLinear(layer['self_attn'][proj_name], config, method="gptq")
            ql.add_batch(act)
            ql.calibrate()
            q_layers_gptq[full_name] = ql
        for proj_name in ['gate_proj', 'up_proj', 'down_proj']:
            full_name = f"layer{i}.mlp.{proj_name}"
            act = torch.cat(layer_inputs[full_name], dim=0)
            ql = QuantizedLinear(layer['mlp'][proj_name], config, method="gptq")
            ql.add_batch(act)
            ql.calibrate()
            q_layers_gptq[full_name] = ql
    gptq_time = time.time() - t0

    gptq_errors = {name: ql.get_weight_error() for name, ql in q_layers_gptq.items()}
    avg_mse = sum(e['mse'] for e in gptq_errors.values()) / len(gptq_errors)
    avg_cos = sum(e['cosine_sim'] for e in gptq_errors.values()) / len(gptq_errors)
    print(f"  Total time: {gptq_time:.2f}s")
    print(f"  Average Weight MSE: {avg_mse:.6f}")
    print(f"  Average Cosine Sim: {avg_cos:.6f}")

    # ---- AWQ 量化 ----
    # 重新收集激活值（AWQ 需要激活统计）
    print("\n" + "=" * 40)
    print("AWQ Quantization:")
    print("=" * 40)

    q_layers_awq = {}
    t0 = time.time()
    for i, layer in enumerate(model.layers):
        for proj_name in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
            full_name = f"layer{i}.self_attn.{proj_name}"
            act = torch.cat(layer_inputs[full_name], dim=0)
            ql = QuantizedLinear(layer['self_attn'][proj_name], config, method="awq")
            ql.add_batch(act)
            ql.calibrate()
            q_layers_awq[full_name] = ql
        for proj_name in ['gate_proj', 'up_proj', 'down_proj']:
            full_name = f"layer{i}.mlp.{proj_name}"
            act = torch.cat(layer_inputs[full_name], dim=0)
            ql = QuantizedLinear(layer['mlp'][proj_name], config, method="awq")
            ql.add_batch(act)
            ql.calibrate()
            q_layers_awq[full_name] = ql
    awq_time = time.time() - t0

    awq_errors = {name: ql.get_weight_error() for name, ql in q_layers_awq.items()}
    avg_awq_mse = sum(e['mse'] for e in awq_errors.values()) / len(awq_errors)
    avg_awq_cos = sum(e['cosine_sim'] for e in awq_errors.values()) / len(gptq_errors)
    print(f"  Total time: {awq_time:.2f}s")
    print(f"  Average Weight MSE: {avg_awq_mse:.6f}")
    print(f"  Average Cosine Sim: {avg_awq_cos:.6f}")

    # ---- 端到端对比 ----
    print("\n" + "=" * 40)
    print("End-to-End Output Comparison:")
    print("=" * 40)

    test_input = torch.randint(0, 1000, (1, 32))

    # 创建量化模型（GPTQ）
    model_gptq = MiniTransformer(d_model=512, n_heads=8, n_layers=4, ffn_dim=2048)
    model_gptq.load_state_dict(model.state_dict())
    for i, layer in enumerate(model_gptq.layers):
        for proj_name in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
            full_name = f"layer{i}.self_attn.{proj_name}"
            ql = q_layers_gptq[full_name]
            # 替换为量化权重
            deq_w = dequantize_tensor(ql.q_weight, ql.scales, ql.zeros, config.group_size)
            layer['self_attn'][proj_name].weight.data = deq_w
        for proj_name in ['gate_proj', 'up_proj', 'down_proj']:
            full_name = f"layer{i}.mlp.{proj_name}"
            ql = q_layers_gptq[full_name]
            deq_w = dequantize_tensor(ql.q_weight, ql.scales, ql.zeros, config.group_size)
            layer['mlp'][proj_name].weight.data = deq_w

    # 创建量化模型（AWQ）
    model_awq = MiniTransformer(d_model=512, n_heads=8, n_layers=4, ffn_dim=2048)
    model_awq.load_state_dict(model.state_dict())
    for i, layer in enumerate(model_awq.layers):
        for proj_name in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
            full_name = f"layer{i}.self_attn.{proj_name}"
            ql = q_layers_awq[full_name]
            deq_w = dequantize_tensor(ql.q_weight, ql.scales, ql.zeros, config.group_size)
            deq_w = deq_w / ql.quantizer.awq_scales.unsqueeze(0).clamp(min=1e-8)
            layer['self_attn'][proj_name].weight.data = deq_w
        for proj_name in ['gate_proj', 'up_proj', 'down_proj']:
            full_name = f"layer{i}.mlp.{proj_name}"
            ql = q_layers_awq[full_name]
            deq_w = dequantize_tensor(ql.q_weight, ql.scales, ql.zeros, config.group_size)
            deq_w = deq_w / ql.quantizer.awq_scales.unsqueeze(0).clamp(min=1e-8)
            layer['mlp'][proj_name].weight.data = deq_w

    with torch.no_grad():
        orig_out = model(test_input)
        gptq_out = model_gptq(test_input)
        awq_out = model_awq(test_input)

    gptq_out_err = (gptq_out - orig_out).abs().mean().item()
    awq_out_err = (awq_out - orig_out).abs().mean().item()

    print(f"  GPTQ Output MAE: {gptq_out_err:.6f}")
    print(f"  AWQ  Output MAE: {awq_out_err:.6f}")
    print(f"  Cosine(orig, gptq): {F.cosine_similarity(orig_out.flatten(), gptq_out.flatten(), dim=0).item():.6f}")
    print(f"  Cosine(orig, awq):  {F.cosine_similarity(orig_out.flatten(), awq_out.flatten(), dim=0).item():.6f}")

    # ---- 压缩统计 ----
    print("\n" + "=" * 40)
    print("Compression Statistics:")
    print("=" * 40)
    original_size = total_params * 4  # FP32 = 4 bytes
    quantized_size = total_params * config.bits / 8  # INT4 weights
    # 加上 scale 和 zero 的开销（每组 128 个权重需要 1 个 scale 和 1 个 zero）
    group_overhead = (total_params / config.group_size) * 4 * 2  # scale(zero) each FP32 * 2
    total_quantized = quantized_size + group_overhead
    print(f"  Original size:    {original_size/1024/1024:.1f} MB")
    print(f"  Quantized size:   {total_quantized/1024/1024:.1f} MB")
    print(f"  Compression ratio: {original_size/total_quantized:.1f}x")

    # ---- 端侧推理延迟模拟 ----
    print("\n" + "=" * 40)
    print("Simulated Edge Inference Latency:")
    print("=" * 40)
    # 模拟推理延迟（这里简化为多次运行的耗时对比）
    n_runs = 50
    with torch.no_grad():
        # FP32 baseline
        t0 = time.time()
        for _ in range(n_runs):
            _ = model(test_input)
        fp32_latency = (time.time() - t0) / n_runs * 1000  # ms

        # GPTQ INT4
        t0 = time.time()
        for _ in range(n_runs):
            _ = model_gptq(test_input)
        gptq_latency = (time.time() - t0) / n_runs * 1000

        # AWQ INT4
        t0 = time.time()
        for _ in range(n_runs):
            _ = model_awq(test_input)
        awq_latency = (time.time() - t0) / n_runs * 1000

    print(f"  FP32 latency: {fp32_latency:.1f} ms (baseline)")
    print(f"  GPTQ latency: {gptq_latency:.1f} ms ({fp32_latency/gptq_latency:.1f}x speedup)")
    print(f"  AWQ  latency: {awq_latency:.1f} ms ({fp32_latency/awq_latency:.1f}x speedup)")
    print("  (Note: speedup is limited as this is FP dequant→compute pathway;")
    print("   real NPU int4 matmul would show 3-4x speedup)")


def demo_quantization_theory():
    """
    Demo 3: 量化理论可视化（教学用）

    展示：
    - 不同量化位宽下的权重直方图
    - 量化误差与位宽的关系
    - GPTQ 的 Hessian 信息
    - AWQ 的 activation 分布和 scaling factor
    """
    print("\n" + "=" * 70)
    print("Demo 3: 量化理论分析")
    print("=" * 70)

    torch.manual_seed(42)

    # 创建一个简单的权重矩阵
    d_row, d_col = 256, 256
    W = torch.randn(d_row, d_col) * 0.1
    # 添加一些 outlier（模拟真实 LLM 权重）
    W[:4, :4] += torch.randn(4, 4) * 1.0

    print("\n--- 不同位宽量化对比 ---")
    for bits in [8, 4, 3, 2]:
        q_w, scales, zeros = quantize_tensor(W.clone(), bits, sym=True, group_size=-1)
        deq_w = dequantize_tensor(q_w, scales, zeros, group_size=-1)
        mse = ((deq_w - W) ** 2).mean().item()
        max_val = 2 ** (bits - 1) - 1
        levels = 2 ** bits
        print(f"  INT{bits}: {levels} levels, range [-{max_val}, {max_val}], MSE = {mse:.6f}")

    print(f"\n  FP32 baseline: levels = 2^23 ≈ 16M (significand), MSE = 0")

    print("\n--- GPTQ Hessian 分析 ---")
    # 模拟 Hessian 矩阵的结构
    calib_X = torch.randn(128, d_col)
    # 在某些通道上制造相关性（模拟真实输入的结构）
    calib_X[:, :32] *= 3.0  # 前 32 个通道是 "显著通道"
    H = calib_X.t() @ calib_X
    diag_H = torch.diag(H)

    print(f"  Hessian shape: {H.shape}")
    print(f"  diag(H) range: [{diag_H.min().item():.1f}, {diag_H.max().item():.1f}]")
    print(f"  diag(H) mean: {diag_H.mean().item():.1f}")
    # 显著通道
    sig_channels = (diag_H > diag_H.mean() * 2).sum().item()
    print(f"  Significant channels (diag > 2*mean): {sig_channels}/{d_col} ({100*sig_channels/d_col:.1f}%)")
    print(f"  这些通道会被 Act-Order 优先量化")

    print("\n--- AWQ Scaling Factor 分析 ---")
    # 模拟激活值分布
    act_stats = torch.zeros(d_col)
    act_stats[:32] = 5.0   # 前 32 通道有显著激活
    act_stats[32:] = 1.0   # 其余通道正常

    print(f"  Channel activation stats range: [{act_stats.min().item():.1f}, {act_stats.max().item():.1f}]")
    print(f"  Scaled channels (>3x mean): {(act_stats > 3).sum().item()}/{d_col}")

    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        scales = act_stats.pow(alpha)
        scales = scales / scales.sqrt().mean()
        W_scaled = W * scales.unsqueeze(0)
        q_W, _, _ = quantize_tensor(W_scaled, 4, sym=True, group_size=-1)
        W_restored = q_W / scales.unsqueeze(0).clamp(min=1e-8)
        mse = ((W_restored - W) ** 2).mean().item()
        print(f"  α={alpha:.2f}: scale_factor_range=[{scales.min().item():.2f}, {scales.max().item():.2f}], MSE={mse:.6f}")

    print("\n  观察：")
    print("  - α=0 → 无缩放（等于普通量化），MSE 最高")
    print("  - α 增大 → 显著通道被放大保护 → MSE 逐步降低")
    print("  - α=1 → 过度缩放 → 非显著通道被压缩 → MSE 可能反弹")
    print("  - 最优 α 在 0.3-0.7 之间，这正是 AWQ 网格搜索的原因")


# =============================================================================
# 第六部分：主入口
# =============================================================================

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════════╗
║     GPTQ & AWQ 量化算法教学实现                                    ║
║     面向端侧大模型部署 (7B → 4B 参数压缩)                          ║
╚══════════════════════════════════════════════════════════════════╝
    """)

    # Demo 1: 单层对比
    demo_single_layer()

    # Demo 2: 完整 Transformer 模型
    demo_mini_transformer()

    # Demo 3: 理论分析
    demo_quantization_theory()

    print("\n" + "=" * 70)
    print("全部 Demo 完成！")
    print("=" * 70)
    print("""
关键 Takeaway:
  1. GPTQ 适合: 追求极致精度的场景，需要 Hessian 计算（稍慢）
  2. AWQ  适合: 快速部署场景，2-3x faster calibration，精度相当
  3. 两种方法都是 W4A16（权重量化INT4，激活保持FP16）
  4. 实际部署需要配合推理引擎（TensorRT-LLM/vLLM/llama.cpp）
  5. 对于 7B→4B 的场景，建议剪枝+蒸馏后再做 INT4 量化
    """)
