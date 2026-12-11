# 08 · 多目标损失与梯度竞争 (Multi-Objective Loss & Gradient Competition)

## 1. 数学定义

设材质共有 \(M\) 张语义贴图 \(\{M_m\}_{m=1}^M\)（总通道数 \(C = \sum_m c_m\)），每个通道的均方重建损失为 \(\ell_c = \frac{1}{N}\sum_{i=1}^N (\hat{y}_{i,c} - y_{i,c})^2\)。总损失定义为加权和：

\[
\mathcal{L}(\theta) = \sum_{m=1}^{M} \mathcal{L}_m(\theta), \qquad \mathcal{L}_m(\theta) = \frac{1}{C}\sum_{c \in M_m} w_c \ell_c
\]

本实验对比两种权重方案：
- **`uniform_channel`**（原版 NTC 论文 Eq. 1 默认）：\(w_c \equiv 1\)，3 通道 Albedo/Normal 天然获得单通道 Roughness/AO/Height 的 3 倍总权重；
- **`equal_map`**（按贴图均等加权）：\(w_c = \frac{C}{M \cdot c_m}\)，使单通道物理属性与 3 通道属性在总目标中各占 \(1/M\)。

对于任意共享参数子集 \(\theta_{\mathrm{shared}}\)（共享 Grid 或共享 MLP），总梯度为各贴图梯度之和 \(\mathbf{g}_{\mathrm{total}} = \sum_{m=1}^M \mathbf{g}_m\)，其中 \(\mathbf{g}_m = \nabla_{\theta_{\mathrm{shared}}} \mathcal{L}_m\)。任意两张贴图之间的**梯度竞争程度**由成对梯度余弦相似度与梯度范数比刻画：

\[
\cos(\mathbf{g}_m, \mathbf{g}_n) = \frac{\langle \mathbf{g}_m, \mathbf{g}_n \rangle}{\|\mathbf{g}_m\|_2 \|\mathbf{g}_n\|_2} \in [-1, 1]
\]

当 \(\cos(\mathbf{g}_m, \mathbf{g}_n) < 0\) 时，改进贴图 \(m\) 的一阶下降方向会直接**恶化**贴图 \(n\) 的损失（梯度冲突）；当主导贴图的 \(\|\mathbf{g}_m\|_2\) 远大于弱势贴图时，优化步长被主导通道劫持。

## 2. 直观含义

将 Albedo、Normal、Roughness 塞入同一个潜在空间和网络中训练，本质上是一个**多任务学习（Multi-Task Learning）**问题。
- 如果多张贴图在同一位置需要一致的特征突变（协同），它们的梯度方向接近正相关（\(\cos > 0\)），互相帮忙把关键纹理边缘刻画得更清楚；
- 反之，若两个贴图相互独立甚至局部变化互相正交/矛盾（例如 Albedo 几乎平坦而 Normal 有锐利高频划痕，或窄幅 Roughness 梯度被宽动态范围 Albedo 淹没），共享网络就会发生“通道抢座位”，造成联合表达只改善部分通道而损害另一些通道。

## 3. 在 NTC 中对应的具体环节

- **SIGGRAPH 2023 NTC (§4.3, Eq. 1)**：原版论文报告了按均等通道误差加权的标准 L2 目标；RTXNTC SDK (`RegressionKernels.h`) 支持配置 per-channel loss weight 及法线/色彩空间专属误差尺度。
- **EXP-003 诊断体系**：`pbr_train.py` 不仅追踪每个贴图各自的收敛曲线 `loss_<map>`，还在训练末期使用 `torch.autograd.grad` 对每张贴图分别求导，精确记录共享网格与共享 MLP 上的逐贴图梯度 L2 范数及成对梯度余弦矩阵；并通过 `loss_ablation` 阶段直接对比 `uniform_channel` vs `equal_map`。

## 4. 与其他知识节点的关联

- 竞争直接发生在 [05 · 参数共享](05_parameter_sharing.md) 构建的共享 Grid（[06 · 可微插值](06_differentiable_grid_interpolation.md)）与共享 [07 · 多输出 MLP](07_multi_output_mlp.md) 上；
- 梯度分解与回传的具体力学过程在 [09 · 自动微分与计算图](09_autodiff_and_computation_graph.md) 中通过单步追踪展开验证。

## 5. 对应源码位置

- `ntc_lab/src/ntc_lab/pbr_metrics.py`：`compute_map_loss_weights()` 与 `evaluate_pbr_reconstruction()`（分贴图全指标报告，拒绝用单一平均 PSNR 掩盖个别通道退化）。
- `ntc_lab/src/ntc_lab/pbr_train.py`：`_measure_per_map_gradients()`、`train_pbr_model()`。

## 6. 对应实验与交互入口

- **实验**：`loss_ablation` 阶段（`loss_ablation_trials.csv`）、`rdmain` 梯度余弦记录，以及 `fig08_loss_competition_and_gradients.png`。
- **交互教学页面**：`ntc_explainer.html` Step 8–9 中的“逐贴图向潜向量 \(\mathbf{z}\) 回传梯度分量对比柱状图”。
