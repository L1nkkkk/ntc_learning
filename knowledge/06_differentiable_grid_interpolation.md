# 06 · Feature Grid 的可微插值 (Differentiable Feature Grid Interpolation)

## 1. 数学定义

对于第 \(\ell\) 级分辨率为 \(G_\ell \times G_\ell\)、特征通道数为 \(C_g\) 的二维可学习参数网格 \(\mathbf{G}^{(\ell)} \in \mathbb{R}^{G_\ell \times G_\ell \times C_g}\)，归一化坐标 \((x, y) \in [-1, 1]^2\)（对应像素中心 \(u = (p_x + 0.5)/W,\ x = 2u-1\)）线性映射至连续网格坐标：

\[
\mathbf{g} = \frac{\mathbf{x}+1}{2}(G_\ell - 1), \qquad (i_{0x}, i_{0y}) = \mathrm{clamp}(\lfloor \mathbf{g} \rfloor, 0, G_\ell - 2), \qquad (f_x, f_y) = \mathbf{g} - (i_{0x}, i_{0y})
\]

四个邻域角点的双线性权重与插值特征向量为：

\[
w_{00} = (1-f_x)(1-f_y),\quad w_{10} = f_x(1-f_y),\quad w_{01} = (1-f_x)f_y,\quad w_{11} = f_x f_y, \qquad \sum w_{ab} = 1
\]
\[
\mathbf{z}^{(\ell)} = w_{00}\mathbf{G}_{i_{0y},i_{0x}}^{(\ell)} + w_{10}\mathbf{G}_{i_{0y},i_{0x}+1}^{(\ell)} + w_{01}\mathbf{G}_{i_{0y}+1,i_{0x}}^{(\ell)} + w_{11}\mathbf{G}_{i_{0y}+1,i_{0x}+1}^{(\ell)}
\]

反向传播时，损失函数 \(\mathcal{L}\) 对四邻域格点特征的梯度按完全相同的双线性权重线性分配：

\[
\frac{\partial \mathcal{L}}{\partial \mathbf{G}_{i_{0y}+b,\, i_{0x}+a}^{(\ell)}} \mathrel{+}= w_{ab} \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(\ell)}}
\]

## 2. 直观含义

Feature Grid 本质上是一张“可训练的、支持连续坐标反传的多通道潜特征纹理”。正因为双线性插值是关于网格节点值的**线性凸组合**：
- **局部稀疏性**：任意单次采样点只触达及修改每层最多 4 个格点，更新高度局部化，因此网格可以用远高于 MLP 的学习率（`grid_lr_mult = 10.0`）快速拟合局部高频；
- **非严格带限性（参见 `ERRATA.md §E-1`）**：双线性滤波等价于三角形核卷积（频域响应 \(\mathrm{sinc}^2\)，存在旁瓣与混叠），它为下游 MLP 提供分片双线性的连续输入，而不对最终输出施加刚性 Nyquist 带限。

## 3. 在 NTC 中对应的具体环节

- **SIGGRAPH 2023 NTC (§4.1–§4.2) & RTXNTC SDK v0.10.1 (`FeatureGridDevice.h`, `FeatureGridMath.cpp`, `RegressionKernels.h`)**：
  - 高分辨率特征网格 \(G_{\mathrm{high}}\) 直接使用 4 邻域双线性插值；
  - 低分辨率特征网格 \(G_{\mathrm{low}}\) 在原版 SDK 中则将周围 4 个采样点直接**展开拼接**（而非插值求和）作为高频局部梯度感知输入；
  - SDK 前向使用 `index_select` 类整数地址查表，训练阶段通过 CUDA kernel 原子累加梯度至格点。
- **EXP-003 教学简化模型**：`FeatureGrid2D` 统一对每层使用确定的 `index_select` 双线性插值（避免 `F.grid_sample` CUDA 原子操作的非确定性），以清晰展示四邻域插值与反传分摊机制。

## 4. 与其他知识节点的关联

- 产生的拼接输出进入 [04 · 潜在空间](04_latent_space.md) 作为 [07 · 多输出 MLP](07_multi_output_mlp.md) 的输入；
- 权重分配公式直接决定 [09 · 自动微分与计算图](09_autodiff_and_computation_graph.md) 第 10 步中“四邻域梯度如何回写 Feature Grid”。

## 5. 对应源码位置

- `ntc_lab/src/ntc_lab/models/grid.py`：`FeatureGrid2D`（`index_select` 确定性实现）与文档注释说明。
- `ntc_lab/src/ntc_lab/pbr_train.py`：`trace_single_iteration_model_d()`（Step 2–4 正向坐标/四邻域权重，Step 10 格点梯度与 Adam 更新增量）。

## 6. 对应实验与交互入口

- **勘误关联**：`ntc_lab/reports/exp002/ERRATA.md §E-1 / E-2`。
- **交互教学页面**：`ntc_explainer.html` Step 2–4 **UV → Feature Grid → 4 Corners & Bilinear Weights**，可拖动 UV 位置实时查看 `fx, fy`、`w00..w11` 及 4 个真实角点特征矩阵的逐维插值计算与反向梯度分配。
