# 03 · PCA、SVD 与低秩近似 (PCA, SVD & Low-Rank Approximation)

## 1. 数学定义

将空间展平并去均值后的材质数据矩阵记为 \(\mathbf{X} \in \mathbb{R}^{N \times C}\)（\(N = HW\)）。其薄奇异值分解（SVD）为：

\[
\mathbf{X} = \mathbf{U} \mathbf{\Sigma} \mathbf{V}^\top, \qquad \mathbf{\Sigma} = \mathrm{diag}(\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_C \ge 0)
\]

Eckart–Young–Mirsky 定理指出，对任意秩 \(k < C\)，最优 Frobenius 范数低秩近似为截断 SVD：

\[
\hat{\mathbf{X}}_k = \mathbf{U}_{:, :k} \mathbf{\Sigma}_{:k, :k} \mathbf{V}_{:, :k}^\top + \mathbf{1}\boldsymbol{\mu}^\top, \qquad \|\mathbf{X} - \hat{\mathbf{X}}_k\|_F^2 = \sum_{i=k+1}^{C} \sigma_i^2
\]

累计解释方差比（CEV）为 \(\mathrm{CEV}(k) = \frac{\sum_{i=1}^{k}\sigma_i^2}{\sum_{i=1}^{C}\sigma_i^2}\)。注意在异质通道上需同时计算两种 SVD：
1. **居中物理方差 SVD**：直接反映各通道在 L2 PSNR 中的真实误差权重；
2. **标准化相关矩阵 SVD**：消除 Albedo 宽动态范围（方差大）掩盖 Roughness/AO（窄区间）的影响。

当结合空间降采样时，即得到传统线性空间降维基线 **`pca_linear_u8`**：仅存储低分辨率主成分系数图 \(\mathbf{Z}_{\mathrm{ds}} \in \mathbb{R}^{r \times r \times k}\) 与线性基 \(\mathbf{V}_{:k} \in \mathbb{R}^{k \times C}\)，解码通过双线性上采样接矩阵乘法完成。

## 2. 直观含义

PCA/SVD 回答一个最基础的基准问题：**如果禁止非线性神经网络解码，只允许用一张“线性投影基底”把 \(C\) 个通道压到 \(k\) 个正交特征通道，会损失多少信息？** 如果真实 PBR 材质连全局线性 PCA 在 \(k=3\) 或 \(k=4\) 就能解释 >95% 方差，则多通道线性相关性已极强；反之，若不同区域遵循不同的局部映射规则，线性基底会快速失效，必须依赖非线性的局部 MLP 解码器。

## 3. 在 NTC 中对应的具体环节

- **理论对照基准**：`Model D` 若退化为单层线性无激活 head，且特征维度设为 \(k\)，其本质即“可训练的双线性插值低秩潜在网格 + 全局线性投影”（对应传统基线中的 `grid_linear_multi`）。
- **实验对比**：`EXP-003` 将 `pca_linear_u8`（空间降采样 + SVD 截断 + uint8 量化）和 `grid_linear_multi`（可微低分网格 + 纯线性层）作为严格基线，直接剥离“**线性跨通道相关性**”与“**MLP 非线性条件解码能力**”的各自贡献。

## 4. 与其他知识节点的关联

- 线性低秩瓶颈正是引入 [04 · 潜在空间](04_latent_space.md) 与 [07 · 多输出 MLP](07_multi_output_mlp.md) 非线性解码的直接动因；
- 特征空间几何相关性补充了 [02 · 联合信息熵与互信息](02_joint_entropy_and_mutual_information.md) 中的非参数视角。

## 5. 对应源码位置

- `ntc_lab/src/ntc_lab/analysis/pbr_stats.py`：`analyze_material_statistics()` 第 4 节（居中与标准化双口径 SVD + rank-\(k\) PSNR）。
- `ntc_lab/src/ntc_lab/codecs/pbr_baselines.py`：`run_pca_linear_at_budget()` 与 `build_grid_linear_multi()`。

## 6. 对应实验与交互入口

- **实验数据**：`stats_pca.csv` 与 `baselines_rd.csv` 中的 `pca_linear_u8` / `grid_linear_multi`。
- **图表**：`fig02_channel_distributions_pca.png`（奇异值衰减、CEV 曲线、rank-\(k\) 重建 PSNR）与 `fig05_rd_curves_arch_vs_baselines.png`。
