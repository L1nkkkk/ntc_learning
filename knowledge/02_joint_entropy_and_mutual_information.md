# 02 · 联合信息熵与互信息 (Joint Entropy & Mutual Information)

## 1. 数学定义

对于两个像素级采样随机变量 \(X_i, X_j \in [0, 1]\)（对应同一 \((u, v)\) 位置的第 \(i, j\) 个材质通道），将其均匀离散为 \(B\) 个直方图区间得到经验联合概率 \(p(x, y)\) 与边缘概率 \(p(x), p(y)\)。其边缘熵、联合熵与互信息（单位：bits）定义为：

\[
H(X_i) = -\sum_{x} p(x)\log_2 p(x), \qquad H(X_i, X_j) = -\sum_{x,y} p(x,y)\log_2 p(x,y)
\]
\[
I(X_i; X_j) = H(X_i) + H(X_j) - H(X_i, X_j) = D_{\mathrm{KL}}\big(p(x,y)\,\|\,p(x)p(y)\big) \ge 0
\]

由于有限样本插件估计会**低估**联合熵（从而**高估**互信息），本实验对直方图插值估计施加 **Miller–Madow 有限样本偏差修正**：

\[
\hat{I}_{\mathrm{MM}}(X_i; X_j) = \hat{I}_{\mathrm{plugin}}(X_i; X_j) - \frac{(k_{xy}-1)-(k_x-1)-(k_y-1)}{2 N \ln 2}
\]

其中 \(k_{xy}, k_x, k_y\) 为非零支集箱数，\(N = H \cdot W\)。同时使用基于 \(k\)-NN（`k=5`）的 **KSG 连续估计器** 交叉验证，并对比 \(B \in \{32, 64, 128\}\) 的分箱敏感性（固定物理域 `[0,1]` 不做 min-max 拉伸，因而窄动态范围通道有效箱数较少、熵值偏低，均通过归一化互信息 \(\mathrm{NMI} = I/\sqrt{H_x H_y}\) 一并记录）。

## 2. 直观含义

- **Pearson 相关系数 \(r_{ij}\)** 只能捕捉通道之间的**线性比例关系**；对于非线性耦合（例如“暗裂缝处高低突变、高光泽与中灰粗糙度形成非单调映射”或控制组 `ctrl_nonlinear_rel` 中的正交余弦谐波 \(\cos(2\pi k s_0)\)），Pearson \(r \approx 0\)，但 \(I(X_i; X_j)\) 依然显著高于零。
- 互信息度量“已知通道 \(X_i\) 的取值后，关于通道 \(X_j\) 的不确定性减少了多少比特”，理论上界定了联合编码比各自独立编码最多可节省的边缘香农熵 \(I(X_1,\dots,X_C)\)。

## 3. 在 NTC 中对应的具体环节

- 说明“为什么多张 PBR 贴图在像素语义上并非独立信源”：高互信息意味着在给定空间潜在向量 \(\mathbf{z}(u,v)\) 下，不同材质通道存在共享条件结构，MLP 无需在潜在空间中为每个通道保留完全独立的信息槽。
- 但 **EXP-003-B 同时检验关键边界**：统计互信息高（全局边缘联合分布相关）**不必然**在有限容量神经网络上自动转化为压缩增益——若非线性映射过于高频振荡（如 `ctrl_nonlinear_rel` 中的高频谐波），小容量 MLP 反而更难同时拟合多个高频分叉目标。

## 4. 与其他知识节点的关联

- 对比线性的 [03 · PCA、SVD 与低秩近似](03_pca_svd_low_rank.md)（仅利用二阶协方差）与 [04 · 潜在空间](04_latent_space.md)（MLP 可利用高阶非线性依赖）；
- 为 [05 · 参数共享](05_parameter_sharing.md) 中 `Model D` 相对 `Model A` 的实际增益提供先验统计预测变量。

## 5. 对应源码位置

- `ntc_lab/src/ntc_lab/analysis/pbr_stats.py`：`mutual_information_hist()`（Miller-Madow）、`mutual_information_ksg()`（cKDTree + `digamma`）、`analyze_material_statistics()`。
- `ntc_lab/src/ntc_lab/data/pbr.py`：`make_synthetic_control()`（`ctrl_high_corr`、`ctrl_nonlinear_rel`、`ctrl_indep_matched` 三类合成控制组）。

## 6. 对应实验与交互入口

- **实验**：`EXP-003 stats` 阶段（`stats_summary.csv`, `stats_mi_sensitivity.csv`）与 `EXP-003-B`（`corr_vs_gain.csv`）。
- **图表**：`fig03_correlation_matrices.png`（Pearson vs MI vs Sobel 梯度相关性对照）与 `fig07_correlation_vs_joint_gain.png`。
