# 01 · 多通道函数表达 (Multi-Channel Vector-Valued Field)

## 1. 数学定义

一组已对齐的 PBR 材质贴图集合（Albedo、Normal、Roughness、Metallic、AO、Height）可统一视为定义在归一化纹理坐标域 \(\Omega = [0, 1)^2\)（网络输入映射到 \([-1, 1]^2\)）上的向量值函数：

\[
\mathbf{f}: [-1, 1]^2 \longrightarrow \mathbb{R}^C, \qquad \mathbf{f}(x, y) = \big(f_1(x,y), f_2(x,y), \dots, f_C(x,y)\big)^\top
\]

在离散分辨率 \(H \times W\) 上，该集合构成三维张量 \(\mathcal{T} \in [0, 1]^{H \times W \times C}\)，其第 \(k\) 个语义贴图 \(M_k\) 占据连续通道切片 \([s_k, s_k + c_k)\)。不同分量带有截然不同的物理语义与色彩空间约定：
- **Albedo** (\(c=3\))：经精确 IEC 61966-2-1 `sRGB ↔ Linear` 降采样，在 `[0,1]^3` sRGB 编码（与 RTXNTC `dstRgbColorSpace=sRGB` 及 BC1/BC7 UNORM_SRGB 对齐）。
- **Normal** (\(c=3\))：切线空间单位向量 \(\mathbf{n}=(n_x,n_y,n_z)^\top \in \mathbb{S}^2\)，经 `(n+1)/2` 编码至 `[0,1]^3`，重采样时先反解到 `[-1,1]^3` 做区域均值再**单位归一化**（确保不引入长度衰减偏差）。
- **标量物理属性** (\(c=1\))：Roughness / Metalness / AO / Height，保持 Linear `[0,1]` 绝对值域，禁止逐通道 min-max 拉伸。

## 2. 直观含义

传统图形管线将 Albedo、Normal、Roughness 视作“互不相关的独立图片”，各自单独压缩存储；**多通道函数表达**则将它们视为“同一个表面物理位置 \((u, v)\) 上共生的多维材质状态向量”。一旦材料局部存在砖缝、木纹、划痕或锈蚀，这 \(C\) 个通道往往在同一空间坐标上发生协同变化。

## 3. 在 NTC 中对应的具体环节

- **SIGGRAPH 2023 NTC (§3.1, §4)**：把同一材质集合的所有 mip 纹理打包为最多 `NTC_MAX_CHANNELS = 16` 个连续通道，在单一训练样本中同时输出全部通道。
- **RTXNTC SDK v0.10.1 (`TextureSet.cpp`, `InferenceConstants.h`)**：通过 `TextureMetadata` 记录各贴图在 `0..15` 通道中的 `firstChannel / numChannels` 与色彩空间转换（sRGB/HLG/Linear）。
- **EXP-003 模型**：`MaterialSet.tensor` 将实际存在的贴图打包为 `[H, W, C]` 张量，同时严格不补齐不存在的通道。

## 4. 与其他知识节点的关联

- 通道间的协同变化程度由 [02 · 联合信息熵与互信息](02_joint_entropy_and_mutual_information.md) 与 [03 · PCA、SVD 与低秩近似](03_pca_svd_low_rank.md) 量化；
- 向量函数 \(\mathbf{f}(x,y)\) 的压缩本质即先将其映射到低维 [04 · 潜在空间](04_latent_space.md) \(\mathbf{z}(x,y)\)，再通过 [07 · 多输出 MLP](07_multi_output_mlp.md) 联合解码。

## 5. 对应源码位置

- `ntc_lab/src/ntc_lab/data/pbr.py`：`MapSpec`、`MaterialSet`、`process_raw_material()`、`srgb_to_linear()`、`make_synthetic_control()`。
- `ntc_lab/src/ntc_lab/pbr_metrics.py`：`evaluate_pbr_reconstruction()`（分语义评估 sRGB/Linear PSNR、Normal 测地角误差与向量长度偏差）。

## 6. 对应实验与交互入口

- **实验配置**：`ntc_lab/configs/exp003_pbr.yaml`（`dataset` 阶段生成的 `dataset_manifest.csv` 与 `tensor_shapes.csv`）。
- **交互教学页面**：`ntc_explainer.html` 第 1 阶段 **PBR Textures & Channel Tensor**，可切换 4 组真实材质与 UV 采样位置，同步查看 `T(u,v)` 真实像素通道值。
