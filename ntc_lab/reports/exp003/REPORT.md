# EXP-003：多通道 PBR 材质联合神经表达

> 平台：`ntc_lab`（本仓库）。本阶段严格围绕原版 NVIDIA NTC 算法理解与可复现基线建设展开，暂不引入低比特量化感知训练（QAT）、高低双分辨率编码特征或实时着色器集成。
> 数字来源：`ntc_lab/runs/exp003_pbr/`（逐 trial 归档）与 [rdmain_trials.csv](rdmain_trials.csv)、[rd_summary.csv](rd_summary.csv)、[baselines_rd.csv](baselines_rd.csv)、[factorial_gains.csv](factorial_gains.csv)、[corr_vs_gain.csv](corr_vs_gain.csv)、[stats_summary.csv](stats_summary.csv)、[exp003c_trace.json](exp003c_trace.json)。
> EXP-001 与 EXP-002 的代码、配置及归档保持完好未覆盖；EXP-002 的 8 项理论/数值修正已独立归档于 [ERRATA.md](../exp002/ERRATA.md)。

**阅读约定（贯穿全文）**：每条结论显式标注其证据性质，严禁混淆实测与推论：

| 标注 | 含义 |
|---|---|
| **【事实】** | 本实验直接测得的数值或可由归档文件逐行复查的客观记录 |
| **【推导】** | 从数学定义、几何性质或信息论公式严格推出的命题 |
| **【解释】** | 与文献及梯度/频谱诊断一致的机制分析（非单因子因果证明） |
| **【假设】** | 尚未在本阶段完成隔离实验验证、须留待 EXP-004 检验的推论 |

---

## 摘要与核心研究问题回答

本实验研究的核心问题是：**为什么多张 PBR 材质纹理可以通过共享的 Feature Grid 和 MLP 进行联合表达？联合表达与独立表达之间究竟有什么区别？**

基于 9 组真实 CC0 1.0 PBR 材质、3 组受控合成多通道信号、`2×2` 因子分解四族神经架构（`Model A_equal / A_prop / B / C / D`）、6 组传统/解析基线，以及 `150` 次超参扫参 + `510` 次三报告种子主训练 + 损失消融 + `3×` 延长训练 + `512²` 抽检 + 单步精确计算图追踪，主要发现如下：

1. **【事实】联合表达的存储与保真度收益几乎全部来自“共享 Feature Grid”，而非“共享 MLP 权重”**：在 `2×2` 因子分解实验中（[factorial_gains.csv](factorial_gains.csv)），保持独立解码器仅共享潜在网格的 `Model B` 相对完全独立基线 `Model A_prop` 带来 **`+0.45 dB` 至 `+3.06 dB`**（9 组真实材质，`2–16 bpp`）的稳定增益；反之仅共享条件 MLP 而保留独立网格的 `Model C` 收益接近零甚至微负（**`-0.96 dB` 至 `+0.50 dB`**，多为 `-0.01` 至 `-0.41 dB`）。在共享网格基础上进一步合并为共享多输出 MLP（`Model D`）还可再增 **`+0.08` 至 `+1.22 dB`**（典型 `+0.1`–`+0.7 dB`），且单次训练耗时从 `Model A_prop` 的 `9.38 s` 降至 `3.56 s`（`2.6×` 加速）。
2. **【事实】联合表达对独立表达存在清晰的边界与反例**：在 `wood_098`、`stone_paving070`、`metal_plates013` 的 `[2, 4, 8, 16, 24] bpp` 全曲线及 `brick_092`、`composite_rusty_metal`、`fabric_084`、`leather_037`、`ground_068`（`8 bpp`）上，`Model D` 在全部 `3/3` 配对种子上一致优于 `Model A_prop`（`+0.55` 至 `+3.60 dB`）。但在 10 通道复合材质 `composite_planks037a @ 24 bpp` 上，`Model D` 平均低于 `Model A_prop` **`-0.390 dB`**（3 个配对种子一致为负：`[-0.102, -0.869, -0.200]`），同时该 1500 步预算下 `albedo_psnr` 下降 `-1.86 dB`、法线平均角度误差增大 `+0.55°`。
3. **【事实】高通道互信息（含纯非线性耦合）决定共享网格增益，空间无关通道无联合压缩收益**：在人工控制组上（[corr_vs_gain.csv](corr_vs_gain.csv)），强线性相关组 `ctrl_high_corr` 获益 `+6.78 / +9.23 / +13.10 dB`（`4/8/16 bpp`，网格梯度余弦 `+0.913`）；零线性相关、PCA 失效的纯非线性谐波组 `ctrl_nonlinear_rel`（跨贴图 Pearson `|r| = 3.9×10⁻¹¹`、线性 `PCA k=3` 仅 `17.74 dB`、互信息 `3.45 bits`）在 `Model D` 下仍比最强独立基线高出 **`+4.36 / +6.70 / +9.83 dB`**（相对 `A_prop` 为 `+4.95 / +7.59 / +12.51 dB`，网格梯度余弦 `+0.372`）；而边缘分布完全相同但空间独立的 `ctrl_indep_matched`（`MI = 0.045 bits`）在 `8 bpp` 上反降 **`-0.196 dB`**（`3/3` 种子为负，梯度余弦 `-0.125`），`3×` 延长至 `4500` 步后仅持平（`30.70 vs 30.69 dB`）。
4. **【事实】联合表达不是“帕累托免费午餐”，不同材质通道间存在显式 MSE 尺度主导与梯度竞争**：在 `leather_037 @ 8 bpp` 上，`Model D` 使总 `channel_weighted_psnr` 提升 `+1.19 dB`（`height +1.33 dB`），却因 `height_mse = 0.0117` 比 `albedo_mse = 0.000002` 大约 **`6000×`** 而导致 `albedo_psnr` 从 `57.62 dB` 暴跌 `-5.29 dB` 至 `52.33 dB`（`macro_map_psnr -0.80 dB`）；在 `metal_plates013` 全预算上，`Model D` 大幅改善低动态/弱关联的 `metalness`（`+3.36` 至 `+7.18 dB`），但法线平均角度误差同步恶化 `+0.66°` 至 `+1.46°`（`24 bpp: 1.65° → 3.11°`，网格梯度余弦 `-0.041`）。
5. **【事实】同码率线性对照 vs 未量化 `fp32` 与真实硬件 BCn 边界**：在相同 `8 bpp` 附近，`Model D` 的总 `channel_weighted_psnr` 在 `6/9` 真实材质上优于 `uint8` 线性降维基线 `pca_linear_u8`（高出 `0.70–3.04 dB`，例如 `stone_paving070: 26.92 vs 25.91 dB`、`brick_092: 33.15 vs 30.12 dB`），且在全部 `9/9` 真实材质上显著优于 `grid_linear_multi`（`+1.68` 至 `+7.11 dB`）；仅在高频细纹主导的 `wood_098 / fabric_084 / leather_037` 上，得益于 8-bit 元素密度更高（`4×` 标量数）且高分辨率格点未经过神经网络容量摊分，`pca_linear_u8` 略高 `0.20–1.26 dB`。然而与实际硬件块压缩 `BCn`（`bcn_high / bcn_medium / bcn_packed`，`20–32 bpp`）相比，本阶段不带量化的 **`fp32` 简化模型**在 `24 bpp` 工作点仍落后 `11.5–13.5 dB`——这精确印证了原版 NTC 必须依靠 **4-bit 网格 + INT8/FP8 MLP + 高低双网格 + 位置编码** 才能打入 `1–5 bpp` 高性价比工作区。

---

## 1. 原版 NTC 论文与 RTXNTC SDK 技术对照要点

本阶段首先系统梳理了原版论文（SIGGRAPH 2023 §3–§7, Appendix D/I）、NVIDIA 官方开源核心库 `third_party/RTXNTC/`（`v0.10.1 BETA`, commit `a8dca629`）及其技术文档，完整技术映射、公式溯源与源码行号索引见 **[docs/ntc_reference.md](../../../docs/ntc_reference.md)**。下表集中标明三者的结构边界，防止将教学简化模型的 `fp32` 实测曲线误解为完整 NVIDIA NTC 的最终压缩性能：

| 技术维度 | 原版论文（SIGGRAPH 2023） | NVIDIA RTXNTC SDK v0.10.1 (`a8dca629`) | EXP-003 教学简化模型（`ntc_lab`） |
|---|---|---|---|
| **多通道数据组织** | `T ∈ R^{w×h×c}` 统一张量 + 完整 mip 链（§4, Appendix I Eq. 1） | 偶数对齐最多 16 ch (`TextureSet.cpp:85`)；每通道内部按 `[min, max]` 仿射缩放进 `[0,1]`，并在计算 L2 损失前反归一化保留物理尺度（`TextureSet.cpp:1992-2046`） | 单尺度 `H×W×C` 张量（`256²` / `512²`）；`Albedo(sRGB)`、`NormalGL([-1,1]→[0,1])`、Linear 标量通道；不做逐通道 min-max 拉伸 |
| **Feature Grid 结构** | 多级金字塔 `G₀^j + G₁^j`；高分辨率 `G₀` 取 4 邻域拼接 (`4C₀`) 由 MLP 学习插值（§4.3.1, Fig. 4c） | 多级 `(highRes, lowRes)`；**高低层均改为标准双线性插值**，从 `[0,1]` 线性映射至 `[-1,1]`（`FeatureGridDevice.h:33-97`） | 多分辨率 `FeatureGrid2D`（精确双线性采样），暂不实现 `G₀+G₁` 双网格隔离或完整 mip 链（留待 EXP-004） |
| **位置编码与 MLP** | 8×8 周期瓦片 12D 三角波 + LOD；2 隐藏层 `64→64`，`hardGELU`（§4.3.2–§4.4） | 固定 `48 → 64 → 48 → 32 → 16`（3 隐藏层、`ActHGELUClamp`）；前 12D 三角波 + `positionLod` + 补零（`MlpDesc.h:20-99`） | **主对照 `A–D` 不加位置编码**，使用 2 隐藏层 ReLU MLP，专用于隔离“共享 Grid vs 共享 MLP”的联合表达净效应 |
| **特征/权重精度** | `G₀` 2/4-bit、`G₁` 4-bit + STE 噪声 + 最后 5% 冻结（§4.2, Table 2） | 固定 4-bit `BGRA4` latent；95% 步冻结网格，96% 切 FP8、98% 切 Int8 QAT（`TextureSet.cpp:1365-1491`） | **全浮点 `fp32`**（刻意剥离量化误差与 QAT 动态），按 `bpp = 8·TotalBytes/(H·W)` 同时报告理论值与 `.npz` 实际载荷 |
| **训练优化** | 定制融合 CUDA 核，250k 步，`grid_lr=0.01, net_lr=0.005`（§5.1） | 单核融合前向-反向传播，100k 步，`grid_lr=0.1` (`20×` `net_lr=0.005`)（`RegressionKernels.h:92-296`） | PyTorch 确定性 CUDA 训练，`1500` 步（`3×=4500` 步复核），`grid_lr = 10× net_lr`，导出完整梯度诊断与单步计算图 |

---

## 2. 真实 PBR 材质数据集与合成控制组

### 2.1 数据来源、许可证与预处理规范

**【事实】** 数据构建代码位于 `ntc_lab/src/ntc_lab/data/pbr.py`，所有原始贴图保留于 `datasets/pbr_exp003/raw/`（来源涵盖 ambientCG、Poly Haven 与 RTXNTC/FNTC 公开 CC0 资产），严禁使用渲染截图替代原始材质贴图，亦不伪造原始资产中不存在的通道（如无金属度的木/石/砖/布/皮革不强行补 0 充数）。

预处理严格遵循物理色彩与几何约定（[dataset_manifest.csv](dataset_manifest.csv)、[tensor_shapes.csv](tensor_shapes.csv)）：
1. **Base Color / Albedo（RGB）**：保持 **sRGB** 编码语义用于计算与指标评估；重采样下采样至 `512²` / `256²` 时，先经精确分段 `srgb_to_linear` 变换至线性光空间执行精确面积平均（box averaging），再经 `linear_to_srgb` 映射回 sRGB（单元测试 `test_srgb_linear_roundtrip` 往返误差 `< 1e-12`）。
2. **Normal（切线空间 RGB）**：全部统一为 **OpenGL 约定（NormalGL：`+X` 右、`+Y` 上、`+Z` 朝外）**；原始为 DirectX 约定的 `stone_paving070` 与 `metal_plates013` 在预处理阶段显式翻转 G 通道（`y ← 1 - y`）。重采样前后均映射回 `[-1, 1]³` 执行显式单位长度归一化 \(n \leftarrow n / \|n\|_2\) 后再写回 `[0, 1]³`；全部 9 组材质在 `256²` 处理后实测 `normal_post_norm_max_dev ≤ 2.22×10⁻¹⁶`。
3. **Scalar 属性（Roughness / Metalness / AO / Height）**：保持原始线性 `[0, 1]` 物理量纲（支持 `uint8` 与 `uint16` 原始置换贴图），**禁止对各通道独立做 min-max 拉伸**，确保不同材质间高/低动态物理属性（例如 `leather_037` 低对比度 Albedo vs 全量程 Height）在训练损失中保留真实权重差异。

| 材质 ID | 类别 | 来源与资产编号 | 许可证 | 原始尺寸 | 贴图组成（按通道顺序） | 256² 张量形状 | 原始 u8 体积 |
|---|---|---|---|---|---|---|---|
| `wood_098` | 木材 | ambientCG `Wood098` | CC0 1.0 | 1024² | `albedo(3), normal(3), roughness(1), height(1)` | `(256, 256, 8)` | `512 KB` |
| `stone_paving070` | 石材 | ambientCG `PavingStones070` (via RTXNTC) | CC0 1.0 | 2048² | `albedo(3), normal(3), roughness(1), ao(1), height(1)` | `(256, 256, 9)` | `576 KB` |
| `brick_092` | 砖墙 | ambientCG `Bricks092` | CC0 1.0 | 1024² | `albedo(3), normal(3), roughness(1), ao(1), height(1)` | `(256, 256, 9)` | `576 KB` |
| `metal_plates013` | 金属 | ambientCG `MetalPlates013` (via RTXNTC) | CC0 1.0 | 2048² | `albedo(3), normal(3), roughness(1), metalness(1), ao(1), height(1)` | `(256, 256, 10)` | `640 KB` |
| `fabric_084` | 布料 | ambientCG `Fabric084` | CC0 1.0 | 1024² | `albedo(3), normal(3), roughness(1), ao(1), height(1)` | `(256, 256, 9)` | `576 KB` |
| `leather_037` | 皮革 | ambientCG `Leather037` | CC0 1.0 | 1024² | `albedo(3), normal(3), roughness(1), height(1)` | `(256, 256, 8)` | `512 KB` |
| `ground_068` | 地面 | ambientCG `Ground068` (via FNTC) | CC0 1.0 | 2048² | `albedo(3), normal(3), roughness(1), ao(1), height(1)` | `(256, 256, 9)` | `576 KB` |
| `composite_rusty_metal` | 复合材质 | Poly Haven `rusty_painted_metal` | CC0 1.0 | 1024² | `albedo(3), normal(3), roughness(1), ao(1), height(1)` | `(256, 256, 9)` | `576 KB` |
| `composite_planks037a` | 复合材质 | ambientCG `Planks037A` | CC0 1.0 | 1024² | `albedo(3), normal(3), roughness(1), metalness(1), ao(1), height(1)` | `(256, 256, 10)` | `640 KB` |
| `ctrl_high_corr` | 合成控制组 | NTC-Lab 程序生成（单隐场仿射映射） | MIT | 256² | `albedo(3), attr_1(1), attr_2(1), attr_3(1)` | `(256, 256, 6)` | `384 KB` |
| `ctrl_nonlinear_rel` | 合成控制组 | NTC-Lab 程序生成（正交余弦谐波 `cos(2πk·s₀), k=1,2,3`） | MIT | 256² | `albedo(3), attr_1(1), attr_2(1), attr_3(1)` | `(256, 256, 6)` | `384 KB` |
| `ctrl_indep_matched` | 合成控制组 | NTC-Lab 程序生成（与 `ctrl_high_corr` 严格等 1D 边缘直方图、空间独立） | MIT | 256² | `albedo(3), attr_1(1), attr_2(1), attr_3(1)` | `(256, 256, 6)` | `384 KB` |

![EXP-003 PBR 材质与合成控制组预览图](figures/fig01_dataset_previews.png)

---

## 3. 材质通道间信息相关性与统计结构分析

**【事实】** 在训练任何神经网络前，脚本 `ntc_lab/src/ntc_lab/analysis/pbr_stats.py` 对全部 12 组数据集（`256²` 及 9 组 `512²`）计算了通道分布、动态范围、线性 Pearson 相关、Sobel 空间梯度相关、局部块标准差相关性、2D FFT 功率谱与跨通道频谱相干度、固定区间 `[0,1]` 分箱互信息（`32 / 64 / 128` bins + Miller–Madow 偏差修正）、连续 KSG 互信息（`k=5`, `N=8192`, `10⁻⁷` 破结抖动）与原始/标准化 PCA/SVD 谱（[stats_summary.csv](stats_summary.csv)、[stats_channels.csv](stats_channels.csv)、[stats_pca.csv](stats_pca.csv)、[stats_mi_sensitivity.csv](stats_mi_sensitivity.csv)）。

### 3.1 核心统计度量对比（`256²`）

| 材质 | 通道数 | 跨贴图 `|r|` 均值 | 跨贴图 `|r|` 最大值 | Sobel 梯度 `|r|` | 直方图 MI (64 bins, bits) | KSG MI (`k=5`, bits) | `PCA_raw` `k=3` CEV | `PCA_std` `k=3` CEV | `PCA_std` 95% 有效秩 |
|---|---|---|---|---|---|---|---|---|---|
| `composite_rusty_metal` | 9 | `0.252` | `0.995` | `0.199` | `0.441` | `0.758` | `0.985` | `0.783` | `5 / 9` |
| `brick_092` | 9 | `0.324` | `0.983` | `0.492` | `0.401` | `0.201` | `0.920` | `0.750` | `6 / 9` |
| `stone_paving070` | 9 | `0.361` | `0.804` | `0.506` | `0.253` | `0.325` | `0.832` | `0.771` | `6 / 9` |
| `wood_098` | 8 | `0.227` | `0.601` | `0.474` | `0.140` | `0.153` | `0.961` | `0.729` | `6 / 8` |
| `ground_068` | 9 | `0.188` | `0.746` | `0.164` | `0.105` | `0.143` | `0.793` | `0.681` | `7 / 9` |
| `leather_037` | 8 | `0.200` | `0.957` | `0.109` | `0.095` | `0.064` | `0.994` | `0.682` | `6 / 8` |
| `fabric_084` | 9 | `0.216` | `0.870` | `0.138` | `0.088` | `0.132` | `0.903` | `0.700` | `6 / 9` |
| `composite_planks037a` | 10 | `0.127` | `0.726` | `0.225` | `0.074` | `0.111` | `0.842` | `0.604` | `8 / 10` |
| `metal_plates013` | 10 | `0.125` | `0.641` | `0.158` | `0.073` | `0.015` | `0.877` | `0.602` | `7 / 10` |
| `ctrl_high_corr` | 6 | `1.000` | `1.000` | `1.000` | `4.971` | `9.334` | `1.000` | `1.000` | `1 / 6` |
| `ctrl_nonlinear_rel` | 6 | `3.9×10⁻¹¹` | `1.9×10⁻¹⁰` | `0.532` | `3.449` | `5.630` | `0.753` | `0.833` | `4 / 6` |
| `ctrl_indep_matched` | 6 | `0.102` | `0.540` | `0.208` | `0.045` | `0.020` | `0.927` | `0.933` | `4 / 6` |

### 3.2 互信息估计方法、离散化口径与误差来源分析

**【推导与事实】** 本实验同时实现两类互信息估计器（`ntc_lab/src/ntc_lab/analysis/pbr_stats.py:131-249`）：
1. **固定边界二维直方图插件估计（Miller–Madow 偏置修正）**：将所有通道统一映射到固定物理域 `[0, 1]` 等宽分成 \(B \in \{32, 64, 128\}\) 个区间（不采用自适应分位数分箱，保留各通道真实动态范围占用率），计算：
   \[
   \widehat{I}_{\text{MM}}(X;Y) = \max\!\left(0,\; \sum_{i,j} \hat{p}_{ij} \log_2 \frac{\hat{p}_{ij}}{\hat{p}_i \hat{p}_j} - \frac{(K_{XY} - K_X - K_Y + 1)}{2 N \ln 2}\right),
   \]
   其中 \(K_{XY}, K_X, K_Y\) 为非空联合/边缘格点数。
   - **误差来源（[stats_mi_sensitivity.csv](stats_mi_sensitivity.csv)）**：(a) 分箱分辨率依赖——随着 \(B: 32 \to 64 \to 128\) 细化，相同材质估计值单调递增（如 `stone_paving070`: `0.2184 → 0.2534 → 0.2816 bits`，`ctrl_nonlinear_rel`: `2.581 → 3.449 → 4.406 bits`），因为连续光滑单射关系的互信息理论上随量化粒度精细趋向发散；(b) 空域/低动态集中通道（如 `leather_037` Albedo 集中在 `[0.14, 0.39]`）在固定区间下仅落入约 16 个有效箱中，从而压缩了有效分辨率。
2. **Kraskov–Stögbauer–Grassberger（KSG Algorithm 1, \(k=5\)）连续 \(k\)-NN 估计**：对 65,536 像素固定随机下采样 `N = 8192`，并在绝对数值上添加幅值 `10⁻⁷` 的均匀微小抖动以消除 8-bit 量化重复值引起的零距离并列（ties）。
   - **误差来源**：在高度离散化、存在大面积平坦常值区域的真实贴图（如 `brick_092` 大块均质砖面、`metal_plates013` 二值金属度）上，众多像素原值完全一致，加入的均匀抖动会在原相同取值处强行制造近邻局部均匀噪声球，从而系统性拉低连续估计值（`brick_092` 直方图 MI 为 `0.401 bits` 高于 `stone_paving070` 的 `0.253`，而 KSG 反而给出 `0.201` 低于 `stone_paving070` 的 `0.325`）；反之在连续渐变强的 `composite_rusty_metal`（`0.758 bits`）与 `ctrl_nonlinear_rel`（`5.630 bits`）上，KSG 摆脱分箱上限限制，更充分地反映了强函数依赖。

### 3.3 回答 §3 四个核心问题

1. **Albedo、Normal、Roughness 等属性之间是否存在统计相关性？**
   **【事实】存在，且强弱跨越一个数量级。** 例如 `composite_rusty_metal` 中未生锈油漆层与铁锈层的边界同时控制全部属性，`albedo_roughness` 线性 `|r| = 0.979`（MI = `2.001 bits`）；`brick_092` 灰缝与砖体边界使 `max|r| = 0.983`、`gradient |r| = 0.492`；`stone_paving070` 接缝梯度使 `albedo-roughness |r| = 0.784`、`gradient |r| = 0.506`。
2. **不同材质的相关性是否一致？**
   **【事实】极不一致。** 对比 `composite_rusty_metal`（MI `0.441 bits`）与 `metal_plates013`（MI `0.073 bits`, `normal-albedo grad r = 0.022`）或 `composite_planks037a`（MI `0.074 bits`, `albedo-height |r| = 0.108`），弱关联或包含独立拼接贴花/金属划痕层的多材质集在像素与梯度空间均明显解耦。
3. **线性相关性与非线性相关性有什么区别？**
   **【推导与事实】** Pearson 相关系数 \(r(X, Y)\) 仅度量二阶线性协方差投影，对任何对称偶函数或高频正交周期变换完全盲视；在 `ctrl_nonlinear_rel` 中，\(a_k = 0.5 + 0.45 \cos(2\pi k s_0)\) 与仿射线性基色 `albedo(s₀)` 严格正交，导致跨贴图 Pearson `|r| = 3.9×10⁻¹¹`（线性判别几乎为零），而直方图 MI 高达 `3.449 bits`、Sobel 梯度幅值/导数相关达 `0.532`。真实 PBR 材质同样普遍存在非线性映射（如法线切向分量 \(n_x, n_y\) 的正负与对称边缘在 Albedo/AO/Height 上往往对应双侧对称凹槽，线性 `r` 抵消为零而梯度与互信息显著非零）。
4. **能否使用更低维的潜在表示重建多个材质通道？**
   **【事实】** 原始协方差空间下，各材质前 3 个主成分（`k=3`）累计解释方差比（`CEV_raw`）看似高达 `0.832–0.994`（[stats_pca.csv](stats_pca.csv)）；但**按各通道等方差标准化（`PCA_std`）后，`k=3` 累计解释方差比仅剩 `0.602–0.783`**，95% 方差需要 **`5–8` 维**（`10` 通道材质需 `7–8` 维）！这说明 `PCA_raw` 的高解释比很大程度上被极少数高动态方差通道（如 `leather_037` 的置换通道方差远高于窄幅反照率，`PCA_raw k=1 = 0.934`）所主导。纯线性降维（`PCA k=3`）对 `stone_paving070` 与 `metal_plates013` 分别仅能达到 `29.75 dB` 和 `30.33 dB` 的无空间压缩重构上限；要以更低维潜在特征高质量联合还原，必须借助**非线性解码器（MLP）**吸收跨通道的非线性映射与局部空间高频结构。

![通道分布与 PCA 累计解释方差](figures/fig02_channel_distributions_pca.png)

![代表性材质与合成控制组相关系数及互信息矩阵](figures/fig03_correlation_matrices.png)

![二维频谱与跨贴图频域相干度分析](figures/fig04_spectra_and_coherence.png)

---

## 4. 四组基础表达架构、传统基线与统一实验协议

### 4.1 架构设计（2×2 因子分解 + 预算控制）

**【事实】** `ntc_lab/src/ntc_lab/models/pbr_models.py` 构造了精确受控的四组对比架构（总标量数预算误差 `max |budget_dev_pct| = 3.22%`，全部 `510` 组主实验加载 `.npz` 往返精度 `roundtrip_max_abs_err = 0.0`）：

| 模型代号 | 因子分解坐标（特征网格 × 解码器） | 内部实现细节与设计目的 |
|---|---|---|
| `Model A_equal` | 独立 Grid × 独立 MLP（等分预算） | 为 `M` 张贴图各自构建独立 `FeatureGrid2D` + 独立 2 隐层 ReLU MLP，总预算在各贴图间等分（`B / M`）。 |
| `Model A_prop` | 独立 Grid × 独立 MLP（按通道比例预算） | **主独立基线**：总预算按各贴图通道数比例分配（`B · c_m / C`，3 通道贴图获 3× 单通道贴图预算），消除多通道贴图被等分预算挤压的偏差。 |
| `Model B` | **共享 Grid** × 独立 MLP | 全部贴图共享同一套多分辨率 `FeatureGrid2D`，再由 `M` 个独立小型 MLP 分别解码各自贴图（隔离“共享空间潜在特征”的净价值）。 |
| `Model C` | 独立 Grid × **共享条件 MLP** | 各贴图保留独立 `FeatureGrid2D`，通过可学习贴图条件向量 `cond_bank ∈ R^{M×d_cond}` 拼接输入同一共享 MLP，在统一通道对齐宽度下按贴图切片输出（隔离“共享解码器权重”的净价值）。 |
| `Model D` | **共享 Grid × 共享多输出 MLP** | 最接近 NTC 核心思想的教学简化模型：`UV → 多分辨率双线性特征采样 → Latent z(u,v) → 共享 MLP → C 通道全部输出`。 |

### 4.2 传统与线性对比基线

**【事实】** `ntc_lab/src/ntc_lab/codecs/pbr_baselines.py` 实现 6 组真实编码/解码基线（含真写盘字节统计，[baselines_rd.csv](baselines_rd.csv)）：
- `raw_uncompressed_u8`：8-bit/ch 无压缩参考（`64–80 bpp`，法线在解码端单位化）。
- `bcn_high` / `bcn_medium` / `bcn_packed`：使用 `ispc_texcomp` 编码并用 `texture2ddecoder` 实测解压重建。格式按物理语义指派：
  - `bcn_high`：`Albedo=BC7(8 bpp)` + `Normal=BC5(8 bpp，存 XY 重构 +Z)` + 每标量贴图 `BC4(4 bpp)`（总计 `24–32 bpp`）；
  - `bcn_medium`：`Albedo=BC1(4 bpp)` + `Normal=BC5(8 bpp)` + 每标量贴图 `BC4(4 bpp)`（总计 `20–28 bpp`；*注：排查发现 `ispc_texcomp.compress_blocks_bc1` Python 绑定层会按 16 B/block 错误多分配一倍尾部未初始化缓冲而解码只读前 `8 B/block`，代码中已显式截断至真实 BC1 字节流 `(ph/4)(pw/4)×8` 并经单元测试与解码一致性核验*）；
  - `bcn_packed`：`Albedo=BC7` + `Normal=BC5` + 将 3 张标量贴图打包进单张 `BC7`（仅 5–6 贴图材质节省 4 bpp，总计 `24–28 bpp`；合成 4 贴图组为 `16 bpp`）。
- `pca_linear_u8`：在目标码率预算内联立网格搜索空间降采样分辨率 `res ∈ {24..256}` 与保留 PCA 主成分数 `k`，将低维主成分潜图线性重映射到 `[0,1]` 后量化为 `uint8`，与均值/基底矩阵共同写入真字节统计。
- `grid_linear_multi`：在同目标标量预算下训练多通道 `FeatureGrid2D` + 仅单层纯线性解码器（无激活函数，用于隔离非线性 MLP 的作用）。

### 4.3 统一存储预算核算与超参收敛审计

**【事实】** 按照统一公式 \(\text{bpp} = \frac{8 \times \text{TotalBytes}}{H \times W}\)，本实验同时区分仅含权重与网格的 `bpp_theoretical`（`fp32` 标量数 × 32 bit / 像素数）与包含 `.npz` ZIP 容器、模型配置 JSON 及通道标识符的实盘 `bpp_actual`。下表给出 `8.0 bpp` 预算下 9 组真实材质的均值分解（[rdmain_trials.csv](rdmain_trials.csv)）：

| 模型 | 网格标量 | 解码器标量 | 理论载荷 (`bpp_theo`) | 元数据字节 (`JSON+通道ID`) | `.npz` 容器字节 | 总字节 | 实测总码率 (`bpp_actual`) | 单次 GPU 训练耗时 |
|---|---|---|---|---|---|---|---|---|
| `model_a_equal` | `10,809` | `5,375` | `7.902` | `1,509 B` | `75,221 B` | `76,730 B` | `9.366` | `9.26 s` |
| `model_a_prop` | `11,531` | `4,677` | `7.914` | `1,506 B` | `75,380 B` | `76,887 B` | `9.386` | `9.38 s` |
| `model_b` | `10,752` | `5,380` | `7.877` | `731 B` | `73,418 B` | `74,149 B` | `9.051` | `7.77 s` |
| `model_c` | `12,172` | `4,152` | `7.983` | `1,128 B` | `70,483 B` | `71,612 B` | `8.742` | `7.34 s` |
| `model_d` | `10,752` | `5,520` | **`7.945`** | **`731 B`** | **`67,462 B`** | **`68,193 B`** | **`8.324`** | **`3.56 s`** |

**【解释】** 在几乎相同的理论参数量（`7.88–7.98 bpp`）下，`Model D` 的实际写盘载荷（`8.32 bpp`）比 `Model A_prop`（`9.39 bpp`）天然节省了 **`1.06 bpp`**，直接源自独立模型必须存储 `M` 套独立的网格/线性层张量条目（ZIP 条目头膨胀 ~8 KB）及多组配置描述；在更低码率（`2 bpp`）下，这部分架构碎片开销比例还会进一步放大。

**【事实】训练控制与未收敛点公开披露**：
- 硬件/软件环境（[env.json](env.json)）：Python `3.12.13`、PyTorch `2.9.1+cu128`、NVIDIA GeForce RTX 5060 (`8151 MB`)。
- 超参选择（[sweep_trials.csv](sweep_trials.csv)、[rd_selection.json](rd_selection.json)）：在验证种子 `seed = 99` 上针对每个 `(model, budget)` 在 `wood_098`（4 贴图）与 `stone_paving070`（5 贴图）锚点上独立优选 3 组 `(grid_ratio, lr)` 候选。总计 `150` 次 sweep 中 `150/150` 正常完成无梯度爆炸，`142/150` 满足尾部收敛判据（`rel_improve_tail < 0.05`），余下 **`8/150` 未完全收敛点均集中于低码率 `wood_098 @ 2–4 bpp`**（例如 `wood_098 / model_a_prop @ 2 bpp` `rel_improve_tail = 0.068–0.090`，`model_b @ 2 bpp` `0.054`，`model_c @ 2 bpp` `0.070–0.076`），这些原始记录全部保留未剔除。
- 主实验（[rdmain_trials.csv](rdmain_trials.csv)）：3 个报告种子 `(0, 1, 2)` 合计 **`510/510` 次训练全部满足收敛判据且 0 失败**，总 GPU 训练耗时 `3761.74 s`。

---

## 5. EXP-003-A：独立表达 vs 联合表达及传统基线对比

### 5.1 2×2 因子分解定量结果

![神经架构与传统编码率失真曲线](figures/fig05_rd_curves_arch_vs_baselines.png)

![2x2 架构因子分解增量对比](figures/fig06_factorial_decomposition.png)

**【事实】** 下表汇总 4 组完整 5 预算曲线材质及 5 组 `8 bpp` 相关性材质的三报告种子均值与逐因子增量（来源：[factorial_gains.csv](factorial_gains.csv)、[rd_summary.csv](rd_summary.csv)）：

| 材质 | 预算 (`bpp`) | `A_equal` | `A_prop` | `B` (共享 Grid) | `C` (共享 MLP) | `D` (联合 NTC) | 共享 Grid 贡献 (`B - A_prop`) | 共享 MLP 贡献 (`C - A_prop`) | 联合总增益 (`D - A_prop`) | 配对种子符号 (`D - A_prop`) |
|---|---|---|---|---|---|---|---|---|---|---|
| `wood_098` | `2.0` | `36.83` | `36.80` | `37.82` | `36.41` | **`38.20`** | `+1.01` | `-0.40` | **`+1.39`** | `3/3` 全正 |
| `wood_098` | `8.0` | `38.79` | `38.77` | `40.01` | `38.70` | **`40.11`** | `+1.25` | `-0.06` | **`+1.35`** | `3/3` 全正 |
| `wood_098` | `24.0` | `40.94` | `40.52` | `43.46` | `40.33` | **`44.12`** | `+2.94` | `-0.18` | **`+3.60`** | `3/3` 全正 |
| `stone_paving070` | `2.0` | `22.88` | `22.96` | `24.05` | `23.00` | **`24.34`** | `+1.09` | `+0.04` | **`+1.38`** | `3/3` 全正 |
| `stone_paving070` | `8.0` | `25.21` | `25.42` | `26.70` | `25.31` | **`26.92`** | `+1.28` | `-0.11` | **`+1.50`** | `3/3` 全正 |
| `stone_paving070` | `24.0` | `27.49` | `28.01` | **`29.00`** | `27.61` | `28.86` | `+0.98` | `-0.41` | **`+0.85`** | `3/3` 全正 |
| `metal_plates013` | `2.0` | `24.74` | `24.05` | `25.58` | `24.35` | **`26.11`** | `+1.53` | `+0.30` | **`+2.07`** | `3/3` 全正 |
| `metal_plates013` | `8.0` | `27.52` | `26.57` | `28.97` | `26.49` | **`29.12`** | `+2.40` | `-0.09` | **`+2.54`** | `3/3` 全正 |
| `metal_plates013` | `16.0` | `29.33` | `27.93` | `30.99` | `27.73` | **`31.22`** | `+3.06` | `-0.21` | **`+3.29`** | `3/3` 全正 |
| `metal_plates013` | `24.0` | `30.47` | `29.34` | `31.44` | `29.84` | **`31.93`** | `+2.10` | `+0.50` | **`+2.59`** | `3/3` 全正 |
| `composite_planks037a` | `2.0` | `29.60` | `29.23` | `30.16` | `29.29` | **`30.46`** | `+0.93` | `+0.06` | **`+1.23`** | `3/3` 全正 |
| `composite_planks037a` | `8.0` | `32.85` | `31.78` | `32.82` | `31.77` | **`33.54`** | `+1.05` | `-0.01` | **`+1.76`** | `3/3` 全正 |
| `composite_planks037a` | `16.0` | `34.39` | `33.71` | **`34.82`** | `33.59` | `34.79` | `+1.12` | `-0.11` | **`+1.08`** | `3/3` 全正 |
| `composite_planks037a` | **`24.0`** | `35.33` | **`36.23`** | `35.06` | `35.27` | `35.84` | **`-1.17`** | **`-0.96`** | **`-0.39`** | **`3/3` 全负** (`-0.10/-0.87/-0.20`) |
| `brick_092` | `8.0` | `28.27` | `29.96` | `32.95` | `30.12` | **`33.15`** | `+2.99` | `+0.16` | **`+3.19`** | `3/3` 全正 |
| `composite_rusty_metal` | `8.0` | `37.42` | `37.86` | `38.30` | `38.30` | **`39.53`** | `+0.45` | `+0.44` | **`+1.67`** | `3/3` 全正 |
| `fabric_084` | `8.0` | `27.26` | `27.06` | `28.54` | `27.03` | **`28.64`** | `+1.48` | `-0.03` | **`+1.58`** | `3/3` 全正 |
| `leather_037` | `8.0` | `27.74` | `27.72` | `28.72` | `27.70` | **`28.91`** | `+1.00` | `-0.03` | **`+1.19`** | `3/3` 全正 |
| `ground_068` | `8.0` | `27.27` | `27.30` | `27.76` | `27.33` | **`27.84`** | `+0.47` | `+0.03` | **`+0.55`** | `3/3` 全正 |

### 5.2 回答 EXP-003-A 四个核心问题

1. **联合表达是否节省存储？**
   **【事实】在大多数材质与中低码率下显著节省。** 例如在 `stone_paving070` 上，`Model D @ 8 bpp`（`26.92 dB`）已经超过 `Model A_prop @ 16 bpp`（`26.68 dB`），即等效质量节省约 **2× 存储**；在 `brick_092 @ 8 bpp`（`+3.19 dB`）与 `wood_098 @ 24 bpp`（`+3.60 dB`）上等效码率缩减同样可观，且实测 `.npz` 总码率因单网格文件结构再省 `~1.06 bpp`。但存在反例：`composite_planks037a @ 24 bpp` 上联合表达反逊 `Model A_prop` `-0.39 dB`。
2. **收益主要来自共享 Feature Grid，还是共享 MLP？**
   **【事实与推导】压倒性来自共享 Feature Grid（`B - A_prop`）。**
   - `Model B` 将全部网格预算集中于一张全局共享的多分辨率平面而非拆成 `M = 4–6` 张相互割裂的小分辨率网格：对于需要 `3×3` 或 `2×2` 级空间分辨率表达精细边缘的 PBR 贴图，将 `M` 份预算合并使最细网格分辨率大致提升 \(\sqrt{M}\) 倍（或潜在特征通道扩展数倍），且各贴图共有同一份边缘/几何空间拓扑坐标（如砖缝、石块、铆钉边界只需编码一次）。
   - 反之，`Model C` 中各贴图网格仍分散低分辨率存储，共享的 MLP 反而不得不把容量分摊去兼容不同的条件输入分支（`C - A_prop` 常为负，仅 `composite_rusty_metal` 存在强跨图静态颜色映射可共用非线性函数从而贡献 `+0.44 dB`）。
   - `Model D` 较 `Model B` 再提升 `+0.08` 至 `+1.22 dB`，源于全输出联合层允许隐层基函数在不同贴图间直接线性复合并在总码率中再省下 `M-1` 份 MLP 权重参数反哺网格。
3. **不同材质的收益是否一致？**
   **【事实】差异显著。** 在 `8 bpp` 上，强共构材质 `brick_092` 获益 `+3.19 dB`，而高频随机碎石纹理 `ground_068` 仅获益 `+0.55 dB`；高码率多通道且部分独立贴花的 `composite_planks037a @ 24 bpp` 甚至转为 **`-0.39 dB`**。此外需注意，`Model A_equal` 在 10 通道含金属度金属板 `metal_plates013` 上常优于 `Model A_prop`（`+0.70` 至 `+1.40 dB`），因为按通道比例分配给 `3ch Albedo/Normal` 过多预算反而压薄了高动态但只占 1 通道的 `height/roughness/metalness` 网格（`A_prop @ 8 bpp` 下 `ao` 仅 `26.69 dB` 对 `A_equal` `32.35 dB` 在 `composite_planks037a` 上尤为显著）。
4. **联合表达是否可能损害某些通道的重建质量？**
   **【事实】明确会——不仅可能损害个别低方差通道，还可能在高码率或弱关联通道上同时损失主贴图保真度。** 下节结合逐贴图与梯度诊断作专门展开。

### 5.3 与传统基线及 `BCn` 实测对比

**【事实】** 在真实材质 `256²` 上对比传统编码（[baselines_rd.csv](baselines_rd.csv)）：
- **`Model D` vs `grid_linear_multi`**：`Model D` 在全部 9 组真实材质与全预算上稳胜同预算线性网格解码（`8 bpp` 领先 `+1.68` 至 `+7.11 dB`，例如 `brick_092: 33.15 vs 26.04 dB`、`composite_rusty_metal: 39.53 vs 32.96 dB`），直接验证非线性 ReLU MLP 解码较纯线性网格的特征折叠压缩增益。
- **`Model D` vs `pca_linear_u8`**：在 `8 bpp` 上，`Model D` 胜出 `6/9` 真实材质（如 `brick_092: 33.15 vs 30.12`, `composite_rusty_metal: 39.53 vs 36.49`, `stone_paving070: 26.92 vs 25.91`, `composite_planks037a: 33.54 vs 32.40`, `metal_plates013: 29.12 vs 28.42`, `ground_068: 27.84 vs 27.49`）；但因 `pca_linear_u8` 以 `uint8`（8-bit）存 `96²–128²` 潜图而 `Model D` 以 `fp32`（32-bit）存特征（等价单元素多占 `4×` 比特），在全图遍布高频纹理或高度线性低秩的 `wood_098`（`40.11 vs 40.31 dB`）、`fabric_084`（`28.64 vs 29.90 dB`）与 `leather_037`（`28.91 vs 29.83 dB`）上，`uint8` 高密潜图占优。而在纯非线性组 `ctrl_nonlinear_rel @ 16 bpp` 上，`Model D`（`31.88 dB`）碾压 `pca_linear_u8`（`22.63 dB`）**`+9.25 dB`**。
- **`fp32` 简化模型 vs 真实 `BCn`（`ISPC BC1/BC4/BC5/BC7`）**：

| 材质 | `Model D @ 24 bpp` (`fp32`) | `bcn_medium` (`BC1+BC5+BC4`) | `bcn_packed` (`BC7+BC5+pack7`) | `bcn_high` (`BC7+BC5+BC4`) |
|---|---|---|---|---|
| `wood_098` | `44.12 dB` (法线 `0.17°`) | `46.06 dB` (`20.07 bpp`, `0.26°`) | `52.33 dB` (`24.07 bpp`, `0.26°`) | `52.33 dB` (`24.07 bpp`, `0.26°`) |
| `stone_paving070` | `28.86 dB` (法线 `6.49°`) | `36.65 dB` (`24.09 bpp`, `1.33°`) | `41.11 dB` (`24.05 bpp`, `1.33°`) | `41.65 dB` (`28.09 bpp`, `1.33°`) |
| `metal_plates013` | `31.93 dB` (法线 `3.11°`) | `41.62 dB` (`28.11 bpp`, `0.47°`) | `44.03 dB` (`28.07 bpp`, `0.47°`) | `44.45 dB` (`32.11 bpp`, `0.47°`) |
| `composite_planks037a` | `35.84 dB` (法线 `2.04°`) | `43.88 dB` (`28.11 bpp`, `0.47°`) | `48.64 dB` (`28.07 bpp`, `0.47°`) | `48.63 dB` (`32.11 bpp`, `0.47°`) |

**【解释】** 在 `20–32 bpp` 高码率区间，未量化 `fp32` 的 `Model D` 落后真实 `BCn` 约 `11.5–13.5 dB`（唯独平滑法线 `wood_098` 仅 `0.17°` 接近无损）。这**不能**被解释为“BCn 优于完整 NTC”（参见 [ERRATA.md §E-6](../exp002/ERRATA.md)）：因为完整 NTC 采用 **4-bit 潜在特征 + INT8 MLP** 使得同等字节下网格分辨率比 `fp32` 高出近 **`8×` 标量数**（线性分辨率约 `2.8×`），且拥有双分辨率 `G₀+G₁`、位置编码与 100k–250k 步融合 CUDA 训练，因此其真实定位是切入 `BCn` 无法触及的 **`1–5 bpp` 极低码率压缩区间**。

---

## 6. 通道损失竞争、梯度冲突与法线几何健康度

为避免单一 `channel_weighted_psnr` 掩盖特定物理贴图的退化，本节按 §7 要求对全部通道指标（Albedo MSE/PSNR/SSIM、Normal 平均/`P95` 角度误差/未归一化向量模长/负 Z 比例、Scalar MSE/MAE/PSNR、宏平均与语义加权 PSNR）及多任务梯度余弦进行独立检查（[loss_ablation_summary.csv](loss_ablation_summary.csv)、[rdmain_trials.csv](rdmain_trials.csv)）。

![通道竞争、梯度冲突与损失权重消融](figures/fig08_loss_competition_and_gradients.png)

### 6.1 典型通道竞争与质量受损实证

| 异常/竞争案例 | 总 `chPSNR` 变化 | `macro_map_psnr` 变化 | 受损通道实测变化 | 获益通道实测变化 | 根因定量证据 |
|---|---|---|---|---|---|
| `leather_037 @ 8 bpp` (`D vs A_prop`) | **`+1.19 dB`** (`27.72 → 28.91`) | **`-0.80 dB`** (`35.72 → 34.92`) | `albedo_psnr` **`-5.29 dB`** (`57.62 → 52.33`) | `height` `+1.33 dB` (`19.29 → 20.62`), `roughness` `+0.88 dB` | `height_mse = 0.0117` 为 `albedo_mse = 0.000002` 的 **`~6000×`**，均匀 L2 损失与共享容量完全被置换通道劫持。 |
| `metal_plates013 @ 8 bpp` (`D vs A_prop`) | **`+2.54 dB`** (`26.57 → 29.12`) | `+0.98 dB` (`28.47 → 29.45`) | `normal_ang` **`+0.72°`** (`2.59° → 3.32°`), `ao` `-0.74 dB` | `metalness` **`+4.63 dB`**, `roughness` `+1.42 dB`, `height` `+1.26 dB` | `metal_plates013` 跨图相关极低（MI `0.073`），网格梯度余弦均值 **`-0.041`**（最小 **`-0.156`**），金属度与法线发生反向梯度竞争。 |
| `metal_plates013 @ 24 bpp` (`D vs A_prop`) | **`+2.59 dB`** (`29.34 → 31.93`) | **`-0.33 dB`** (`32.18 → 31.85`) | `normal_ang` **`+1.46°`** (`1.65° → 3.11°`), `albedo` **`-1.35 dB`**, `ao` **`-4.83 dB`** | `metalness` **`+7.18 dB`**, `roughness` `+2.35 dB` | 高预算下独立模型 `A_prop` 已精准拟合好高频法线与 AO，而 `Model D` 继续偏重整体 L2 均摊导致主几何/遮蔽细节退化。 |
| `composite_planks037a @ 24 bpp` (`D vs A_prop`) | **`-0.39 dB`** (`36.23 → 35.84`) | `+0.01 dB` (`35.86 → 35.87`) | `albedo` **`-1.86 dB`** (`36.94 → 35.08`), `normal_ang` **`+0.55°`** (`1.49° → 2.04°`), `metalness` `-1.28 dB` | `ao` `+1.69 dB`, `height` `+2.48 dB` | 10 通道高独立微结构导致网格梯度余弦 **`-0.083`**（最小 **`-0.314`**），共享瓶颈在大预算下反而束缚高保真单图重建。 |

### 6.2 损失加权方案消融（`uniform_channel` vs `equal_map`）

**【事实】** 在 `stone_paving070` 与 `metal_plates013`（`8 bpp` × 3 种子）上对比 `uniform_channel`（NTC 默认每通道权重=1）与 `equal_map`（每张语义贴图总权重相等，即单通道贴图获得 3× 于 3 通道 Albedo/Normal 的逐通道梯度权重，[loss_ablation_summary.csv](loss_ablation_summary.csv)）：
- 在独立模型 **`Model A_prop`** 上，切换损失加权几乎不改变任何单贴图指标（`stone_paving070`: `chPSNR 25.41 → 25.48 dB`, `albedo 26.29 → 26.30`, `roughness 29.51 → 29.53`），**【推导】** 因为每张贴图拥有独立网络参数与独立 Adam 状态（Adam 的二阶矩估计自动抵消全局常数倍学习率缩放）。
- 在共享模型 **`Model D`** 上，调整权重立刻重新分配共享容量：`stone_paving070` 从 `uniform_channel` 改为 `equal_map` 后，单通道贴图明显获益（`ao: 25.35 → 26.66 dB (+1.31 dB)`, `height: 30.20 → 32.17 dB (+1.96 dB)`，`macro_map_psnr: 28.16 → 28.44 dB`），代价是 3 通道贴图精度下降（`albedo: 26.91 → 26.39 dB`, `normal_ang: 8.03° → 9.52° (+1.48°)`，`chPSNR: 26.90 → 26.23 dB`）。`metal_plates013` 呈现一致规律（`ao +0.65 dB, metalness +0.29 dB`，而 `albedo -1.05 dB`, `normal_ang 3.31° → 3.55°`）。

### 6.3 重建误差热力图与法线矢量物理合理性检查

![stone_paving070 重建图与误差热力图](figures/fig09_recon_errors_stone_paving070.png)

![composite_planks037a 重建图与误差热力图](figures/fig09_recon_errors_composite_planks037a.png)

**【事实】法线方向与模长检查**：汇总全部 `510` 组主实验训练在真实材质上的法线输出（[rdmain_trials.csv](rdmain_trials.csv)）：
- 切线空间反面翻转比例 `normal_nz_neg_frac` 的全量最大值严格为 **`0.0`**（零翻转法线）；
- 未重归一化直接解码的矢量模长均值 `normal_norm_mean` 介于 `0.9674` 至 `1.0001`（五族架构均值 `0.9921–0.9935`）；
- 然而逐像素最大模长偏差 `normal_norm_max_dev` 在高起伏砖石凹凸边缘上最高可达 **`0.339`**（`Model D` 平均最大偏差 `0.1419`，高于独立模型 `Model A_prop` 的 `0.0904`）。

**【解释与工程结论】** 尽管神经网络整体忠实保持了正半球朝向，但在锐利凹凸沟槽处三通道线性输出仍会因局部过平滑或插值折中偏离单位球面，因此渲染采样或评价前的显式着色器归一化 \(n / \|n\|_2\) **不可或缺**（原版 RTXNTC 亦保留着色器侧法线归一化/BC5 XY 重建）。

---

## 7. EXP-003-B：相关性描述子、合成控制组与延长/高分辨率验证

### 7.1 合成控制组：分离“线性相关 / 非线性依赖 / 边缘分布匹配”

![合成控制组率失真曲线](figures/fig05b_rd_curves_synthetic_controls.png)

**【事实】** 三组合成控制组固定同为 `(256, 256, 6)` 四贴图结构，对比 `4 / 8 / 16 bpp` 三档预算：

| 控制组 | 统计特征 | `4 bpp` (`D` vs `A_prop` / `A_eq`) | `8 bpp` (`D` vs `A_prop` / `A_eq`) | `16 bpp` (`D` vs `A_prop` / `A_eq`) | 网格梯度余弦均值 (`Model D @ 8 bpp`) |
|---|---|---|---|---|---|
| `ctrl_high_corr` | `|r|_cross = 1.00`, `MI = 4.97 bits` | `34.48` vs `27.70 / 27.47` (**`+6.78`**) | `39.64` vs `30.41 / 30.17` (**`+9.23`**) | `45.73` vs `32.63 / 35.04` (**`+10.69`** vs `A_eq`) | **`+0.913`** |
| `ctrl_nonlinear_rel` | `|r|_cross = 3.9×10⁻¹¹`, `MI = 3.45 bits` | `21.49` vs `16.54 / 17.13` (**`+4.36`**) | `25.55` vs `17.96 / 18.85` (**`+6.70`**) | `31.88` vs `19.36 / 22.05` (**`+9.83`**) | **`+0.372`** |
| `ctrl_indep_matched` | `|r|_cross = 0.10`, `MI = 0.045 bits` | `27.87` vs `27.45 / 27.34` (`+0.43`) | `30.10` vs `30.30 / 30.01` (**`-0.20`**) | `34.11` vs `32.48 / 34.67` (`-0.56` vs `A_eq`) | **`-0.125`** |

**【解释】**
1. **`ctrl_nonlinear_rel` 证明“非线性联合表征 ≠ 线性相关/PCA”**：在跨通道线性相关精准为零且 `PCA k=3` 仅得 `17.74 dB` 的情况下，`Model D` 仍然借助共享空间潜在变量 \(s_0(u,v)\) 与 2 层 ReLU MLP 合成正交余弦谐波，以 **`+6.70` 至 `+9.83 dB`** 的压倒优势拉开独立模型（`Model B` 亦获 `+6.90` 至 `+12.11 dB`），而纯线性网格 `grid_linear_multi` 在 `8 bpp` 仅得 `17.13 dB`。
2. **`ctrl_indep_matched` 证明“联合增益不来自通道值域分布本身”**：将 `ctrl_high_corr` 各个标量通道的像素随机打乱为相互独立的空间多尺度纹理后（保持 1D 边缘直方图与功率谱统计一致），联合增益立刻消失并退化为轻度竞争负值（`8 bpp: -0.196 dB`, `3/3` 配对种子为负，网格梯度余弦 `-0.125`）。这证实只有**同空间位置上的跨通道结构耦合（高互信息）**才是共享特征网格节省码率的本质前提。

### 7.2 真实材质相关性描述子与联合增益对照

![通道相关性指标与联合表达增益散点对照](figures/fig07_correlation_vs_joint_gain.png)

**【事实】** 在 `8.0 bpp` 对全部 9 组真实材质与 12 组全集（含 3 组控制组）统计相关性指标与 `ΔPSNR(Model D - Model A_prop)` 的 Pearson `r` 与 Spearman `ρ`（[corr_vs_gain.csv](corr_vs_gain.csv)）：
- 跨贴图互信息 `mean_mi_bits_cross_map`：`r_real = +0.410`（`r_all = +0.960`, `ρ_all = +0.559`）；
- 跨贴图 Sobel 梯度相关 `mean_grad_pearson_cross_map`：`r_real = +0.331`, `ρ_real = +0.267`（`r_all = +0.806`, `ρ_all = +0.538`）；
- 跨贴图线性像素 `mean_abs_pearson_cross_map`：`r_real = +0.172`, `ρ_real = +0.017`（`r_all = +0.560`）；
- 标准化 PCA `k=3` 解释比 `pca_cev_std_k3`：`r_real = -0.025`, `ρ_real = 0.000`。

**【解释与谨慎限定】** 虽然加入合成控制组后 MI 与梯度相关展现极高总相关（`r_all = 0.960`），但**仅在 `N=9` 组真实材质内部，单维相关描述子并不能单调排序真实材质收益**（例如 `metal_plates013` MI 仅 `0.073 bits` 却因 `Model A_prop` 在 `6` 贴图下过度挤压 `metalness/roughness` 网格预算，反而产生 `+2.54 dB` 的 `D - A_prop` 增益；而 `ground_068` MI 较高于金属板却只得 `+0.55 dB`）。这是两个混淆因素共同作用的结果：(1) 样本量 `N=9` 有限；(2) `ΔPSNR` 同时受独立基线预算切分策略（`A_prop` vs `A_equal`）、贴图数 `M`、各贴图动态范围与空间频谱密度（如 `ground_068` 高频随机碎石过多导致两者均受分辨率瓶颈制约）共同调控，**不能从这 9 个样本草率归结为单一统计量与增益的简单因果关系**。

### 7.3 `3×` 延长训练（4500 步）与 `512²` 分辨率抽检

![3x 延长训练收敛与 512x512 抽检对比](figures/fig10_convergence_and_512_spot.png)

**【事实】** 为排除“1500 步训练不充分扭曲模型排名”或“低分辨率 `256²` 效应”，执行以下两项独立验证（[long_comparison.csv](long_comparison.csv)、[spot512_comparison.csv](spot512_comparison.csv)）：
1. **`3×` 延长训练（`4500` 步，`8.0 bpp`）**：
   - `stone_paving070`：4 种架构全部从 `1500` 步再抬升 `+0.30` 至 `+0.46 dB`，但**架构相对排序与差值完全稳定**：`Model A_prop 25.91`、`Model C 25.89`、`Model B 27.17`、`Model D 27.27 dB`（`D - A_prop = +1.36 dB`，vs 1500 步 `+1.46 dB`）；
   - `composite_planks037a`：`Model D 34.67` vs `Model A_prop 33.43 dB`（`+1.24 dB`）；
   - `ctrl_indep_matched`：延长至 4500 步后，`Model D`（`30.70 dB`）与 `Model A_prop`（`30.69 dB`）**几乎完全重合**（`+0.01 dB`），证实独立通道在充分训练后既无显著联合收益也无虚构劣势。
2. **`512²` 分辨率抽检（`8.0 bpp`, `seed=0`）**：
   - `stone_paving070` (`512²`): `Model D` 实际码率 `8.065 bpp`（`25.98 dB`, 法线 `9.17°`）优于 `Model A_prop` `8.356 bpp`（`25.25 dB`, 法线 `9.65°`）**`+0.73 dB`**；同分辨率下 `bcn_packed` (`24.01 bpp`) 为 `41.04 dB` (`1.46°`)；
   - `composite_planks037a` (`512²`): `Model D` `8.085 bpp`（`33.73 dB`, 法线 `2.45°`）优于 `Model A_prop` `8.375 bpp`（`33.03 dB`, 法线 `2.48°`）**`+0.70 dB`**；同分辨率 `bcn_packed` (`28.02 bpp`) 为 `48.01 dB` (`0.53°`)。

---

## 8. EXP-003-C：单次训练数据流精确追踪与交互式教学系统

### 8.1 真实微调迭代的 11 步精确数值记录

**【事实】** 选取 `stone_paving070`（`256×256×9`）与具体的纹理空间像素 **`(px=138, py=87)`**（即 `UV = (0.541016, 0.341797)`，对应 `[-1, 1]` 归一化采样坐标 `(0.082031, -0.316406)`），在经过 `600` 步预训练的 `Model D`（3 级多分辨率网格 `16² / 32² / 64² × 2 ch` + MLP `6 → 66 → 66 → 9`，共 `16,239` `fp32` 标量）上执行一次带真实梯度记录的微调 Adam 更新（`lr_head = 0.001, lr_grid = 0.002`）。全部中间张量逐维归档于 [exp003c_trace.json](exp003c_trace.json) 并绘制于下：

| 步骤 | 数据流节点 | 精确数值与维度实录（摘要） |
|---|---|---|
| **1** | 原始材质目标向量 \(y \in \mathbb{R}^9\) | `[albedo: 0.3799, 0.4026, 0.3021 | normal: 0.5722, 0.3513, 0.9719 | rough: 0.5573 | ao: 0.6025 | height: 0.4381]` |
| **2** | UV → 连续网格坐标（`align_corners=False`） | Level 0 (`16²`): `(8.1152, 5.1270)`；Level 1 (`32²`): `(16.7715, 10.5957)`；Level 2 (`64²`): **`(34.0840, 21.5332)`** |
| **3** | 四邻域整数索引与特征 `v00..v11` | Level 2 格点 `(34,21),(35,21),(34,22),(35,22)`：如 `v00 = [0.7099, -1.2844]`, `v01 = [0.5798, 2.0250]` |
| **4** | 双线性插值权重 `(w00, w10, w01, w11)` | Level 0: `[0.7724, 0.1006, 0.1123, 0.0146]`；Level 1: `[0.0924, 0.3119, 0.1361, 0.4596]`；Level 2: **`[0.4276, 0.0392, 0.4884, 0.0448]`**（和精确为 `1.0`） |
| **5** | 拼接潜在向量 \(z \in \mathbb{R}^6\) | **`[-0.0995, 0.0105, -0.3323, -0.1298, 0.6090, 0.4654]`** |
| **6** | MLP 逐层张量传播与激活稀疏率 | `Linear0 (6→66)` → `ReLU1` (**`36/66`** 神经元激活) → `Linear2 (66→66)` → `ReLU3` (**`16/66`** 神经元激活) → `Linear4 (66→9)` |
| **7** | 预测材质参数 \(\hat{y} \in \mathbb{R}^9\) | `[0.4199, 0.4427, 0.3653 | 0.4829, 0.3246, 0.9277 | 0.5948 | 0.5537 | 0.4402]` |
| **8** | 分通道损失贡献与总 L2 损失 | `total_loss = 0.002404`（其中 `normal_x` 占 `0.000887` 最大，`height` 仅 `5.07×10⁻⁷` 最小） |
| **9** | 反向梯度回传至潜在空间 \(\partial L / \partial z\) | 总梯度 `[+0.00454, -0.00619, +0.00811, -0.01505, -0.00018, -0.00465]`；**各贴图分梯度夹角揭示微观竞争**：`albedo` vs `normal` 余弦 **`+0.662`**、`albedo` vs `height` **`+0.696`**（协同），而 `albedo` vs `roughness` **`-0.837`**、`albedo` vs `ao` **`-0.817`**（反向拮抗） |
| **10** | 梯度按双线性权重回传至网格 4 角点 | Level 2 角点梯度 `g00 = [-7.72e-5, -1.99e-3]`, `g01 = [-8.82e-5, -2.27e-3]`（精确等于 `w_ab · ∂L/∂z_L2`） |
| **11** | 单步 Adam 更新前后对比 | MLP 权重 L2 增量：`L0=0.01469, L2=0.02400, L4=0.01200`；网格角点移动步长 `±0.002`；单像素损失由 `0.002404` 降至 **`0.001045`**（`Δ = -0.001359`, `-56.5%`） |

![EXP-003-C 单次迭代 11 步数据流追踪可视化](figures/fig11_exp003c_single_step_trace.png)

### 8.2 交互式教学页面与知识图谱体系

**【事实】** 本阶段在保留原入口 [ntc_explainer.html](../../../ntc_explainer.html) 基础上，在 [docs/explainer/index.html](../../../docs/explainer/index.html) 构建并实机浏览器验证了全链路交互式 NTC 教学实验室：
- **全部由真实导出 Checkpoint 驱动**：支持切换 4 组真实 PBR 材质（`stone_paving070 / wood_098 / metal_plates013 / composite_planks037a`）、4 个训练阶段 Checkpoint（`Step 0 / 200 / 600 / 1500`）及独立基线对比（`Model D` / `Model A` / `并排对比 D vs A`）。
- **JavaScript 与 PyTorch 数学逐字对齐验证**：单元测试 `test_explainer_js_math_exactness` 通过 Node.js 直接运行网页引擎 `docs/explainer/exp003_lab.js` 中的 `__EXP003_MATH__` 核并与 PyTorch 反向传播比对，潜在向量 `z`、预测输出 `pred`、总潜空间梯度、逐贴图分梯度及四邻域格点梯度最大绝对误差全部 **`< 1e-5`**。
- **真实浏览器实测通过**：已在内置 Chromium 引擎中实测材质切换、分支选择、Checkpoint 切换与管线节点公式抽屉展开，`browser_console` 零报错。
- **关联知识图谱**：[knowledge/README.md](../../../knowledge/README.md) 梳理并交叉链接了 9 个独立理论节点（`01_multi_channel_representation.md` 至 `09_autodiff_and_computation_graph.md`），每个节点均明确对应公式、源码路径与实验/教学入口。

---

## 9. 局限性、EXP-002 勘误联动与后续研究计划（EXP-004 预告）

1. **【事实】与原版 NTC 性能边界的明确隔离**：本报告所有神经网络结果均基于 **`fp32` 浮点存储**、单尺度 256²/512²、无高低双分辨率网格 `G₀+G₁`、无周期位置编码且未开启 `4-bit` latent / `INT8` MLP 量化感知训练（QAT）；因此在 `20–28 bpp` 处仍低于真实硬件 `BCn` 约 `12 dB` 属于实验条件预期内的结果，不可直接外推为“完整 NTC 不如 BCn”。
2. **【事实】EXP-002 遗留理论问题清理**：已独立于 [ERRATA.md](../exp002/ERRATA.md) 完成全部 8 项勘误（双线性 `sinc²` 非严格带限证明、网格 Nyquist 与线性/非线性解码边界区分、正弦激活 Jacobi–Anger 高频反例、ReLU 连续分段仿射无显式乘法、实证前沿 vs 信息论下界、BC4 结论边界、`tone_32cpi` DCT `129` 系数 vs `1408` 字节实测、以及 `siren` 与 `feature_grid` 逐配对种子非单调性审计），未修改 EXP-002 原始数据与主报告正文。
3. **【假设】EXP-004 研究预告（从教学简化走向原版完整 NTC）**：基于本阶段确认的“共享网格主驱动 + 通道梯度竞争 + `fp32` 元素密度瓶颈”三大诊断，后续 **EXP-004** 将依次引入：(a) 原版 `G₀ + G₁` 高低分辨率双网格特征金字塔与 12D 三角波位置编码；(b) `4-bit` 对称/UNORM 网格 STE 噪声 + `95%` 冻结 + `FP8/INT8` MLP QAT；(c) 完整 mip 链联合训练与按通道动态损失平衡策略验证（验证是否能够在 `1–4 bpp` 超越 `BC7/BC5/BC4`）。

---

## 10. 最终交付物清单与复现命令

### 10.1 核心文档与代码归档

| 类别 | 路径 | 说明 |
|---|---|---|
| 实验报告与汇总表 | [REPORT.md](REPORT.md)、[config.yaml](config.yaml)、[env.json](env.json)、`*.csv`、`*.json` | 含 13 张图表（`figures/`）与全部 19 份结构化汇总产物 |
| 原版 NTC 技术参考 | [docs/ntc_reference.md](../../../docs/ntc_reference.md) | 论文公式/图表与 RTXNTC v0.10.1 (`a8dca629`) 源码行号级对比 |
| EXP-002 独立勘误 | [ntc_lab/reports/exp002/ERRATA.md](../exp002/ERRATA.md) | 8 项理论与数值逐项核验修正 |
| 知识图谱（9 节点） | [knowledge/README.md](../../../knowledge/README.md) | `01_` 至 `09_` 九篇与源码/实验联动的理论节点 |
| 交互式 NTC 教学页面 | [docs/explainer/index.html](../../../docs/explainer/index.html)、[ntc_explainer.html](../../../ntc_explainer.html) | 真实导出的多材质/多 Checkpoint/单步计算图交互可视化 |
| 核心代码与配置 | `ntc_lab/configs/exp003_pbr.yaml`、`ntc_lab/src/ntc_lab/data/pbr.py`、`analysis/pbr_stats.py`、`models/pbr_models.py`、`codecs/pbr_baselines.py`、`pbr_metrics.py`、`pbr_train.py`、`exp003.py`、`analysis/plots3.py` | 全可复现实验流水线与单元测试 `ntc_lab/tests/test_exp003.py` |

### 10.2 一键复现命令

```powershell
# 1. 运行全套单元测试（含 sRGB/NormalGL/互信息/模型往返/BCn 字节核验/JS-PyTorch 数值对齐）
ntc_lab\.venv\Scripts\python.exe -m pytest -q ntc_lab\tests

# 2. 完整运行 EXP-003 全部 9 个阶段（dataset -> stats -> baselines -> sweep -> rdmain -> loss_ablation -> long -> spot512 -> exp003c）
ntc_lab\.venv\Scripts\python.exe -m ntc_lab.cli exp003 --config ntc_lab\configs\exp003_pbr.yaml

# 3. 发布汇总产物至版本受控报告目录
ntc_lab\.venv\Scripts\python.exe -m ntc_lab.cli publish --config ntc_lab\configs\exp003_pbr.yaml --dest ntc_lab\reports\exp003 --exp exp003
```
