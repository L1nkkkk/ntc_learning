# EXP-005：面向轻量神经纹理的解码器感知 ASTC 压缩研究报告

**Decoder-Aware ASTC Compression for Lightweight Neural Textures**

- **实验配置**：[`ntc_lab/configs/exp005_decoder_aware_astc.yaml`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/configs/exp005_decoder_aware_astc.yaml)（归档副本 [`config.yaml`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp005/config.yaml)）
- **汇总表与环境归档**：[`ntc_lab/reports/exp005/`](https://github.com/L1nkkkk/ntc_learning/tree/main/ntc_lab/reports/exp005)（含全部 Phase 1–3 汇总 `.csv` / `.json` 与 [`env.json`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp005/env.json)；原始单次运行权重与 `.astc` 临时文件归档于本地未入库的 `runs/exp005_decoder_aware_astc/`）
- **前期研究档案**：EXP-001 ~ EXP-004 源码、配置、模型与报告均保持完整未改
- **关联专题文档**：
  - [相关工作核查报告 (`exp005_related_work.md`)](https://github.com/L1nkkkk/ntc_learning/blob/main/docs/research/exp005_related_work.md)
  - [已有研究对照与创新性矩阵 (`exp005_novelty_matrix.md`)](https://github.com/L1nkkkk/ntc_learning/blob/main/docs/research/exp005_novelty_matrix.md)
  - [ASTC 物理格式与可压缩性诊断 (`exp005_astc_analysis.md`)](https://github.com/L1nkkkk/ntc_learning/blob/main/docs/research/exp005_astc_analysis.md)
  - [Decoder Jacobian 数学推导与误差传播 (`exp005_jacobian_math.md`)](https://github.com/L1nkkkk/ntc_learning/blob/main/docs/research/exp005_jacobian_math.md)
  - [交互式研究实验室 (`docs/explainer/exp005_lab.html`)](https://github.com/L1nkkkk/ntc_learning/blob/main/docs/explainer/exp005_lab.html)

---

## 0. 执行摘要（Executive Summary）

本阶段在**严格锁定 EXP-004 FNTC 运行时架构**（两张 RGBA8→ASTC 纹理、原版分辨率配置、`8→9` 单层 `Hard-Swish` 81 参数解码器、双线性/三线性采样、零新增纹理与零运行时元数据）的前提下，系统诊断了轻量神经纹理经真实 `ARM astc-encoder v5.3.0`（`astcenc-avx2.exe`）压缩后画质暴跌 6～15 dB 的根因，并验证了面向神经解码器的离线特征重构与 ASTC 编码机制。

跨越 **6 组真实 PBR 材质 × 3 个独立随机种子 × 4 组分辨率/码率配置（共计 72 组独立训练与 648 次真实 `.astc` 闭环验证）** 的核心发现如下：

1. **为什么当前 FNTC 潜在特征难被 ASTC 压缩（Task 2）**：原始 PBR 贴图块具有极强通道共线性（`gt_albedo` 有效秩 `1.37`，1-线段残差 `0.00019`），而 FNTC 潜在网格呈现近满秩 4D 分布（`fntc_quality_grid0` 有效秩 **`2.71`**，`1-line` 正交残差 **`0.00115–0.00149`**，高达 PBR 贴图的 **6.1–7.8 倍**）。`line1_residual` 与真实块级 ASTC MSE 的 Spearman 相关高达 **`0.937–0.974`**，联合结构回归模型解释 **`92.5%–96.9%`** 方差。
2. **为什么特征空间 MSE 无法预测材质空间画质，以及复杂 MLP 为何在 ASTC 后退化（Task 3）**：
   - 在部署态 `Hard-Swish` 解码器上，一阶泰勒误差预测 $J_D(z)\varepsilon$ 与真实 ASTC 输出漂移 $\Delta T$ 的余弦相似度达 **`0.974–0.985`**，逐像素误差 Pearson 相关由潜在 MSE 的 `0.76–0.87` 提升至 **`0.974–0.996`**。全局敏度矩阵 $M_{\text{global}} = \mathbb{E}_z[J_D^\top \Lambda J_D]$ 最大/最小特征值相差高达 **77.5 倍**。
   - 保持潜在 $\text{MSE}(\varepsilon)$ 完全相等时，通道随机置换的真实 ASTC 误差会使材质 PSNR 暴跌 **1.92 dB**（`31.81 → 29.89 dB`），证明误差通道方向与协方差结构具有决定性影响。
   - **跨架构因果隔离实验推翻了“MLP 退化源于高 Jacobian 放大率”的直觉猜测**：`EXP-003 MLP` 的 $\|J\|_F$（`2.15–2.48`）与扰动放大比（`0.49–0.66`）实则**低于** `Hard-Swish`（`3.43–4.08`, `0.95–1.14`）；但 MLP 潜在网格极度不可压缩（`latent_eps_mse` 高达 `Hard-Swish` 的 **1.70 倍**，`composite_rusty_metal` 上达 **4.71 倍**）。互换真实 ASTC 误差场直接证明：将 MLP 噪声注入 `Hard-Swish` 导致材质崩塌 **`-1.89` 至 `-9.38 dB`**，反之将 `Hard-Swish` 噪声注入 MLP 则使其回升 **`+1.50` 至 `+5.50 dB`**。
3. **仅靠静态全局通道权重 `-cw` 与直觉型 STE 联合训练均存在明显局限（Task 4 & Task 5 M4-A / M3）**：
   - 单独使用 `astcenc -cw`（**M4-A**）虽稳定优于方差权重与随机打乱权重，但因全局静态对角假设且无法触及 `astcenc` 主轴估计与双平面触发机制，平均仅提升 **`+0.020 ～ +0.082 dB`**。
   - 直接做 `ASTC-in-the-loop STE`（**M3**）是一个清晰的**负面结果**：即使以极小学习率（`lr=0.0005`）每 50 步刷新真实 `astcenc`，跨越 72 组配对试验仍平均恶化 **`-0.810 dB`**（仅 8/72 为正），原因是 `astcenc` 的离散模式跳变与缓存残差漂移使潜在网格离散度翻倍。
4. **Decoder-Aware 离线基变换 + 合法候选块重选（M4）与联合管线（M6）在严格等字节下取得稳健大幅提升（Task 5 & Task 6）**：
   - 闭式 **Decoder Metric 本征基旋转（`M4-D: decoder_metric_rotation`）** 将跨通道敏感度正交对角化到 ASTC 坐标轴上（零额外运行时算子、精确预量化等价 `max|ΔOut|=0.0`），在配对联合管线上超越需要迭代优化的 Cayley 优化（`small_joint_opt`）。
   - 在相同 11 个合法 ASTC 编码配置候选池下（**M4-C**），面向真实材质重建误差（Checkerboard 2×2 交互搜索）的选择平均提升 **`+0.370 ～ +0.624 dB`**，远超同候选预算下的潜在 MSE 选择（`+0.082 ～ +0.087 dB`），并在 `qual_512_6x6` 下直接超越单次 `astcenc -thorough`（`32.32` vs `32.11 dB`）。
   - **完整联合方案 M6（`M2 endpoint_fit w=0.05` + `M4-D decoder_metric_rotation` + `M4-C` + `M1` 解码器微调）在全部 72/72 次配对实验中 100% 严格优于 M0**：
     - `perf_512_6x6` (`4.524 bpp`)：`31.66 → 33.30 dB`（**`+1.641 dB`**），法线均角误差 `4.756° → 4.472°`（P95 `11.67° → 11.12°`），Cook-Torrance PBR 渲染 `+1.306 dB`。
     - `perf_512_8x8` (`2.510 bpp`)：`30.24 → 31.73 dB`（**`+1.496 dB`**），法线 `5.600° → 5.285°`（P95 `13.71° → 13.09°`）。
     - `qual_512_6x6` (`7.233 bpp`)：`32.06 → 34.44 dB`（**`+2.380 dB`**），法线 `4.204° → 3.814°`（P95 `10.23° → 9.46°`），Cook-Torrance PBR 渲染 `+1.844 dB`。
     - `perf_1024_6x6` (`4.475 bpp`)：`31.48 → 32.75 dB`（**`+1.266 dB`**），法线 `5.417° → 5.188°`（P95 `13.76° → 13.31°`）。
5. **相对 Direct ASTC Pareto 前沿的公平定位与边界（Task 7 & Task 8）**：
   - 在 `2.51 bpp`（`Perf 8×8`）与 `4.52 bpp`（`Perf 6×6`）码率下，原始 FNTC **M0** 全线落后于 `Direct ASTC Packed Pareto`（分别为 `-0.75 dB` 与 `-1.03 dB`）；而经过本阶段改进的 **M6** 在全材质均值上**首次反超同/相近码率 Direct ASTC Packed 前沿**（`31.73` vs `Direct 12×12` `30.99 dB`，且字节少 `7.3%`；`33.30` vs `Direct 10×8` `33.03 dB`，且字节少 `7.2%`；`1024²` 下 `32.75 dB` @ `4.47 bpp` 优于 `Direct 10×10` `31.88 dB` @ `3.89 bpp`）。
   - 然而，针对高空间频率随机噪点纹理（`stone_paving070`、`ground_068`）及高码率区间（`7.23 bpp` `Quality 6×6` 对比 `Direct 8×6 Packed`），受限于单层 81 参数解码器表达容量，FNTC 仍未能超越高码率 Direct Packed；但在低码率紧凑包体与相对 `Direct Per-Map`（节流约 4.1×）上优势已稳定确立。
   - **Mip 1–4 与过滤回归验证**：**M6 在 Mip 0～4 及全部亚像素/三线性模式下均未发生回退**（`Perf 6×6` 全部 Mip 级均稳定高于 `M0` `+0.46 ～ +1.67 dB`，`Qual 6×6` 高于 `M0` `+1.56 ～ +2.38 dB`）；根因拆解证实 EXP-004 中的 Mip 退化几乎完全来自 **Performance 半分辨率 `Grid 1` 与 2×2 硬件 Box-Mip 采样支持域错配**（`-7.06 ～ -14.75 dB`）与 off-by-1 LOD（`-4.67 dB`），而非 Hard-Swish 非线性本身（仅 `-0.20 ～ -1.40 dB`）。

---

## 1. 相关工作边界与技术定性（Task 0）

在正式实验前，已对 NTC/RTXNTC (SIGGRAPH 2023)、FNTC (`4dda4c2`, 2025)、BCf (EG 2024)、NTBC (2024)、DBC (EGSR 2025)、BCF1 (HPG 2025)、`arXiv:2612.12666` (2026-12)、NVIDIA 专利 `US20260065056A1` (2026-03)、NNTC (`v1.3.4`, 2026-09)、ARM `astc-encoder v5.3.0` 与衍生项目 (`XUASTC`, `astcenc_slang`, `anbc`) 进行了论文原文与代码级核验（详见 [相关工作核查报告](https://github.com/L1nkkkk/ntc_learning/blob/main/docs/research/exp005_related_work.md) 与 [创新性矩阵](https://github.com/L1nkkkk/ntc_learning/blob/main/docs/research/exp005_novelty_matrix.md)）。

按照 Task 12 要求，首先明确全项目所有技术组件的学术定位切分：

| 类别 | 具体方法 / 技术组件 | 依据与边界声明 |
|---|---|---|
| **1. 已有研究中的技术** | 多分辨潜纹理+MLP (RTXNTC)、可微 BC6/BC7 端到端感知训练 (`BCf`, `DBC`, `BCF1`)、TV 促字节可压缩正则 (`arXiv:2612.12666`)、冻结特征后精修解码器 (RTXNTC/NNTC)、Analysis-by-Synthesis 解码器输出误差驱动块搜索 (NNTC BC4/BC5)、`astcenc -cw` 通道误差权重 API | 不对 TV 正则、块内低秩代理、冻结网格解码器微调（M1）或 `-cw` 接口本身宣称算法创新 |
| **2. 本项目复现的技术** | 原始 FNTC 移动管线（`M0`）、`M1`（Post-ASTC 解码器微调 + Affine 闭式最小二乘对照）、`M2`（TV / Block-TV / Block-PCA / 端点线段拟合正则）、`M3`（周期真实 ASTC 刷新 + STE）、完整 Direct ASTC `4×4..12×12` Packed/Per-Map/Mixed/Thorough 基准线 | 所有 M0~M3 均在真实 `astcenc v5.3.0` 闭环中独立复现并作为公平消融基线 |
| **3. 本项目提出的探索性方法** | (a) 基于部署态精确 Jacobian 的局部二次型度量 $M(z) = J_{\text{eff}}(z)^\top \Lambda J_{\text{eff}}(z)$ 与跨分辨率 UV footprint 散射加权（**M4-B**）；<br>(b) 解码器本征敏感度基变换 $z' = Az, W' = WA^{-1}$（**M4-D** `decoder_metric_rotation` & `small_joint_opt`）；<br>(c) 面向 4 通道多分区/双平面/双分辨率 ASTC 的合法 128-bit 块候选池（含 K-means 局部敏感度原型 `-cw`）Checkerboard 交互选择（**M4-C**） | 均严格离线执行，保持原版 128-bit `.astc` 格式与 `81` 参数解码器结构不变 |

---

## 2. 固定实验预算与真实 ASTC 闭环验证体系（Task 1）

全部核心消融严格锁定以下运行时参数，没有任何额外纹理、残差层或元数据偷渡：

- **纹理布局**：两张 RGBA8→ASTC 纹理（`Quality`: `H×W + H×W`；`Performance`: `H×W + (H/2)×(W/2)`）。
- **解码网络**：单层 `8→9` 线性投影 + 原版 `Hard-Swish`（9×9=81 参数，FP32 `330 B` 含 QSpec/激活元信息等效载荷，FP16 `165 B`），`metadata_bytes = 0`。
- **ASTC 编码器**：官方未修改 `astcenc-avx2.exe v5.3.0`（默认搜索质量 `medium`，另有 `thorough` 对照），导出后经**独立标准解码器**与字节级验证器（`all_valid_128bit == True`）检查每一个 128-bit 块合法性。
- **材质与种子**：Phase 1–2 使用 3 组代表材质（`stone_paving070` 高频石材、`composite_rusty_metal` 高跨通道关联金属、`ground_068` 复杂高频地面）× 3 种子；Phase 3 扩展至 EXP-004 全部 6 组材质（追加 `brick_092`, `fabric_084`, `metal_plates013`）× 3 种子 × `{perf_512_6x6, perf_512_8x8, qual_512_6x6, perf_1024_6x6}`。
- **软硬环境限制声明**：本机 RTX 5060 无硬件 ASTC 纹理采样器，所有 ASTC 采样与 Mip/双线性/三线性测试均基于官方解码字节流与高精度参考采样仿真器执行，明确区别于移动端真机实测。

---

## 3. ASTC 可压缩性数学诊断（Task 2）

![ASTC 可压缩性数学诊断](figures/fig01_astc_compressibility.png)

基于自研并经 `astcenc -dl` 逐像素校验一致的 128-bit ASTC 物理块解析器（[`codecs/astc_inspector.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/codecs/astc_inspector.py)）统计（详细数据表见 [`exp005_astc_analysis.md`](https://github.com/L1nkkkk/ntc_learning/blob/main/docs/research/exp005_astc_analysis.md)）：

1. **为什么不能将 ASTC 简化为 PCA 或 TV**：ASTC 128-bit 块由 `Block Mode`、1..4 个哈希程序分区（`hash52`）、受 BISE 整数范围限制的有限彩色端点线段、`Dual-Plane`（严格轴对齐单通道独立插值）以及经 4-bit 定点双线性插值降采样的 `Weight Grid` 组成。
2. **神经潜网格的结构性失配（ASTC 6×6，3 材质均值）**：
   - 原始 PBR 贴图有效秩低且 1-线段拟合优异：`gt_albedo` 有效秩 **`1.370`**、1-线段正交残差 **`0.00019`**、ASTC PSNR **`38.87 dB`**；`gt_scalars_packed` 达 **`39.32 dB`**。
   - FNTC 潜在纹理几乎满秩活跃：`fntc_quality_grid0` 有效秩高达 **`2.710`**（`s1` 仅吸收 `59.0%` 方差），`line1_residual = 0.00115`（为 `gt_albedo` 的 **6.1 倍**），`fntc_perf_grid0` 达 **`0.00149`**（**7.8 倍**），导致 `Dual-Plane` 被迫启用至 **`45.1%–52.1%`**，特征图自身 ASTC PSNR 暴跌至 **`31.38–31.85 dB`**。
   - 半分辨率 `fntc_perf_grid1` 的单个 6×6 块覆盖原图 12×12 空间范围，迫使 **35.6%** 的块启用 2-Partition（Grid 0 为 18.2%），大幅挤压端点量化精度。
3. **块级局部误差预测能力**：`line1_residual`（$\rho = 0.937\text{--}0.974$）、`part2_residual`（$0.906\text{--}0.952$）与 `spatial_tv`（$0.868\text{--}0.957$）均极强预测块级真实 ASTC MSE，四特征线性模型达到 **$R^2 = 0.925\text{--}0.969$**；相反归一化 `effective_rank` 单独相关极弱（$\rho = 0.07\text{--}0.35$）。须严谨区分相关性与因果性：强压高方差细节虽可压低 `line1_residual`，但可能先损害预压缩重构质量（需经 M2 实测验证）。

---

## 4. 解码器 Jacobian 推导与真实 ASTC 误差传播（Task 3）

![Jacobian 误差传播与受控实验](figures/fig02_jacobian_error_propagation.png)

### 4.1 精确 Jacobian 与非线性验证

全部解析公式（含 `Affine`、`LeakyReLU`、`Hard-GELU`、`Hard-Swish`、`EXP-003 MLP` 及 `[0,1]` 截断、NormalGL 切面投影 Jacobian $J_{\text{norm}} = \|n\|_2^{-1}(I_3 - \hat n \hat n^\top)$）已与中心有限差分比对通过（最大误差 $< 2 \times 10^{-3}$，26/26 单测通过）。

实测 3 材质 512² 真实 ASTC 6×6 误差传播表明（详细汇总见 [`exp005_jacobian_math.md`](https://github.com/L1nkkkk/ntc_learning/blob/main/docs/research/exp005_jacobian_math.md)）：
- 一阶近似预测 $J_D(z)\varepsilon$ 与真实非线性差 $\Delta T = D_\theta(z+\varepsilon)-D_\theta(z)$ 的余弦相似度高达 **`0.974–0.991`**，高阶非线性残差仅 **`1.6%–6.2%`**。
- 逐像素空间误差相关性从潜在 MSE `||ε||²` 的 `0.758–0.875` 跃升至一阶二次型 `||J_D ε||²` 的 **`0.974–0.996`**。

### 4.2 揭示“潜在 MSE 失效”与“复杂 MLP 压缩后优势坍塌”的真实机理

| 控制实验组（Quality Hard-Swish 6×6，3 材质均值） | 潜在 $\text{MSE}(\varepsilon)$ | 材质 PSNR (dB) | 结论 |
|---|---:|---:|---|
| 真实 ASTC 6×6 误差 | 0.00101 | **31.81** | 编码器天然偏好保留部分低敏主分量 |
| 同总能量 + 同通道协方差矩阵的高斯噪声 | 0.00101 | **31.79** | 二阶误差协方差完全刻画了失真规模 |
| 同总能量 + 仅同对角方差（去除跨通道相关性） | 0.00101 | **30.29 (-1.52)** | 忽略协方差显著低估或高估输出误差 |
| 同总能量 + 各向同性独立高斯噪声 | 0.00101 | **30.18 (-1.63)** | — |
| **同总能量 + 通道随机置换的真实 ASTC 误差** | 0.00101 | **29.89 (-1.92)** | 相同潜在 MSE 落入不同特征方向导致近 2 dB 差距 |

跨架构隔离实验（Phase 2 [`phase2_controlled_arch.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp005/phase2_controlled_arch.csv)）：
- `EXP-003 MLP` 拥有更小的 Jacobian 敏感度（Perf/Qual `||J||_F = 2.24 / 2.15` vs Hard-Swish `3.43 / 3.63`；固定等强度 $\sigma=0.025$ 注入时抗扰动强 **+4.3 dB**），但其潜特征经真实 ASTC 6×6 压缩时产生了高达 **1.70×（最高 4.71×）** 的潜在误差（`0.00195` vs `0.00140` on `stone_paving070`；`0.000707` vs `0.000150` on `composite_rusty_metal`）。
- **噪声场互换因果证明（Quality 6×6）**：当把 `MLP` 的真实 ASTC 误差注入 `Hard-Swish` 网格/解码器时，PSNR 在三材质全线雪崩（`stone_paving070`: `27.79 → 25.90 dB`，`composite_rusty_metal`: `39.85 → 30.47 dB` 骤降 **9.38 dB**，`ground_068`: `27.84 → 24.37 dB`）；反之把 `Hard-Swish` 的 ASTC 误差注入 `MLP` 时全线大涨（`28.36 → 29.85`、`37.91 → 43.41`、`28.74 → 30.38 dB`）。**结论：复杂 MLP 压缩后退化主要源于特征网格不可压缩性急剧恶化，而非解码器敏感度放大。**

---

## 5. Phase 1–2 基线与核心机制实验发现（Task 4 & Task 5）

![Phase 2 核心机制对比](figures/fig03_phase2_mechanisms.png)

### 5.1 Phase 1：M1、M4-A 与 M2 扫描结果

- **M1（冻结 ASTC 资产微调解码器）** vs **Affine 最小二乘**：3 材质 × 3 种子下，`M1_post_ft` 在 `perf_6x6 / perf_8x8 / qual_6x6` 分别提升 **`+0.342 / +0.347 / +0.772 dB`**，说明 81 参数线性投影可线性吸收约 `0.3–0.8 dB` 的静态系统偏置与尺度漂移（纯 Affine 最小二乘在同条件下提升 `+0.536 / +0.608 / +1.085 dB`，但其 M0 基点与非线性表示略弱于 Hard-Swish）。
- **M4-A（全局 `-cw` 通道权重）**：在 3 材质 × 3 种子下，`M4A_jac_gamma1.0` 仅比默认均匀权重提升 **`+0.020 / +0.020 / +0.082 dB`**；尽管方向显著优于按特征方差加权（`-0.163 dB`）与随机打乱 Jacobian 权重（`-0.066 dB`），但其提升微弱。源码核查证明这是由于 `astcenc` 的 `-cw` 是**全局静态对角权重**，且不介入 `compute_avgs_and_dirs_4_comp` 主轴计算、不改变 Dual-Plane 触发逻辑，亦无法捕获同纹理及跨纹理的非对角耦合。
- **M2（训练期结构正则化扫描，`perf_512_6x6` s0 3 材质均值）**：
  - `none` 基线：`31.789 dB`（压缩前 `40.645 dB`，`latent_mse = 0.001243`，法线 `5.304°`）。
  - `tv w=0.005` (`32.246 dB`), `block_tv w=0.1` (`32.248 dB`), `block_pca w=0.05` (`32.234 dB`, 过高 `w=1.0` 压低至 `32.067 dB` 且法线退化至 `5.925°`)。
  - **`endpoint_fit w=0.05` 综合最优**：ASTC 后 **`32.340 dB (+0.551 dB)`**，`latent_mse` 减半至 `0.000589`，同时几乎不损伤压缩前质量（`40.377 dB`）与法线精度（`5.403°`），在 `M6` 下比 `w=0.25` 更高且跨材质稳定，故由脚本自动锁定为 Phase 3 统一 M2 方案。

### 5.2 Phase 2：M4-B 局部度量、M4-C 候选选择、M4-D 基变换与 M3 负面结论

1. **M4-B 局部度量与跨纹理耦合量化（3 材质 × 3 种子均值）**：
   - 在 $8 \times 8$ 局部二次型矩阵 $M(z)$ 中，**跨纹理 $4 \times 4$ 非对角子块承载了 `33.3%`（Perf）与 `40.0%`（Qual）的敏感度能量**！将两张纹理拆开独立优化必然丢失跨纹理耦合；当 `Grid 0` 由浮点变为真实 ASTC 解码图时，`Grid 1` 对应的局部块二次型发生 **`5.2%–8.0%`** 的相对 Frobenius 漂移，验证了交替更新策略的必要性。
   - 相对欧氏 MSE，局部完整二次型 `local_full` 改变了 **`45.7%–52.9%`（G0）和 `42.9%–46.1%`（G1）的候选排序**，且相对 `global_diag` 亦产生 **`41.3%–48.8%`** 的排序差异。
2. **M4-C 等预算候选选择验证（11 候选池，3 材质 × 3 种子均值）**：

   | 配置 | 单次默认 `medium` | 同 11 候选：`latent_mse`（等预算对照） | 同 11 候选：`decoder_quad` | 同 11 候选：`material_true` (2×2交替) | 单次 `thorough` 对照 |
   |---|---:|---:|---:|---:|---:|
   | `perf_512_6x6` | 31.612 dB | 31.698 (`+0.086`) | 31.879 (`+0.267`) | **32.008 (`+0.396`)** · `5.250°` | 32.049 dB (`+0.437`) |
   | `perf_512_8x8` | 30.229 dB | 30.311 (`+0.082`) | 30.478 (`+0.249`) | **30.599 (`+0.370`)** · `6.165°` | 30.643 dB (`+0.414`) |
   | `qual_512_6x6` | 31.697 dB | 31.784 (`+0.087`) | 31.988 (`+0.291`) | **32.321 (`+0.624`)** · `4.702°` | 32.110 dB (`+0.413`) |

   **关键因果证明**：在**完全相同的 11 个候选池**下，传统 `latent_mse` 选择取得了更低的潜在空间 MSE（`0.001296` vs `0.001331`），但材质重建仅提升 `~0.085 dB`；而基于真实材质重建目标的 `material_true` 将同一候选池的收益放大 **4.6～7.2 倍**（同预算净胜 `latent_mse` **`+0.310 / +0.288 / +0.537 dB`**），在 `qual_512_6x6` 上直接击败官方高耗时 `astcenc -thorough` **+0.212 dB**（且法线 `4.702° < 4.755°`）。
3. **M4-D 潜空间 `4×4` 可逆基变换发现（3 材质 × 3 种子均值）**：
   - 所有 M4-D 方法均在压缩前实现精确数学等价（`pre_quant_max_output_diff = 0.0`，`clipped_frac = 0.0`），零运行时开销。
   - **闭式特征值分解对齐（`decoder_metric_rotation`）** 表现最佳：单用默认 `-cw 1 1 1 1` 即提升 `+0.37 ~ +0.60 dB`，叠加 `-cw` 后跃升至 **`32.449 / 30.942 / 32.355 dB`**（相对未旋转提升 **`+0.817 / +0.693 / +0.576 dB`**），再组合 `M4-C + M1` 达到 **`32.928 / 31.446 / 33.467 dB`**，**在全部 3 个配置上同时胜过耗时迭代优化的 `small_joint_opt`**（`32.885 / 31.434 / 33.277 dB`），且条件数更优（`cond(A0)=1.45–1.80` vs `1.64–2.04`）。原因在于：`decoder_metric_rotation` 直接将 $M_g$ 正交对角化至 ASTC 轴向（消除非对角耦合，完美契合 ASTC `-cw` 与 Dual-Plane 轴向独立机制），而 `small_joint_opt` 优化极值跨度时会重新引入非对角耦合。因此 Phase 3 正式选用 `decoder_metric_rotation`。
   - `pca_rotation`（`+0.35 ~ +0.54 dB`）虽无解码器感知仍有助益（主要来自去相关与盒填充），但系统落后于 `decoder_metric_rotation` 约 `0.28 dB`；`constrained_scaling` 仅能重整各轴量程而无法解耦非对角敏感度，单独增益微弱（`+0.18 dB`）。
4. **M3（ASTC-in-the-loop STE 训练）负面结论（3 材质 × 3 种子均值）**：
   - 相对 `M0`，同额外训练步数对照 `M0_ext`（`+600` 正常步）提升 `+0.047 dB`；而 **M3（`+600` STE 步，每 50 步刷新真实 `astcenc`）在全部 3 个配置上反而显著恶化 `-1.147 / -1.638 / -1.025 dB`**，潜在 MSE 恶化至 `1.75–1.82×`，且耗时翻倍（`6.1–7.4s` vs `3.1s`）。即使后续强行叠加 `M4-D + M4-C + M1`，也仍落后直接从 `M0` 出发的同方案约 **`1.00–1.25 dB`**。这证实对于非连续、块级离散跳变的 `astcenc` 黑盒，朴素残差 STE 无法提供可靠优化方向。

---

## 6. 完整 M0～M6 消融实验（Task 6，6 材质 × 3 种子 × 4 配置）

![M0-M6 完整消融实验与配对提升分布](figures/fig04_ablation_m0_m6.png)

### 6.1 四配置分指标完整汇总表（每项均为 6 材质 × 3 种子 = 18 组均值）

| 配置 (`bpp_rt`) | 方案 | Pre-ASTC PSNR | **CW-PSNR (dB)** | Macro PSNR | Semantic PSNR | Albedo PSNR / SSIM | Normal Mean / P95 | Roughness PSNR | Metalness PSNR | AO / Height PSNR | Render Mean PSNR (SSIM) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `perf_512_6x6` (`4.524`) | **M0** | 40.29 | **31.66** | 32.06 | 31.72 | 33.57 / 0.842 | 4.756° / 11.67° | 32.71 | 29.15 | 30.39 / 33.01 | 32.43 (0.821) |
| | **M1** | 40.29 | **32.18** | 32.81 | 32.24 | 34.64 / 0.868 | 4.666° / 11.47° | 33.64 | 29.46 | 31.14 / 33.64 | 32.86 (0.833) |
| | **M2** | 39.84 | **32.35** | 33.07 | 32.38 | 34.54 / 0.864 | 4.723° / 11.71° | 33.84 | 29.91 | 31.50 / 34.56 | 32.93 (0.832) |
| | **M3** *(负面)* | 32.24 | **30.89** | 31.21 | 30.97 | 33.14 / 0.846 | 4.978° / 12.02° | 31.77 | 28.36 | 29.48 / 31.79 | 31.80 (0.817) |
| | **M4_cand_only** | 40.29 | **32.09** | 32.58 | 32.14 | 34.20 / 0.860 | 4.715° / 11.56° | 33.21 | 29.79 | 31.05 / 33.59 | 32.77 (0.829) |
| | **M4** *(M4-D+C)* | 40.29 | **32.75** | 33.44 | 32.79 | 35.19 / 0.884 | 4.613° / 11.38° | 34.11 | 29.86 | 32.09 / 34.65 | 33.28 (0.844) |
| | **M4+M1** | 40.29 | **32.99** | 33.91 | 33.03 | 35.88 / 0.894 | 4.602° / 11.35° | 35.08 | 29.98 | 32.33 / 34.87 | 33.41 (0.847) |
| | **M5** *(M2+M4)* | 39.84 | **33.13** | 33.96 | 33.15 | 35.66 / 0.891 | 4.477° / 11.16° | 34.72 | 30.52 | 32.44 / 35.52 | 33.64 (0.853) |
| | **M6** *(Joint)* | 39.84 | **33.30** *(+1.64)* | **34.29** | **33.33** | **36.09 / 0.896** | **4.472° / 11.12°** | **35.47** | **30.63** | **32.60 / 35.69** | **33.73 (0.854)** |
| `perf_512_8x8` (`2.510`) | **M0** | 40.29 | **30.24** | 30.74 | 30.32 | 32.40 / 0.803 | 5.600° / 13.71° | 31.46 | 26.34 | 29.15 / 31.55 | 31.00 (0.765) |
| | **M1** | 40.29 | **30.71** | 31.45 | 30.78 | 33.33 / 0.823 | 5.503° / 13.50° | 32.37 | 26.60 | 29.90 / 32.14 | 31.35 (0.774) |
| | **M2** | 39.84 | **30.81** | 31.62 | 30.86 | 33.25 / 0.823 | 5.578° / 13.84° | 32.53 | 26.91 | 30.13 / 32.89 | 31.30 (0.773) |
| | **M4** | 40.29 | **31.16** | 31.93 | 31.23 | 33.73 / 0.840 | 5.456° / 13.41° | 32.70 | 26.83 | 30.59 / 32.97 | 31.70 (0.786) |
| | **M5** | 39.84 | **31.56** | 32.46 | 31.61 | 34.22 / 0.849 | 5.296° / 13.13° | 33.36 | 27.33 | 31.00 / 33.78 | 32.01 (0.796) |
| | **M6** *(Joint)* | 39.84 | **31.73** *(+1.50)* | **32.80** | **31.78** | **34.62 / 0.854** | **5.285° / 13.09°** | **34.18** | **27.44** | **31.17 / 33.93** | **32.09 (0.798)** |
| `qual_512_6x6` (`7.233`) | **M0** | 45.51 | **32.06** | 32.16 | 32.14 | 33.69 / 0.848 | 4.204° / 10.23° | 32.52 | 30.00 | 30.82 / 32.42 | 33.17 (0.850) |
| | **M1** | 45.51 | **33.03** | 33.49 | 33.10 | 35.24 / 0.885 | 4.009° / 9.75° | 34.28 | 30.30 | 32.18 / 33.53 | 33.95 (0.868) |
| | **M2** | 45.11 | **33.13** | 33.51 | 33.19 | 34.86 / 0.874 | 4.066° / 10.05° | 34.18 | 30.40 | 32.32 / 34.17 | 34.03 (0.867) |
| | **M4** | 45.51 | **33.35** | 33.70 | 33.41 | 35.43 / 0.891 | 4.069° / 9.95° | 34.08 | 30.75 | 32.95 / 33.93 | 34.19 (0.873) |
| | **M5** | 45.11 | **34.16** | 34.70 | 34.20 | 36.27 / 0.906 | 3.849° / 9.55° | 35.34 | 30.92 | 33.85 / 35.33 | 34.86 (0.887) |
| | **M6** *(Joint)* | 45.11 | **34.44** *(+2.38)* | **35.19** | **34.48** | **36.86 / 0.915** | **3.814° / 9.46°** | **36.26** | **31.02** | **34.18 / 35.66** | **35.02 (0.889)** |
| `perf_1024_6x6` (`4.475`) | **M0** | 40.61 | **31.48** | 32.35 | 31.50 | 33.63 / 0.852 | 5.417° / 13.76° | 32.92 | 30.78 | 30.82 / 34.50 | 32.07 (0.819) |
| | **M1** | 40.61 | **31.77** | 32.81 | 31.78 | 34.31 / 0.866 | 5.371° / 13.67° | 33.48 | 31.05 | 31.25 / 34.93 | 32.30 (0.824) |
| | **M2** | 40.47 | **32.03** | 33.36 | 32.01 | 34.57 / 0.870 | 5.480° / 14.02° | 34.11 | 31.47 | 31.82 / 36.36 | 32.51 (0.826) |
| | **M4** | 40.61 | **32.34** | 33.51 | 32.33 | 35.03 / 0.884 | 5.264° / 13.40° | 34.08 | 31.29 | 32.12 / 36.13 | 32.80 (0.836) |
| | **M5** | 40.47 | **32.64** | 34.04 | 32.62 | 35.35 / 0.888 | **5.187° / 13.30°** | 34.88 | 31.83 | 32.50 / 37.14 | 33.10 (0.842) |
| | **M6** *(Joint)* | 40.47 | **32.75** *(+1.27)* | **34.28** | **32.73** | **35.71 / 0.894** | 5.188° / 13.31° | **35.30** | **31.94** | **32.65 / 37.32** | **33.15 (0.844)** |

### 6.2 配对种子增益分布与逐材质拆解

跨全部 72 组配对实验（`M_i - M0`）：
- **M1**：`+0.562 ± 0.471 dB`（`min +0.043`，中位 `+0.434`，`72/72` 为正），法线 `-0.107°`。
- **M2**：`+0.718 ± 0.468 dB`（`72/72` 为正），但法线在 `1024²` 高频图上轻微恶化（`5.417° → 5.480°`，最坏 `+0.533°`）。
- **M4** (`M4-D + M4-C`)：**`+1.040 ± 0.535 dB`**（`min +0.359`, `Q25 +0.657`, 中位 `+0.863`, `Q75 +1.325`, `max +2.791 dB`，`72/72` 为正），法线 `-0.144°`。
- **M5** (`M2 + M4`)：**`+1.510 ± 0.835 dB`**（`72/72` 为正），不仅几乎完全保留各自单独增益之和（`0.718 + 1.040 ≈ 1.76 -> 1.51` 的良性协同），而且彻底抵消了 `M2` 对法线的负面冲击，法线误差大幅下降 **`-0.292°`**。
- **M6** (`M2 + M4 + M1`)：**`+1.696 ± 0.946 dB`**（`min +0.473`, `Q25 +1.125`, 中位 `+1.478`, `Q75 +2.103`, `max +5.048 dB`，**`72/72` 为正**），法线均值降低 **`-0.304°`**。
- **分材质收益跨度（`perf_512_6x6` M6 vs M0）**：强结构/跨通道关联材质增益极显著（`composite_rusty_metal` **`+2.92 dB`**，`fabric_084` **`+2.04 dB`**，`brick_092` **`+1.60 dB`**，`metal_plates013` **`+1.48 dB`**），在极端非结构化随机高频材质上增益相对收敛（`ground_068` **`+0.98 dB`**、`stone_paving070` **`+0.83 dB`**；在 `1024²` 下约为 `+0.57–0.58 dB`）。`ground_068` 上法线角误差保持近持平（`+0.005° / +0.050°`），其余材质稳定下降 `-0.04°` 至 `-0.97°`。

---

## 7. 公平率失真边界、资产字节核算与非对称码率实验（Task 7）

![率失真曲线与 Direct ASTC Pareto 前沿](figures/fig05_rd_pareto_frontier.png)
![六组材质独立 RD 曲线](figures/fig05b_per_material_rd.png)

### 7.1 精确字节核算（无偷渡、无隐性元数据）

| 配置（`M0 / M4 / M6` 完全同字节） | ASTC 载荷 (B) | Decoder FP32 / FP16 (B) | 元数据 | 总运行载荷 (B) | 总文件包 (B) | 全 Mip 链 (B) | **运行时 bpp** | **包体 bpp** | **Mip链 bpp** | **Zlib-9 后 bpp (`M0 → M6`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `perf_512_8x8` | 81,920 | 330 / 165 | **0** | 82,250 | 82,816 | 109,642 | **2.510** | 2.527 | 3.346 | 2.374 → **2.390** (+0.7%) |
| `perf_512_6x6` | 147,920 | 330 / 165 | **0** | 148,250 | 148,816 | 198,858 | **4.524** | 4.542 | 6.069 | 4.312 → **4.350** (+0.9%) |
| `qual_512_6x6` | 236,672 | 330 / 165 | **0** | 237,002 | 237,568 | 317,194 | **7.233** | 7.250 | 9.680 | 6.903 → **6.964** (+0.9%) |
| `perf_1024_6x6` | 586,192 | 330 / 165 | **0** | 586,522 | 587,088 | 785,050 | **4.475** | 4.479 | 5.990 | 4.312 → **4.337** (+0.6%) |

*(诚实披露：在经过通用无损二次压缩 `zlib -9` 后，`M4/M6` 字节数比 `M0` 略微增加 `0.6%–0.9%`，因本征基重整放大低灵敏通道熵并提升了候选块模式多样性。)*

### 7.2 相对充分覆盖 Direct ASTC Pareto Frontier 的公平比较

在 512² 6 材质均值下（含完整 `4×4`..`12×12` 方形块、矩形块、分贴图混合块与 `thorough`）：

| 压缩方案 | 运行时 bpp | CW-PSNR (dB) | Albedo PSNR | Normal Mean / P95 | 相对 Direct Packed 位置 |
|---|---:|---:|---:|---:|---|
| `FNTC Perf (8×8, 10×10)` *(独立非对称实验 M4DA+M1)* | **2.340** | **31.07** | 34.14 | 5.59° / — | 比 `Direct 12×12` **省 13.6% 码率且高 +0.09 dB** |
| **FNTC Perf 8×8 M6** | **2.510** | **31.73** | **34.62** | **5.29° / 13.09°** | **高出 `Direct 12×12 Packed` (`2.71 bpp`, `30.99 dB`) +0.75 dB，且字节更少 7.3%** |
| Direct ASTC `12×12` Packed | 2.709 | 30.99 | 34.34 | 5.25° / 12.75° | — |
| Direct ASTC `10×10` Packed | 3.961 | 32.27 | 35.61 | 4.73° / 11.67° | — |
| `FNTC Perf (6×6, 8×8)` *(M4DA+M1)* | **4.121** | **32.54** | 35.47 | 4.79° / — | 仅加 M4-D+A+M1 即超过 `Direct 10×10` |
| **FNTC Perf 6×6 M6** | **4.524** | **33.30** | **36.09** | **4.47° / 11.12°** | **高出 `Direct 10×8 Packed` (`4.88 bpp`, `33.03 dB`) +0.27 dB，字节更少 7.2%** |
| Direct ASTC `10×8` Packed | 4.875 | 33.03 | 36.47 | 4.39° / 10.91° | — |
| Direct ASTC `8×8` Packed / Thorough | 6.000 | 34.01 / 34.55 | 37.36 / 38.04 | 4.03° / 10.08° | — |
| **FNTC Qual 6×6 M6** | **7.233** | **34.44** | **36.86** | **3.81° / 9.46°** | 超越 `Direct 8×8 / 10×6 Packed`，**仍低于 `Direct 8×6 Packed` (`8.06 bpp`, `35.14 dB`)** |
| Direct ASTC `8×6` Packed | 8.063 | 35.14 | 38.65 | 3.60° / 9.03° | — |
| Direct ASTC `6×6` Packed / Per-Map | 10.83 / 18.66 | 36.67 / 37.94 | 40.15 | 3.06° / 7.67° | FNTC 仅用于极端显存受限场景，无法在极高画质区替代 6×6 Direct |

**核心结论**：原始 **FNTC M0** 在全部比特率区间均落于 Direct ASTC Packed 帕累托前沿之下（`31.66 dB @ 4.52 bpp` 甚至低于 `32.27 dB @ 3.96 bpp`）。经过 EXP-005 改进的 **M6** 在 **2.3–4.9 bpp 低码率段首次整体穿越并超越 Direct ASTC Packed 前沿**（尤其在 `composite_rusty_metal`、`fabric_084`、`metal_plates013` 上全区间胜出，即使 `1024²` 下 `32.75 dB @ 4.47 bpp` 也跨上前沿插值线）；但在高码率段（`Qual 6×6 @ 7.23 bpp`）与高频随机纹理（`stone_paving070`, `ground_068`）上受限于单层 81 参数线性容量，**不能宣称全面击败高码率 Direct ASTC**。

---

## 8. Mipmap 与纹理过滤回归验证（Task 8）

![Task 8 Mipmap 回归验证与五级根因拆解](figures/fig06_filtering_regression.png)

1. **回归检查结论（无 Mip/亚像素劣化）**：跨越 `texel_center_mip0`、亚像素双线性（`+0.5/+0.5`、`+0.25/+0.33`）、三线性（`LOD 0.5/1.5/2.5`）及真实多级 ASTC `Mip 1..4`（3 代表材质均值）：
   - **Performance 6×6**：`M6` 在全部 Mip 级与采样模式下全面胜过 `M0`（Mip 0: `33.15 vs 31.79`; Mip 1: `33.16 vs 31.64`; Mip 2: `31.94 vs 30.80`; Mip 3: `30.06 vs 29.19`; Mip 4: `28.03 vs 27.57 dB`；亚像素 `+0.5/+0.5`: `36.70 vs 34.45 dB`; 三线性 `LOD 0.5`: `37.25 vs 35.58 dB`），法线均角误差同步改善。
   - **Quality 6×6**：`M6` 在 Mip 0～4 全面领先 `M0` **`+1.56 ～ +2.38 dB`**（Mip 4 `33.81 vs 31.63 dB`）。
2. **EXP-004 Mip 严重退化的五级受控根因拆解（[`phase3_filtering_factors.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp005/phase3_filtering_factors.csv)）**：
   - **因子 1（Quality + Affine + 无截断）**：`commutativity_ab_mse < 10^{-15}`，`Method B - Method A = 0.000 dB`——线性采样与线性解码严格交换。
   - **因子 2（+ 物理 GT sRGB/Normal 归一化与输出 `[0,1]` 截断）**：差值仅 `+0.06 ～ +0.35 dB`（`psnr_b = 43.3–44.3 dB`）。
   - **因子 3（+ Hard-Swish 非线性，Quality 预设）**：引入仅 `-0.20 dB (Mip 1)` 至 `-1.40 dB (Mip 4)` 的轻微交换误差，物理重建仍达 **`42.17–45.54 dB`**。
   - **因子 4（+ Performance 半分辨率 `Grid 1` 双线性采样）**：**引发主退化雪崩**（`Method B - Method A` 暴跌至 **`-7.06 / -9.74 / -12.11 / -14.75 dB`**，物理 PSNR 从 `40.64` 坠落至 `28.73 dB`）。原因在于半分辨率 `Grid 1` 的 2×2 双线性核跨越原材质 $2^{L+1}$ 纹素尺度而非 $2^L$，彻底破坏了与物理 Mip 金字塔的尺度对齐。
   - **因子 5（+ `Grid 1` off-by-1 LOD 错配）**：额外在 Mip 0 即打掉 **`-4.67 dB`**，Mip 3 跌至 `27.14 dB`。

---

## 9. 交互式研究可视化系统（Task 9）

已扩展生成纯真实实验数据驱动的交互式研究实验室 [`docs/explainer/exp005_lab.html`](https://github.com/L1nkkkk/ntc_learning/blob/main/docs/explainer/exp005_lab.html)（由 [`exp005_data.json`](https://github.com/L1nkkkk/ntc_learning/blob/main/docs/explainer/exp005_data.json) 与 84 张真实导出的 PNG/PBR 渲染/误差热力图支撑，已在本地 HTTP + Headless Edge 下逐页验证 Page A–E 零报错渲染），并从 [`docs/explainer/fntc.html`](https://github.com/L1nkkkk/ntc_learning/blob/main/docs/explainer/fntc.html) 顶部导航直接链接：

- **Page A (ASTC Block Inspector)**：真实 `.astc` 字节流解析 128-bit Hex、Block Mode、CEM、Partition、Weight Grid、RGBA8 编码前后对比及块级 $4\times 4$ `M_block` 矩阵。
- **Page B (Decoder Jacobian Inspector)**：点击纹理任意 UV 探针查看 8D 潜特征、9×8 Jacobian 热力图、奇异值谱，并拖动 $\delta z_0..\delta z_7$ 滑块实时对比一阶 Taylor 预测与非线性 Hard-Swish 真实误差。
- **Page C (Decoder-Aware Distortion)**：切换欧氏 MSE / 全局对角 / 局部完整二次型，可视化真实特征值等失真椭圆，动态重排 11 个合法 ASTC 候选块。
- **Page D (Latent Basis Transformation)**：展示 `M4-D` 变换前后 4D 潜空间点云、精确补偿矩阵 $W' = WA^{-1}$ 与压缩前后指标对比。
- **Page E (Rate-Distortion Research Dashboard)**：在 `512²` / `1024²` 与 `runtime / package / zlib9 / mip_chain` 四种码率口径下切换绘制 Direct ASTC vs FNTC M0/M4/M6 曲线，同屏浏览 Albedo / Normal / Cook-Torrance Shaded / 8× RMSE 热力图。

---

## 10. 局限性、负面案例与待验证假设（Task 12 强制清单）

1. **实验直接支持的结论**：
   - FNTC 潜特征 4D 满秩性与 `line1_residual` 高残差是 ASTC 压缩损失的主物理成因；
   - 一阶 Jacobian 二次型准确刻画 `Hard-Swish` 下的真实 ASTC 输出敏感度各向异性，且潜在 MSE 本身不可靠；
   - 复杂 MLP 压缩后退化主要源自特征网格不可压缩性，而非解码器敏感度更大；
   - 离线闭式本征旋转 (`M4-D`) + 等预算真实材质候选块选择 (`M4-C`) + `endpoint_fit` 正则 (`M2`) + 冻结解码器微调 (`M1`) 联合管线 (`M6`) 在全部 72/72 次测试中稳定提升 **`+1.27 ～ +2.38 dB`**（总均值 **`+1.70 dB`**），且无 Mip 过滤回归。
2. **明确保留的负面结论**：
   - `M3`（周期性 ASTC + STE）在所有配置上平均下跌 `-0.81 dB`；
   - 仅靠全局静态 `-cw`（`M4-A`）增益仅 `+0.02～+0.08 dB`；
   - `M2` 单独使用虽提升 PSNR，但在部分 1024² 高频材质上会轻微增加法线角误差；
   - `M4/M6` 在 `zlib-9` 二次包体下会多占用约 `0.6%–0.9%` 磁盘空间。
3. **尚未验证的假设（Future Work）**：
   - **真实移动 GPU 真机性能与硬件三线性实测**：当前处于 RTX 5060 软仿真环境，尚未在 Adreno / Mali / Apple GPU 上实测全屏着色器带宽、寄存器压力与硬件三线性对齐行为；
   - **完整多尺度 Mip 联合感知训练**：当前仅在 Mip 0 训练并做 Mip 1–4 回归验证，如何在不降低 Mip 0 的条件下同步修复 Performance 半分辨率 `Grid 1` 跨尺度失配仍待研究；
   - **编码搜索耗时优化**：当前 `M4-C` 使用 11 个候选外部调用 `astcenc-avx2.exe` 拼装（约 `4–8 秒/512² 材质`），尚未将 $M_{\text{block}}$ 二次型直接集成进 `astcenc` C++ 源码内的分区/端点搜索阶段，若直接改写 C++ 内核有望把编码耗时降至单次编译级别。
4. **可能具有创新性的具体机制总结**：
   - 在完全不修改移动端原生 128-bit ASTC 硬件解码标准及无隐藏层 `81` 参数解码器结构的前提下，通过**（1）基于解码器局部度量特征向量的 per-grid 4×4 可逆正交对角化变换**解除跨通道耦合以适配 ASTC 轴向机制，结合**（2）面向真实解码输出的合法 128-bit 块候选池双分辨率交互重选**，构成了一条与现有 DBC/BCF1（面向训练期 BCn）及 NNTC（面向单通道仿射 BC4/5）明确区分的轻量 ASTC 解码感知离线编码途径。

---

## 11. 代码与资产交付索引

| 模块 / 文件 | 职责与核心内容 |
|---|---|
| [`ntc_lab/src/ntc_lab/codecs/astc_inspector.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/codecs/astc_inspector.py) | 128-bit ASTC 物理块全解析器、重打包器、Task 2 可压缩性统计（Bit-exact 验证） |
| [`ntc_lab/src/ntc_lab/fntc_jacobian.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/fntc_jacobian.py) | 各激活与部署后处理精确 Jacobian、一阶 Taylor 验证、跨架构与受控噪声互换实验 |
| [`ntc_lab/src/ntc_lab/codecs/astc_aware.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/codecs/astc_aware.py) | M1 (`fine_tune`/`lstsq`), M2 (`endpoint_fit`等), M3 (`ASTC-in-loop`), M4-A (`-cw`), M4-B (`M_block`), M4-C (11候选 Checkerboard), M4-D (`4×4` 可逆基变换) |
| [`ntc_lab/src/ntc_lab/exp005_rd_filtering.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp005_rd_filtering.py) | Direct ASTC Pareto (4×4..12×12+矩形+混合+Thorough)、Mip/Zlib 字节核算、Cook-Torrance 渲染器、Task 8 过滤与 5 级根因拆解 |
| [`ntc_lab/src/ntc_lab/exp005.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp005.py) & [`exp005_phases.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp005_phases.py) | Phase 1–3 全管线自动化实验调度与增量归档 |
| [`ntc_lab/src/ntc_lab/exp005_plots.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp005_plots.py) & [`exp005_explainer.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp005_explainer.py) | 7 组出版级分析图 ([`reports/exp005/figures/`](https://github.com/L1nkkkk/ntc_learning/tree/main/ntc_lab/reports/exp005/figures)) 与交互式可视化数据集导出 |
| [`ntc_lab/tests/test_exp005.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/tests/test_exp005.py) | 26 项自动单元测试（128-bit 解码对齐、Jacobian 有限差分、M4-D 等价性、PBR 渲染与字节核算） |
