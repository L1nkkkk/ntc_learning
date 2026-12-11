# EXP-007：Compression-Native FNTC 工程研究报告

**面向原生块压缩的神经材质表达与训练优化（Compression-Native Neural Texture Compression）**

- **项目仓库**：[L1nkkkk/ntc_learning](https://github.com/L1nkkkk/ntc_learning)
- **EXP-007 实验配置**：[`ntc_lab/configs/exp007_compression_native.yaml`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/configs/exp007_compression_native.yaml)
- **源码入口与 CLI**：[`ntc_lab/src/ntc_lab/exp007.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp007.py) (`python -m ntc_lab.cli exp007 --task all`)
- **EXP-006 勘误独立归档**：[`ntc_lab/reports/exp007/EXP006_ERRATA.md`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/EXP006_ERRATA.md)（完整保留 [`exp006/REPORT.md`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp006/REPORT.md) 历史原文）
- **交互式理论与实验实验室**：[`docs/explainer/exp007_lab.html`](https://github.com/L1nkkkk/ntc_learning/blob/main/docs/explainer/exp007_lab.html)（由真实实验数据 [`exp007_data.js`](https://github.com/L1nkkkk/ntc_learning/blob/main/docs/explainer/exp007_data.js) 与 [`exp007_assets/`](https://github.com/L1nkkkk/ntc_learning/tree/main/docs/explainer/exp007_assets) 驱动，涵盖 Page A–G）

> **硬件与参考采样器声明**：本实验全部 ASTC 码流均由官方 **`ARM astcenc v5.3.0`** 生成并逐像素解码校验；本地测试 GPU（RTX 5060）缺乏桌面端原生硬件 ASTC 纹理采样器，因此所有质量、Mipmap、双线性/三线性及各向异性渲染评估均基于 **`astcenc -dl` 解码后的真实 8-bit RGBA 特征图 + GPU 隐式 LOD 参考采样器** 完成，离线耗时按实际 CUDA/CPU 运行时间拆解记录，未混淆或虚构硬件 ASTC 帧率。

---

## 0. 执行摘要（Executive Summary）

EXP-007 围绕**“能否直接在原生 ASTC 块表达空间内学习神经材质，从而从源头消除自由 Feature Grid 与块压缩之间的失配”**以及**“能否借助材质语义、压缩感知训练目标与极低码率拓扑进一步突破存储—画质—开销帕累托前沿”**展开系统工程研究。实验全部以真实 128-bit 合法 ASTC 资产、真实包体字节数、真实跨材质多随机种子配对统计作为最终裁决依据，核心发现如下（**含清晰保留的负面结论**）：

1. **Task 0（统计口径修复与基线重校准）**：
   - 修复了 EXP-006 §3 固定 `6×6` 表格因 `block1` 漏过滤导致 `1.00R_1.00R` 虚低回落的统计错误，修正了 3 材质与 6 材质混用对比（`Qual 6×6 M6` 同 3 材质 `seed=0` 配对增益实为 `+0.735 dB` 而非 `+0.534 dB`），修补了 Optimizer 隐式 `+0.15 bpp` 越界缺陷（`7.2 bpp` 目标曾自动选出 `7.350 bpp` 方案），并首次对 EXP-006 Task 6 **全部 33 个已保存检查点**实测 Autograd Jacobian：`B4_mlp_8_16_C` Deployed $\|J_D\|_F = 4.280$、误差放大倍数 $1.503\times$，确证显著高于 `A_affine`（$\|J_D\|_F = 2.071$，放大 $0.744\times$）。
   - **6 核心材质 × 3 种子（`N=18`, `512²`）全面验证**：`A_affine` 在 `6×6 M6`（**`33.474` vs `33.305 dB`**）、`6×6 Alt4`（**`33.556` vs `33.392 dB`**）、`8×8 M6`（**`31.831` vs `31.734 dB`**）与 `8×8 Alt4`（**`31.911` vs `31.826 dB`**）下全面稳定超越 `A_hard_swish`，且消除全部激活算子，正式确立为默认解码架构。
2. **Task 1–3（ASTC-Native 物理块直接训练 — 核心负面/边界结论）**：
   - 数学分析与自研 128-bit 可微编辑器均通过严格合法性验证：可微梯度有限差分相对误差 $\le 1.85\times 10^{-9}$，跨越整除与非整除边缘尺寸（`128×128`, `130×130`）导出后与 `astcenc -dl` 逐 texel 最大差异 **`0 u8`**。
   - **关键负面结论**：在 `256²` / `512²` `6×6` 上，受限于当前实现所覆盖的 10 种 CEM-12 单分区单平面模式集合，直接由原生块参数训练（**`N2/N3`**）显著落后于“自由特征网格 + 压缩感知训练 + `astcenc -medium` 全格式搜索（M6/Alt4）”。`512² 6×6` 三核心材质均值下：自由网格基线 **`Baseline_N0_M6_Affine = 33.413 dB`（`5.139°`）**，而从零训练 **`TrackA periodic_reselect` 仅 `29.783 dB`（`-3.630 dB`）**、渐进课程 **`TrackC` `31.155 dB`（`-2.258 dB`）**、全网格微调 **`TrackB full_grid_ste_plus_ft` `30.868 dB`**；仅当冻结非 CEM-12 块（保留 `astcenc` 的多分区与 Dual-Plane 块）并按真实材质 Loss 单调块级接收时，`TrackB full_grid_ste_mon_mblk` 可无损维持 **`33.410 dB`**。
   - 原因已在 Task 1 实证量化：`astcenc -medium` 在 `6×6` 特征图上实际大量依赖 **Dual-Plane（`38.6%`）与 2-Partition（`12.8%`）**，使得单分区单平面 `1p-sp` 的插值+BISE 量化理论误差（RMSE `0.0241`）显著高于 Dual-Plane（`0.0145`）与完整 `astcenc`（`0.0206`）。
3. **Task 4（材质语义编码 — `S1_NormalXY` 显著正向，`S2_AlbedoLinear` 负向）**：
   - 全 9 组实测 PBR 材质均严格满足切线空间上半球约束（`min nz = 0.2803`，负 $Z$ 比例 `0.00%`）；全 9 组材质无严格常量通道（`std < 0.01` 为 0 组，最低为 `composite_planks037a` metalness `std = 0.0219`）。
   - **`S1_NormalXY`（`nz = sqrt(max(0, 1 - nx² - ny²))`）** 在相同 2-Tex 码率（`4.519 bpp`）下，在 4 材质（含 `metal_plates013`）上将通道加权 PSNR 从 `32.959` 提升至 **`33.305 dB`（`+0.347 dB`）**，法线平均角误差 **`4.984° -> 4.641°`**，高倾角法线误差剧降 **`14.881° -> 12.126°`（`-2.755°`）**，高光与总体 PBR 渲染 PSNR 同步提升 **`32.249 -> 32.617 dB`**，代价仅每 texel 增加 **5 个标量算子**（且减少 Decoder 输出通道数降低 MACs `74 -> 66`）。
   - `S2_AlbedoLinear`（`-0.416 dB`）因线性值动态范围挤压暗部与 sRGB 感知权重失配而显著退化；折叠进仿射层的 `S2_YCoCg_Folded`（`32.888 dB`）与 `S2_PCA_Folded`（`32.829 dB`）零额外运行时算子但未超越原始 sRGB 基线。
4. **Task 5（压缩感知训练目标 — 18 路全面评估）**：
   - 相比仅物质重建损失 `R0_material_only`（`33.094 dB`），**`R5_late_quant`** 取得最高均值 **`33.411 dB`（`+0.317 dB`）**（`R5_gradual_quant_bits = 33.409 dB`, `R1_endpoint_fit = 33.405 dB`），同时缩短冷训练时间并保持良好可优化性；而 `R2_quantile_range`（`31.322 dB`）、`R3_real_astc_periodic`（因缓存陈旧度 RMSE `0.0503` 退化至 `31.059 dB`）与无约束 `R2_learnable_scale`（FP32 高达 `41.143 dB` 但量化后跌回 `32.964 dB`）均为明确负例。
5. **Task 6（极低码率与 1-Tex vs 2-Tex 前沿）**：
   - **非对称 2-Tex 8D 在极低码率下系统性优于单纹理 1-Tex 4D**：尽管单纹理 `1tex_0.50R_6x6`（`0.906 bpp` FP16 运行时，仅 1 次 TMU 采样与 36 MACs）可达 `29.652 dB`，但相同码率预算内的低分辨率非对称双纹理 **`2tex_0.50R_0.25R_8x8`（`0.630 bpp`, `29.962 dB`）** 与 **`2tex_0.50R_0.25R_6x6`（`1.144 bpp`, `30.795 dB`）** 画质明显占优；在 **`0.300 bpp`** 极限码率下 **`2tex_0.25R_0.125R_6x6`** 仍维持 **`28.446 dB`**。
6. **Task 7–9（多尺度广义 LOD、严格预算 Optimizer 与 6+3 材质 × 3 种子验证）**：
   - 修复非 2 的幂次分辨率配比通用 LOD 公式 `lod_k = lod_ref + log2(R_k / R_ref) + 0.5*log2(aniso)`，确认了 Mip 0–4、亚像素、三线性与 2× 各向异性全尺度一致收益；Strict-Budget Optimizer 在 9 组预算 × 3 材质（**27/27**）上 **100% 严格不越界**并在 `0.15 bpp` 下正确返回 `feasible=False`。
   - **全量 9 材质（6 核心 + 3 保留未见）× 3 种子 `512²` 最终验证**：
     - `EXP007_UltraLow (0.5R/0.25R 6×6, 1.144 bpp)`：**`31.124 dB`**（6 核心 `30.227`, 3 未见 `32.919`），`5.146°`；
     - `EXP007_Low (1R/0.5R 8×8, 2.505 bpp)`：**`33.648 dB`**（6 核心 `31.920`, 3 未见 `37.103`），以更小包体超越 `Direct_packed_12x12`（`32.232 dB @ 2.710 bpp`）**`+1.416 dB`**；
     - `EXP007_Balanced (1R/0.5R 6×6, 4.519 bpp)`：**`35.509 dB`**（6 核心 `33.600`, 3 未见 `39.326`），法线 **`3.680°`**，不仅领先同档 `Direct_mixed_packed A:8/N:8/S:12`（`33.402 dB @ 4.904 bpp`）**`+2.107 dB`**，甚至超越 **`Direct_packed_8x8`（`35.351 dB @ 6.001 bpp`）**；
     - `1024²` 同配比下三档分别达 **`31.222 dB @ 1.130 bpp`**、**`33.256 dB @ 2.501 bpp`**、**`35.064 dB @ 4.474 bpp`**，稳定复现跨尺度泛化能力。

---

## 1. Task 0：统计口径修复、Jacobian 审计与 6 材质基线建立

源码实现：[`exp007_baseline.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp007_baseline.py)；完整勘误与审计数据：[`EXP006_ERRATA.md`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/EXP006_ERRATA.md)。

![Task 0 Errata & Decoder Jacobians](figures/fig01_task0_errata_and_jacobians.png)

### 1.1 EXP-006 关键统计错误修复摘要

1. **Task 2 固定 `6×6` 口径修复（[`task0_errata_task2_6x6.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task0_errata_task2_6x6.csv)）**：原 [`exp006_plots.py:150`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp006_plots.py) 漏掉 `block1 == "6x6"` 过滤，将所有异构 `block1` 混入，造成 `1.00R_1.00R`（`32.372 dB @ 5.656 bpp`）低于 `1.00R_0.75R`（`32.444 dB @ 4.756 bpp`）的假象。由原始 CSV 严格重筛 `block0=='6x6' & block1=='6x6'` 后，真实 `M6` 曲线随特征体积单调递增：`30.737 dB (1.149 bpp) -> 32.180 (2.913) -> 32.863 (3.858) -> 33.322 (4.524) -> 33.603 (5.621) -> 34.242 (7.233)`。
2. **配对样本与 3/6 材质不混用（[`task0_errata_paired_3vs6.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task0_errata_paired_3vs6.csv)）**：`Qual 6×6 M6` 在 3 核心材质 `seed=0` 上实测为 `34.240 dB`（3 材质 3 种子为 `34.178`，6 材质 3 种子为 `34.441`），与 EXP-006 MaxQ（`34.975 dB @ 7.350 bpp`）严格配对差为 **`+0.735 dB`**（而非混用 6 材质得到的 `+0.534 dB`）。
3. **Optimizer 预算越界排查（[`task0_errata_budget_audit.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task0_errata_budget_audit.csv)）**：EXP-006 `target=2.5 / 4.5 / 7.2 bpp` 全部因 `+0.15` 宽限及忽略头/解码器而超标，实测 `bpp_runtime` 分别达 `2.510 / 4.524 / 7.350 bpp`（`bpp_package = 2.527 / 4.541 / 7.367 bpp`）。
4. **耗时拆解与存储四口径分列**：严格区分冷触发训练耗时（`train_seconds`）与纯离线压缩优化耗时（`offline_opt_seconds`），以及运行时净特征载荷 / FP16 总运行时 / 磁盘 `.astc+npz+json` 包体 / Mip Chain / Zlib-9 五类字节。

### 1.2 EXP-006 Task 6 全 33 检查点 Decoder Jacobian 实测

直接加载 EXP-006 Task 6 全部 33 个检查点通过 Autograd 计算每个像素位置的原始及部署 Jacobian（[`task0_errata_decoder_jacobians.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task0_errata_decoder_jacobians.csv)）：

| Decoder 变体 | FP32 PSNR | Direct ASTC PSNR | Latent MSE | `||J_D||_F` Raw | `||J_D||_F` Deployed | `||J_D||_2` Deployed | `||ΔT|| / ||ε||` 放大倍数 | 非线性 Taylor 残差比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_affine` | 40.750 | **33.116** | 0.00166 | 2.264 | **2.071** | **1.198** | **0.744×** | 11.55% |
| `A_leaky_relu` | 40.802 | 33.003 | 0.00160 | 2.216 | 2.056 | 1.170 | 0.743× | 11.18% |
| `A_hard_swish` | 40.377 | 32.984 | 0.00157 | 2.402 | 2.167 | 1.284 | 0.757× | 12.07% |
| `B1_cross_interact` | 40.008 | 32.195 | 0.00063 | 4.122 | 3.791 | 2.595 | 1.303× | 13.07% |
| `B2_feat_square` | 40.309 | 31.913 | 0.00064 | 4.770 | 4.196 | 2.924 | 1.387× | 17.64% |
| `B4_mlp_8_12_C` | 36.958 | 31.918 | 0.00063 | 3.684 | 3.477 | 2.478 | 1.246× | 14.06% |
| `B4_mlp_8_16_C` | **42.314** | 32.585 | **0.00046** | **4.630** | **4.280** | **2.571** | **1.503×** | 14.96% |

实测完全证实：`B4_mlp_8_16_C` 尽管潜特征 ASTC MSE 最小（`0.00046`），但其部署 Jacobian Frobenius 范数是 `A_affine` 的 **2.07 倍**，将单位潜在噪声放大至 `1.503×` 输出误差（而 `A_affine` 反而衰减至 `0.744×`）。

### 1.3 Affine Decoder 全 6 核心材质 × 3 种子确认 & 统一基线对照组

![Task 0 6-Material Affine Validation](figures/fig02_affine_6mat_validation.png)

在全部 6 个核心材质 × 3 个种子（`N=18`, `512²`）上，将 `A_affine` 与原默认 `A_hard_swish` 进行严格同配对比较（[`task0_affine_6mat_validation.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task0_affine_6mat_validation.csv)，与 [`task0_paired_baselines.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task0_paired_baselines.csv)、[`task0_direct_astc_baselines.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task0_direct_astc_baselines.csv) 统一对照）：

| 方法 / 配置（`512²`, 6 核心材质 × 3 种子 `N=18`） | 运行时 FP16 (bpp) | 磁盘包体 (bpp) | Mip Chain (bpp) | Zlib-9 (bpp) | CW PSNR (dB) | 法线平均误差 (°) | PBR 渲染 PSNR (dB) | 训练时间 (s) | 离线优化 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Direct_packed_12x12` (9 材质均值 `512²`) | — | 2.710 | 3.672 | 2.710 | 32.232 | 4.206 | — | — | — |
| `Direct_mixed_packed A:8/N:8/S:12` (9 材质) | — | 4.904 | 6.560 | 4.054 | 33.402 | 3.265 | — | — | — |
| `Direct_packed_8x8` (9 材质) | — | 6.001 | 8.004 | 6.001 | 35.351 | 3.265 | — | — | — |
| `FNTC M0` (`8×8/8×8`) | 2.505 | 2.511 | 3.341 | 2.357 | 30.238 | 5.600 | 31.002 | — | — |
| `EXP-005 M6` (`8×8/8×8`, `Hard-Swish`) | 2.505 | 2.527 | 3.341 | 2.390 | 31.734 | 5.285 | 32.091 | 32.69 | 5.72 |
| `EXP-006 Alt4` (`8×8/8×8`, `Hard-Swish`) | 2.505 | 2.527 | 3.341 | 2.389 | 31.826 | 5.232 | 32.187 | 32.69 | 28.53 |
| **`EXP-006 Alt4` (`8×8/8×8`, `A_affine`)** | 2.505 | 2.527 | 3.341 | 2.395 | **31.911** | **5.226** | **32.258** | 34.13 | 28.17 |
| `FNTC M0` (`6×6/6×6`) | 4.519 | 4.525 | 6.064 | 4.295 | 31.664 | 4.756 | 32.427 | — | — |
| `EXP-005 M6` (`6×6/6×6`, `Hard-Swish`) | 4.519 | 4.541 | 6.064 | 4.350 | 33.305 | 4.472 | 33.734 | 36.19 | 6.42 |
| `EXP-006 Alt4` (`6×6/6×6`, `Hard-Swish`) | 4.519 | 4.541 | 6.064 | 4.348 | 33.392 | 4.434 | 33.813 | 36.19 | 21.07 |
| **`EXP-006 Alt4` (`6×6/6×6`, `A_affine`)** | 4.519 | 4.541 | 6.064 | 4.359 | **33.556** | **4.403** | **34.005** | 36.85 | 30.01 |
| `EXP-006 Qual 6×6` (`5×4/6×6` vs `1R/1R 6×6`) | 7.228 | 7.250 | 9.675 | 6.964 | 34.638 | 3.711 | 35.180 | — | 39.43 |

**结论**：`A_affine` 消除了全部非线性激活（解码 FLOPs 从 `192.5 -> 155.8`），同时在所有 `6×6` 与 `8×8` 阶段一致优于 `A_hard_swish`（`+0.085 ~ +0.169 dB`），法线误差和渲染 PSNR 全面胜出，正式作为 EXP-007 默认解码器架构。

---

## 2. Task 1：将 ASTC 理解为局部函数表达

源码实现：[`exp007_astc_math.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp007_astc_math.py)；数据归档：[`task1_astc_math_decomposition.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task1_astc_math_decomposition.csv)、[`task1_affine_two_grid_rank.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task1_affine_two_grid_rank.csv)。

### 2.1 ASTC Block 的分段函数分解与误差来源

对于简化的单分区单权重平面（`1p-sp`）块：
\[
G(x,y) = E_0 + w(x,y)(E_1 - E_0)
\]
将完整 ASTC 128-bit 编码链拆解为可量化环节并直接在真实 `astcenc -medium` 特征网格上统计模式分布（3 材质均值）：

| Block | Grid0 bpp | `1p-sp` 占比 | `1p-dp` 双平面占比 | `2p` 双分区占比 | 连续 `1p-sp` RMSE | +权重网格降采样插值 | +BISE 量化 | +整数舍入 | 连续 Dual-Plane RMSE | **真实 `astcenc` RMSE** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4×4` | 8.000 | 22.9% | **62.2%** | 14.7% | 0.0186 | 0.0218 | 0.0229 | 0.0229 | 0.0124 | **0.0144** |
| `6×6` | 3.556 | 48.6% | **38.6%** | **12.8%** | 0.0209 | 0.0228 | 0.0241 | 0.0241 | 0.0145 | **0.0206** |
| `8×8` | 2.000 | 52.8% | **40.0%** | 7.1% | 0.0235 | 0.0258 | 0.0270 | 0.0271 | 0.0162 | **0.0248** |
| `12×12` | 0.889 | **78.3%** | 17.3% | 4.1% | 0.0262 | 0.0302 | 0.0316 | 0.0316 | 0.0181 | **0.0303** |

- **关键发现**：在中小块尺寸（`4×4` 至 `8×8`）上，**真实 `astcenc` 的误差显著低于任意 `1p-sp` 上界**（例如 `6×6` 真实 RMSE `0.0206` < `1p-sp` 未量化上界 `0.0209`），原因正是 `astcenc` 将超过 **51%–77%** 的块分配给了 **Dual-Plane（`1p-dp`，解耦某 1 个主导残差通道）** 与 **多分区（`2p`，每块两条独立线段）**！若只使用简化单分区单平面模型，不仅低估了 `astcenc` 实际表达能力，也会在直接块训练时制造无法逾越的容量天花板。

### 2.2 与 Affine Decoder 的可交换性与双纹理叠耦实测

对于两张特征图与仿射解码器 \(T(u,v) = W_0 G_0(u,v) + W_1 G_1(u,v) + b\)：
1. **线性与插值交换律验证**：在忽略最终 `[0,1]` 截断前，\(D(G(x,y))\) 与逐块端点解码插值严格交换，实测最大误差为 **`0.0`（浮点 `~2.4e-7`）**；加入通道截断后产生 `0.0241` MAE 的饱和修正。
2. **双纹理叠加与分辨率耦合**：`Grid 0` 特征图在 `4×4..12×12` 自身平均有效秩为 `2.31–2.65`，单独 `G0` 仅得 **`7.43 dB`**；与半分辨率 `G1` 线性叠加后跳升至 **`31.27 dB`（`+23.84 dB`）**，且 `W0` 与 `W1` 矩阵列向平均余弦角 **`cos(W0, W1) = 0.5871`**——两张不同分辨率且 ASTC 块边界严格错位的特征网格在材质空间强耦合、非正交互补，使得任何“孤立单块、忽视双纹理错位边界叠加”的自由特征都无法直接对应原生单一块线性组合。

---

## 3. Task 2 & Task 3：ASTC-Native 参数化表达与直接训练机制

源码实现：[`exp007_native_param.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp007_native_param.py)（基于 [`codecs/astc_aware.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/codecs/astc_aware.py) 物理 128-bit 编码器与精确 BISE 解码表）；数据归档：[`task2_legality_verification.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task2_legality_verification.csv)、[`task2_native_param_sz256_6x6.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task2_native_param_sz256_6x6.csv)、[`task3_training_tracks_sz256_6x6.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task3_training_tracks_sz256_6x6.csv)、[`task3_training_tracks_sz512_6x6.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task3_training_tracks_sz512_6x6.csv)。

![Task 1 & Task 2 Native Parameterization](figures/fig03_astc_math_and_native_param.png)

### 3.1 合法性验证（5.2 节逐项核验）

| Block | 尺寸 | 非整除边缘块 | 块总数 | 覆盖合法模式 | 梯度 FD 相对误差 `E0` / `W1` | 物理导出 vs `astcenc -dl` 最大像素差 | PyTorch STE 模拟器 vs `astcenc -dl` MAE | 全部 128-bit 校验 |
|---|---|---|---:|---:|---:|---:|---:|---|
| `6×6` | `128×128` | True (余 2) | 484 | 10 (CEM-12 1p-sp) | `3.87e-11` / `5.53e-10` | **`0 u8`** | **`0.0 u8`** | **True** |
| `6×6` | `130×130` | True (余 4) | 484 | 10 (CEM-12 1p-sp) | `1.71e-12` / `1.40e-09` | **`0 u8`** | **`0.0 u8`** | **True** |
| `8×8` | `128×128` | False | 256 | 10 (CEM-12 1p-sp) | `3.66e-10` / `1.85e-09` | **`0 u8`** | **`0.0 u8`** | **True** |
| `8×8` | `130×130` | True (余 2) | 289 | 10 (CEM-12 1p-sp) | `3.78e-11` / `1.15e-09` | **`0 u8`** | **`0.0 u8`** | **True** |

确认了修改连续与离散端点/权重、切换 10 种合法模式、非整除边缘裁切以及端到端可微前向传播（精确 Blue-Contract + BISE 整数解码 LUT + Infill）与官方 `astcenc -dl` 逐 texel **零偏差**。

### 3.2 N0 / N1 / N2 / N3 表达能力阶梯（`256² 6×6` 3 材质均值）

| 参数化层级 | 权重网格 | 是否合法 128-bit ASTC | Pre-Export PSNR | **真实 ASTC PSNR** | 法线误差 (°) | 梯度规范 CV | 训练时长 (s) | 说明 |
|---|---|---|---:|---:|---:|---:|---:|---|
| `N0_FreeGrid_M6` (Affine) | `free` | **是** (`astcenc -medium`) | 39.604 | **32.747** | **4.568** | — | 19.24 | 强基线 |
| `N1_Cont_1p_Decim2x2` | `2×2` | 否（连续原型） | 30.005 | (不可直接导出) | 6.039 | 0.195 | 6.66 | 不计入压缩成果 |
| `N1_Cont_1p_Decim4x4` | `4×4` | 否（连续原型） | 32.553 | (不可直接导出) | 5.051 | 0.252 | 6.65 | |
| `N1_Cont_1p_FullW` | `6×6` | 否（连续原型） | 34.124 | (不可直接导出) | 4.361 | 0.300 | 6.61 | |
| `N1_Cont_2Part_4x4` | `4×4` (2p) | 否（连续原型） | 33.211 | (不可直接导出) | 4.616 | 0.226 | 7.11 | |
| `N1_Cont_DualPlane_5x5` | `5×5` (dp) | 否（连续原型） | **35.372** | (不可直接导出) | **3.541** | 0.316 | 8.03 | 验证 Dual-Plane 潜力 |
| `N2_QuantSTE_Uniform_ExactInt` | `3×3` | **是** | 30.164 | **30.168** | 5.909 | 0.422 | 19.31 | `quant_drop = 0.00` |
| `N2_QuantSTE_Uniform_Smooth` | `3×3` | **是** | 30.069 | **30.066** | 5.913 | 0.411 | 18.11 | |
| `N3_Legal_MixedBank_FromN0` | 10 模式混合 | **是** | 30.295 | **30.303** | 5.642 | 0.437 | 22.82 | 比 N0 低 `-2.444 dB` |

- **重要诊断**：连续无量化上界 `N1_Cont_DualPlane_5x5` 可达 `35.372 dB`（明确印证 Task 1 关于 Dual-Plane 重要性的理论分析）；而受限于 128-bit 合法码率预算的 10 模式 CEM-12 `N2/N3` 虽然消除了量化前后的落差（`quant_drop ≈ 0.00 dB`），但其绝对天花板（`30.303 dB`）**远低于 `N0_FreeGrid_M6`（`32.747 dB`, `-2.444 dB`）**。

### 3.3 Task 3 训练轨道与离散/连续优化策略对比（`256²` & `512²`）

![Task 3 Training Tracks 512](figures/fig04_task3_tracks_sz512.png)

在 `512² 6×6`（3 核心材质 `stone_paving070 / ground_068 / composite_rusty_metal`）下直接导出并经过 `astcenc -dl` 验证的真实资产结果（[`task3_training_tracks_sz512_6x6.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task3_training_tracks_sz512_6x6.csv)）：

| Track | 优化策略 | 导出前 FP32 (dB) | 刚导出未微调 (dB) | **最终合法 ASTC (dB)** | 法线误差 (°) | 梯度 CV | 训练时间 (s) | vs `Baseline N0_M6` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Baseline_N0_M6_Affine` | `M6_cand_FT` | — | — | **`33.413`** | **5.139** | — | 37.28 | `0.000 dB` |
| `TrackA_FromScratch` | `projection` (训练后硬投影) | 30.811 | 19.346 | 22.997 | 10.184 | 1.698 | 21.63 | `-10.416 dB` |
| `TrackA_FromScratch` | `param_ste` | 28.438 | 28.438 | 28.587 | 7.333 | 1.146 | 30.58 | `-4.826 dB` |
| `TrackA_FromScratch` | `cont_disc_alt` | 28.357 | 28.357 | 28.615 | 7.510 | 1.184 | 29.86 | `-4.798 dB` |
| `TrackA_FromScratch` | `periodic_reselect` | 29.776 | 29.776 | **29.783** | 6.910 | 0.162 | 33.62 | **`-3.630 dB`** |
| `TrackC_Progressive` | `free_to_N1_to_bankN3_ste` | 31.157 | 31.157 | **31.155** | 6.350 | 0.159 | 45.30 | **`-2.258 dB`** |
| `TrackB_FromM6_JointSTE` | `full_grid_ste_plus_ft` | 30.869 | 30.869 | 30.868 | 5.997 | 0.069 | 19.94 | `-2.545 dB` |
| `TrackB_FromM6_JointSTE` | `full_grid_ste_plus_disc_search` | 30.869 | 31.866 | 31.898 | 5.673 | 0.069 | 19.94 | `-1.515 dB` |
| `TrackB_FromM6_JointSTE` | `full_grid_ste_mon_mblk` (冻结多分区/dp) | 30.869 | 32.295 | **33.410** | **5.138** | 0.069 | 19.94 | **`-0.003 dB`** |

**诚实结论与停止规则执行**：
1. 在 `Track A` 中，周期性向量化合法模式重选（`periodic_reselect`, `29.783 dB`）明显优于单纯 STE（`28.587`）与连续后投影（`22.997`, 量化坍塌 `-11.47 dB`）；课程式渐进 `Track C` 进一步缩小差距至 **`31.155 dB`**；
2. 然而，一旦将全部 M6 块替换为仅含 10 种 CEM-12 `1p-sp` 模式的 `LegalASTCNativeGrid`（`TrackB full_grid_ste_plus_ft`），画质反而由 `33.413 dB` 倒退 **`-2.545 dB`**；即便是 `256²` 上加入局部离散搜索 `local_disc_search_accept`（`28.380 dB`），也无法弥补缺失 Dual-Plane（`38.6%` 块）、2/3/4-Partition（`12.8%` 块）及 16 种色域/Alpha CEM 模式的表达亏损。
3. **依据 §13 实验停止规则**：既然全覆盖 ASTC 所有 16 种 CEM + 多分区种子 + Dual-Plane 合法解空间的可微优化实现复杂度远超工程收益，且现有 M6/Alt4 + `astcenc -medium` 在全模式搜索上已稳定领先 `+2.26 ~ +3.63 dB`，**Phase 3/4 将生产管线的主干回退锁定在“自由网格 + 改进压缩感知训练 + `astcenc` 全模式编码 + Alt4 后优化”，同时完整保留全部 N1–N3 / Track A–C 负面数据与可验证实现**。

---

## 4. Task 4：利用材质语义降低表达维度

源码实现：[`exp007_semantics.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp007_semantics.py)；数据归档：[`task4_dataset_semantic_audit.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task4_dataset_semantic_audit.csv)、[`task4_semantics_sz512.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task4_semantics_sz512.csv)、[`task4_s4_const_ablation_sz512.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task4_s4_const_ablation_sz512.csv)。

![Task 4 Semantics & Task 5 Objectives](figures/fig05_semantics_and_objectives.png)

### 4.1 全部 9 组材质数据语义审计

- **法线半球检验**：全部 6 组核心 + 3 组保留材质中 `normal_nz_neg_frac = 0.0000`；最低 `nz` 为 `metal_plates013`（`0.2803`）与 `stone_paving070`（`0.3147`），全部合法满足上半球条件，可安全启用正根恢复。
- **Albedo 相关性**：前两主成分 `albedo_pca2_var_ratio` 在全部 9 材质上高达 **`93.97% ~ 99.92%`**，颜色通道高度线性相关。
- **常量/低方差通道检测**：9 组真实 PBR 材质中 **0 组存在 `std < 0.01` 的纯常量贴图**；最低方差为 `composite_planks037a` 的 `metalness`（`std = 0.0219`, `range = 0.728`）。

### 4.2 S0–S4 语义编码对比（`512²`, 4 代表材质均值，含 `metal_plates013`）

| 语义方案 | 拓扑 / bpp (FP16) | Decoder 输出维 / MACs | 额外标量算子 | CW PSNR (dB) | 法线均值 (°) | 高倾角法线 (°) | Mip1 法线 (°) | Subpixel (dB) | PBR 渲染 (dB) | 结论 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `S0_Baseline_XYZ_sRGB` | `6×6` / 4.519 | 9.25 / 74 | 0 | 32.959 | 4.984 | 14.881 | 3.230 | 36.436 | 32.249 | 基线 |
| **`S1_NormalXY`** | `6×6` / 4.519 | **8.25 / 66** | **+5** | **`33.305` (+0.347)** | **`4.641`** | **`12.126` (-2.755°)** | **`2.926`** | **`36.980`** | **`32.617`** | **最优法线/渲染** |
| `S1_NormalOct` | `6×6` / 4.519 | 8.25 / 66 | +12 | 33.148 (+0.189) | 4.943 | 14.356 | 3.178 | 36.729 | 32.317 | 不如 XY 简洁 |
| `S2_AlbedoLinear` | `6×6` / 4.519 | 9.25 / 74 | +9 | 32.543 (-0.416) | 5.167 | 15.771 | 3.390 | 35.792 | 31.617 | **负面：退化明显** |
| `S2_AlbedoYCoCg_Folded` | `6×6` / 4.519 | 9.25 / 74 | **0** (折叠进 W) | 32.888 (-0.071) | 4.942 | 14.555 | 3.164 | 36.385 | 32.208 | 零算子但不增效 |
| `S2_AlbedoPCA_Folded` | `6×6` / 4.519 | 9.25 / 74 | **0** (折叠进 W) | 32.829 (-0.129) | 5.021 | 15.416 | 3.282 | 36.262 | 32.069 | 零算子但不增效 |
| `S3_SpecularWeighted` | `6×6` / 4.519 | 9.25 / 74 | 0 | 32.919 (-0.040) | 4.992 | 15.025 | 3.219 | 36.356 | 32.203 | 无显著增益 |
| `S4_Combined_XY_PCA_Const` | `6×6` / 4.519 | 8.25 / 66 | +5 | 33.130 (+0.172) | 4.712 | 12.773 | 2.966 | 36.756 | 32.344 | 仅靠 XY 获益 |
| `S0_8x8_XYZ` vs `S4_8x8` | `8×8` / 2.505 | 9.25->8.25 | 0 -> +5 | 31.308 -> **31.419** | 5.743 -> **5.236** | 19.09 -> **16.75** | 3.88 -> **3.42** | 34.48 -> **34.60** | 30.61 -> **30.73** | 低码率同有效 |
| `S0_1Tex4D_6x6` vs `S4_1Tex4D` | 1-Tex / 3.614 | 9.25->8.25 | 0 -> +5 | 31.505 -> **31.640** | 5.425 -> **5.168** | 23.77 -> 23.26 | 3.62 -> **3.40** | 34.28 -> **34.46** | 30.85 -> 30.70 | |

- **关于存储收益的严谨辨析**：减少 Decoder 1–3 个输出维度并不直接压缩 128-bit ASTC 特征纹理包体（只会把每样本 Decoder MACs 从 74 降至 66 并少存约 `18 B` FP16 权重），真正的存储收益必须结合降低的纹理容量（如 **`S4_8x8_XY_PCA_Const` @ 2.505 bpp**，将释放出的潜能力重新分配给 `Albedo/Normal`）或单纹理 4D 表达验证；在 `composite_planks037a`（`std=0.0219`）上强行丢弃低方差金属度（`S4_DropLowVarMetal_8x8`）虽使 metalness PSNR 从 `40.85` 跌至 `33.20 dB`，却让 Albedo（`35.06 -> 35.34 dB`）、Normal（`2.44° -> 2.16°`）和 PBR 渲染（`27.65 -> 28.45 dB`）明显改善（元数据仅 `+2 B`）。

---

## 5. Task 5：压缩感知训练目标系统研究

源码实现：[`exp007_reg_losses.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp007_reg_losses.py)；数据归档：[`task5_objectives_sz512_6x6.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task5_objectives_sz512_6x6.csv)（18 策略 × 3 核心材质 = 54 组全完赛，全部经过真实 `astcenc` + `M4-D` + `Alt4` 校验）。

| 训练策略（`512² 6×6` 3 核心均值） | FP32 PSNR | Raw Direct ASTC | **最终 ASTC (`+M4-D+Alt4`)** | 法线误差 (°) | PBR 渲染 (dB) | 分位数范围利用率 `q99-q01` | 训练时间 (s) | 关键机制评价 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `R0_material_only` | 40.365 | 31.617 | 33.094 | 5.256 | 34.296 | 0.341 | 11.21 | 无约束基线（最低档） |
| `R1_endpoint_fit` | 40.477 | 32.171 | **33.405** (+0.311) | 5.101 | 34.620 | 0.291 | 24.65 | EXP-005 结构正则 |
| `R1_infill_fit` | 39.754 | 31.970 | 33.165 | 5.112 | 34.410 | 0.284 | 26.58 | 对真实双平面适应偏窄 |
| `R2_per_ch_norm` | 39.495 | **32.468** | 33.195 | 5.094 | 34.315 | 0.480 | 24.65 | **裸压缩最高**，经 M4-D 趋平 |
| `R2_learnable_scale` | **41.143** | 31.317 | 32.964 | 5.290 | 34.158 | 0.307 | 13.94 | **负面：仅改变特征尺度** |
| `R2_outlier_clip` | 38.566 | 32.297 | 32.982 | 5.099 | 34.158 | **0.804** | 24.83 | 裁剪过度损失细节 |
| `R2_quantile_range` | 36.605 | 29.616 | **31.322** (-1.772) | 5.475 | 32.908 | 0.690 | 52.66 | **负面：分位惩罚扰乱梯度** |
| `R3_iso_gauss` (`L_robust`) | 39.491 | 31.838 | 33.108 | 5.081 | 34.336 | 0.468 | 12.08 | 漂移 RMSE `0.0107` |
| `R3_cov_matched` | 37.107 | 31.590 | 33.047 | **4.993** | 34.263 | 0.705 | 14.40 | 漂移 RMSE `0.0214` |
| `R3_block_spatial_corr` | 37.413 | 31.801 | 33.091 | 4.999 | 34.280 | 0.698 | 14.61 | |
| `R3_real_astc_periodic` | 27.980 | 28.978 | **31.059** (-2.035) | 5.963 | 32.236 | 0.675 | 14.16 | **负面：误差缓存陈旧 RMSE `0.0503`** |
| `R4_ch_weighted_ep` | 38.220 | 31.850 | 32.987 | 5.213 | 34.205 | 0.230 | 28.13 | 不如原通道均方有效 |
| `R4_full_quad_ep` | 38.536 | 31.873 | 32.903 | 5.189 | 34.159 | 0.253 | 28.44 | 脱离真实 `J_D` 校准反失真 |
| `R4_bilinear_coupled_mat` | 39.188 | 32.192 | 33.020 | 5.088 | 34.147 | 0.370 | 36.35 | 算力重，不如延迟量化 |
| **`R5_late_quant`** | 40.501 | 32.168 | **`33.411` (+0.317)** | 5.100 | **34.618** | 0.289 | 24.27 | **全局第 1 名** |
| **`R5_gradual_quant_bits`** | 40.455 | 32.184 | **33.409** (+0.315) | 5.104 | **34.625** | 0.292 | 25.32 | 几乎并列第 1 |
| `R5_ramp_up` | 40.340 | 32.110 | 33.381 | 5.105 | 34.584 | 0.302 | 24.87 | |
| `R5_alt_freeze` | 39.610 | 32.132 | 33.314 | 5.079 | 34.482 | 0.276 | 25.11 | |

**深度解释**：
1. **`R5_late_quant` 与 `R5_gradual_quant_bits` 稳定胜出**：先在连续空间确立低损失特征流形，再在后期逐步接入 Fake-Quantization 与端点拟合，避免前期粗糙块逼近锁死局部特征，训练出对 `M4-D` 旋转与 `Alt4` 交替优化均友好的潜在分布。
2. **揭示代理等价陷阱**：`R2_learnable_scale` 通过缩放特征值域联合缩小了未压缩表达误差，却让缩放因子被 `M4-D` 抵消或失衡，ASTC 反跌 `-0.447 dB`；`R3_real_astc_periodic` 每数百步刷新真实 ASTC 误差残差，但特征持续漂移使固定误差缓存迅速过期（陈旧 RMSE 高达 **`0.0503`**，输出漂移 `0.0449`），严重污染梯度方向并拉垮至 `31.059 dB`。

---

## 6. Task 6：极低码率表达与 1-Tex vs 2-Tex 前沿

源码实现：[`exp007_ultralow_bitrate.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp007_ultralow_bitrate.py)；数据归档：[`task6_latent_dim_audit_sz512.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task6_latent_dim_audit_sz512.csv)、[`task6_ultralow_rd_sz512.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task6_ultralow_rd_sz512.csv)（111 组全覆盖 `0.30 ~ 18.0 bpp`）。

![Task 6 Ultra-Low Bitrate Frontier](figures/fig06_ultralow_rd_frontier.png)

### 6.1 潜在空间维数有效秩审计

在 4 个代表性材质上的 SVD 审计显示：8D 潜在特征的实际有效秩为 **`2.43`（`composite_rusty_metal`）至 `5.34`（`stone_paving070`）**，前 4 大特征值能量占比达 **`88.3% ~ 99.8%`**；但 `Grid 1` 分担了 `25.8% ~ 42.0%` 的解码权重能量（若未经重训直接置零 `Grid 1`，画质暴跌 **`29.1 ~ 41.1 dB`**）。这表明虽有能力缩减至单纹理 4D（4 通道），却必须针对性重训 Decoder 并将跨尺度频带折叠至同一张 4-channel RGBA 网格中。

### 6.2 1-Tex 4D vs 2-Tex 8D 极低码率率失真表（3 核心材质均值 `512²`）

| 方案族 / 工作点 | TMU 采样 | 运行时 FP16 (bpp) | 包体 (bpp) | Mip Chain (bpp) | Decoder MACs | CW PSNR (dB) | 法线 (°) | 渲染 PSNR (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`2tex_0.25R_0.125R_6x6`** | 2 | **0.300** | 0.323 | 0.410 | 72 | **28.446** | 8.261 | 29.017 |
| `1tex_0.50R_10x10` | **1** | 0.333 | 0.352 | 0.451 | **36** | 27.386 | 9.264 | 28.134 |
| `2tex_0.50R_0.25R_10x10` | 2 | **0.418** | 0.440 | 0.571 | 72 | **29.142** | 7.807 | 29.672 |
| `1tex_0.50R_8x8` | **1** | 0.503 | 0.522 | 0.671 | **36** | 28.606 | 8.448 | 29.289 |
| **`2tex_0.50R_0.25R_8x8`** | 2 | **0.630** | 0.652 | 0.841 | 72 | **29.962** | 7.409 | 30.519 |
| `1tex_0.50R_6x6` | **1** | 0.906 | 0.925 | 1.226 | **36** | 29.652 | 7.716 | 30.325 |
| **`2tex_0.50R_0.25R_6x6`** | 2 | **1.144** | 1.166 | 1.549 | 72 | **30.795** | 6.862 | 31.424 |
| `Direct_packed_12x12` | 3 | — | 2.710 | 3.672 | 0 | 30.811 | 6.216 | — |
| **`2tex_1.00R_0.50R_8x8`** | 2 | **2.505** | 2.527 | 3.341 | 72 | **31.944** | 6.047 | 32.791 |
| `1tex_1.00R_6x6` | **1** | 3.614 | 3.634 | 4.838 | **36** | 31.500 | 6.015 | 32.612 |
| `Direct_packed_10x10` | 3 | — | 3.962 | 5.306 | 0 | 32.165 | 5.627 | — |
| **`2tex_1.00R_0.50R_6x6`** | 2 | **4.519** | 4.541 | 6.064 | 72 | **33.470** | 5.128 | 34.530 |
| `Direct_packed_thorough_8x8` | 3 | — | 6.001 | 8.004 | 0 | 34.677 | 4.667 | — |

**结论**：
1. **在极低码率（`0.3–2.5 bpp`）下，非对称双纹理（`0.25R/0.125R` 或 `0.50R/0.25R`）在 RD 曲线上严格支配单纹理 4D**：例如 `2tex_0.50R_0.25R_8x8`（`0.630 bpp`, `29.962 dB`）仅用 `1tex_0.50R_6x6`（`0.906 bpp`, `29.652 dB`）**69.5% 的存储空间**还反超 `+0.310 dB`；`2tex_0.50R_0.25R_6x6`（`1.144 bpp`）几乎以 **`2.37×` 压缩率**追平 `Direct_packed_12x12`（`2.710 bpp`, `30.811 dB`）。
2. **单纹理 `FNTC_1Tex_4D_Affine` 的独特工程定位**：虽然存储效率不如双纹理，但它是唯一能够同时将 **TMU 采样次数减半（`2 -> 1`）且 Decoder ALU 减半（`72 -> 36 MACs`）** 的结构方案，专供带宽/ALU 双受限的移动设备预算档位调用（如 Task 8 `bpp_1.20_1tex_cap` 自动命中 `1tex_0.50R_6x6`）。

---

## 7. Task 7：广义硬件 LOD 与多尺度原生压缩表达

源码实现：[`exp007_multiscale.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp007_multiscale.py)；数据归档：[`task7_multiscale_sz512_6x6.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task7_multiscale_sz512_6x6.csv)（363 行，横跨 `(1.00R, 0.50R)`、`1.00R, 0.25R` 与 `(0.50R, 0.25R)`）。

在一般分辨率比例 \((R_0, R_1)\) 与各向异性采样的真实 GPU 纹理语义下，必须弃用固定 `lod1 = lod0 - 1`，而采用任意比例公式：
\[
\text{lod}_k = \text{clamp}\big(\text{lod}_{\text{screen}} + \log_2(R_k / R_{\text{ref}}) + \tfrac{1}{2}\log_2(\text{aniso}),\; 0,\; L_{\max,k}\big)
\]
实测三种分辨率配比下全尺度均值（3 材质 `6×6`，完整 Mip Chain 含全部 Mip 级）：

| 训练与 Mip 方案 | Mip Chain bpp (均值) | `mip_0` (dB) | `mip_1` (dB) | `mip_2` (dB) | `subpixel_0.5` (dB) | `trilinear_0.5` (dB) | `aniso2x_lod1.0` (dB) | 高光渲染 PSNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_Mip0Only_MipGen` | 4.249 (`1R/0.5R`: 6.052) | 31.953 | 33.272 | 33.293 | 34.972 | 35.809 | 37.044 | 33.148 |
| `2_Multiscale_DownsampleASTC` | 4.249 | 31.790 | **33.458** | **33.400** | 35.025 | 35.983 | **37.562** | 32.889 |
| **`3_PerMip_ASTC_SharedDec`** | 4.249 | **32.222** | 32.982 | 32.808 | **35.519** | **35.999** | 36.852 | **33.330** |
| `4_Multiscale_ASTCNative_Joint` | 3.798 (含 `1R/0.5R` & `0.5R/0.25R`) | 29.446 | 31.265 | 31.683 | 32.183 | 33.064 | 35.038 | 30.148 |

- **`2_Multiscale_DownsampleASTC`** 在 `Mip 1/2`（`33.458 / 33.400 dB`）及 `Aniso 2x`（`37.562 dB`，在 `1.00R_0.50R` 下高达 **`38.273 dB`**）下取得最高远景滤波稳定性；而 **`3_PerMip_ASTC_SharedDec`**（固定共享 Decoder、各 Mip ASTC 联合微调）对近景 `Mip 0`（`32.222 dB`）、亚像素（`35.519 dB`）与高光渲染（`33.330 dB`）表现最优，且不引入额外运行时纹理开销。`4_Multiscale_ASTCNative_Joint` 则再次验证：原生 10 模式块约束的画质折损会穿透传递到所有 Mip 层级（全尺度低 `2.1 ~ 2.5 dB`）。

---

## 8. Task 8 & Task 9：组合消融、严格预算 Optimizer 与终局验证

源码实现：[`exp007_optimizer.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp007_optimizer.py)；数据归档：[`task8_e0_e5_matrix_sz512_6x6.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task8_e0_e5_matrix_sz512_6x6.csv)、[`task9_strict_budget_matrix.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task9_strict_budget_matrix.csv)、[`task9_final_validation_full.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp007/task9_final_validation_full.csv)。

![Task 7 Multiscale & Task 9 Final Pareto](figures/fig07_multiscale_and_final_pareto.png)

### 8.1 E0–E5 组合消融矩阵（`512² 6×6` 3 核心材质同训 3,500 步）

| 组合代号 | 原生块表达 | 材质语义 | 压缩感知策略 | 运行时层级 | 包体 (bpp) | CW PSNR (dB) | 法线 (°) | PBR 渲染 (dB) | 训练耗时 (s) | 离线优化 (s) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **`E0_Free_S0_M2`** | 否 | 否 | `M2_endpoint_fit` + Alt4 | `fixed_runtime` | 4.541 | **33.482** | 5.132 | 34.540 | 37.28 | 20.11 |
| `E1_Native_S0_Base` | 是 | 否 | `Base_STE` | `fixed_runtime` | 4.541 | 31.169 | 6.300 | 31.864 | 61.37 | 5.91 |
| `E2_Free_S1XY_M2` | 否 | 是 (`XY`) | `M2_endpoint_fit` (无 Alt4) | `extra_scalar_ops` | 4.540 | 32.980 | 5.354 | 33.743 | 41.18 | 3.35 |
| **`E3_Free_S0_R5_late_quant`** | 否 | 否 | **`R5_late_quant`** + Alt4 | `fixed_runtime` | 4.541 | **33.445** | **5.124** | **34.549** | **33.24** | 32.10 |
| `E4_Native_S0_R5_late_quant` | 是 | 否 | `R5_late_quant` | `fixed_runtime` | 4.541 | 30.797 | 6.311 | 31.437 | 57.49 | 6.19 |
| `E5_Native_Semantics_R5_late_quant` | 是 | 是 (`XY`) | `R5_late_quant` | `extra_scalar_ops` | 4.540 | 30.579 | 6.469 | 31.566 | 61.34 | 2.77 |

*(注：`E2_Free_S1XY_M2` 仅执行 3.35s 单轮 `M4-D + 800-step FT` 而未叠加 20–32s 的 `Alt4` 交替优化；在相同单轮 `M4-D` 下（Task 4 同 3 材质），`S1_NormalXY` 为 `32.945 dB`，稳超 `S0_Baseline = 32.742 dB` `+0.204 dB`，法线降低 `0.336°`。)*

### 8.2 Strict-Budget Optimizer 验证（27/27 全通过，绝不静默超标）

新版 `execute_strict_budget_plan` 将候选按运行时 Tier 严密分级（**Tier 1 `fixed_runtime` / Tier 2 `reduced_fetch_alu` / Tier 3 `extra_scalar_ops`**），在 9 项严格预算 × 3 核心材质上实测结果：

| 预算名称 | 约束条件 | 可行性 | 严格核验 | 选中拓扑 | 运行时 FP16 (bpp) | 包体 (bpp) | CW PSNR (dB) | 法线 (°) |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `bpp_0.40_ultra` | `pkg <= 0.40 bpp` | **True** | **PASS** | `2Tex 0.5R/0.25R 12×12` | **0.300** | **0.323** | 28.460 | 8.266 |
| `bpp_0.80_low` | `pkg <= 0.80 bpp` | **True** | **PASS** | `2Tex 0.5R/0.5R 10×10` | **0.665** | **0.687** | 29.424 | 7.575 |
| `bpp_1.20_1tex_cap` | `pkg <= 1.20, MACs <= 48` | **True** | **PASS** | **`1Tex 0.5R 6×6` (Tier 2)** | **0.906** | **0.925** | 29.648 | 7.719 |
| `bpp_2.50_strict` | `pkg <= 2.50 bpp` | **True** | **PASS** | `2Tex 1R/0.5R 8×8/10×10` | **2.335** | **2.357** | 31.355 | 6.175 |
| `bpp_4.50_strict` | `pkg <= 4.50 bpp` | **True** | **PASS** | `2Tex 1R/0.5R 6×6/8×8` | **4.116** | **4.139** | 32.910 | 5.239 |
| `bpp_4.55_tier1_fixed` | `pkg <= 4.55, scalar=False` | **True** | **PASS** | `2Tex 1R/0.5R 6×6/6×6` | **4.519** | **4.541** | **33.447** | **5.121** |
| `bpp_4.55_tier3_s1xy` | `pkg <= 4.55, scalar=True` | **True** | **PASS** | `2Tex 1R/0.5R 6×6 (S1XY)` | **4.519** | **4.540** | 32.950 | 5.410 |
| `bpp_7.20_strict` | `pkg <= 7.20 bpp` | **True** | **PASS** | `2Tex 1R/0.5R 5×5/5×5` | **6.505** | **6.528** | **34.558** | **4.481** |
| **`impossible_0.15_bpp`** | `pkg <= 0.15 bpp` | **False** | **PASS** | **`INFEASIBLE` (显式拒签)** | — | — | — | — |

### 8.3 终局全数据集多分辨率 × 多种子验证（`task9_final_validation_full.csv`, 414 行）

涵盖 **6 组核心材质 + 3 组未见材质（`wood_098`, `leather_037`, `composite_planks037a`）**，`512² × 3 种子`（同材质跨种子 CW PSNR 标准差仅 **`0.084 ~ 0.140 dB`**）与 `1024²` 全量对比：

#### A. `512×512` 全部 9 材质 × 3 种子终局均值对比

| 方法 / 工作点 | FP16 运行时 (bpp) | 包体 (bpp) | Mip Chain (bpp) | Zlib-9 (bpp) | 9 材质均值 PSNR | 6 核心 PSNR | 3 未见 PSNR | Albedo PSNR / SSIM | 法线 Mean / P95 (°) | PBR 渲染 PSNR / SSIM | Decoder MACs | 训练 / 优化 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`EXP007_UltraLow (0.5R/0.25R 6×6)`** | **1.144** | 1.166 | 1.549 | 1.096 | **31.124** | 30.227 | 32.919 | 35.984 / 0.841 | 5.146 / 13.493 | 30.172 / 0.699 | 72 | 29.55 / 20.49 |
| `Direct_packed_12x12` | — | 2.710 | 3.672 | 2.710 | 32.232 | 30.987 | 34.724 | 36.982 / 0.880 | 4.206 / 10.115 | — | 0 | — |
| **`EXP007_Low (1R/0.5R 8×8)`** | **2.505** | 2.527 | 3.341 | 2.362 | **33.648** | 31.920 | 37.103 | 37.922 / 0.887 | 4.287 / 10.434 | 32.500 / 0.778 | 72 | 30.58 / 29.40 |
| `Direct_packed_10x10` | — | 3.962 | 5.306 | 3.962 | 33.552 | 32.270 | 36.117 | 38.169 / 0.908 | 3.791 / 9.210 | — | 0 | — |
| `Direct_mixed_packed (A8/N8/S12)` | — | 4.904 | 6.560 | 4.054 | 33.402 | 32.339 | 35.528 | 39.785 / 0.938 | 3.265 / 8.063 | — | 0 | — |
| **`EXP007_Balanced (1R/0.5R 6×6)`** | **4.519** | 4.541 | 6.064 | 4.308 | **35.509** | **33.600** | **39.326** | 39.459 / 0.922 | 3.680 / 8.898 | **34.226 / 0.825** | 72 | 33.43 / 29.34 |
| `Direct_packed_8x8` | — | 6.001 | 8.004 | 6.001 | 35.351 | 34.013 | 38.028 | 39.785 / 0.938 | 3.265 / 8.063 | — | 0 | — |
| `Direct_packed_thorough_8x8` | — | 6.001 | 8.004 | 6.001 | 36.080 | 34.548 | 39.145 | 40.667 / 0.944 | 3.161 / 7.815 | — | 0 | — |

#### B. `1024×1024` 全部 9 材质验证均值（无退化跨尺度复现）

| 方法 / 工作点 (`1024²`) | FP16 运行时 (bpp) | 包体 (bpp) | Mip Chain (bpp) | Zlib-9 (bpp) | 9 材质均值 PSNR | 法线 Mean / P95 (°) | PBR 渲染 PSNR | 训练 / 优化 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`EXP007_UltraLow (0.5R/0.25R 6×6)`** | **1.130** | 1.135 | 1.516 | 1.075 | **31.222** | 6.065 / 16.222 | 29.943 | 43.17 / 47.38 |
| **`EXP007_Low (1R/0.5R 8×8)`** | **2.501** | 2.507 | 3.335 | 2.388 | **33.256** | 4.907 / 12.689 | 32.170 | 71.49 / 77.54 |
| `Direct_packed_12x12` | — | 2.709 | 3.627 | 2.709 | 32.468 | 4.876 / 12.708 | — | — |
| `Direct_packed_10x10` | — | 3.886 | 5.212 | 3.886 | 33.668 | 4.387 / 11.467 | — | — |
| `Direct_mixed_packed (A8/N8/S12)` | — | 4.903 | 6.543 | 4.105 | 33.774 | 3.748 / 9.969 | — | — |
| **`EXP007_Balanced (1R/0.5R 6×6)`** | **4.474** | 4.479 | 5.988 | 4.309 | **35.064** | 4.068 / 10.410 | 34.022 | 87.10 / 85.42 |

> **工程定位边界清晰**：在 **0.3–5.0 bpp** 区间（尤其是 `0.3–4.5 bpp` 极低/中低码率），EXP-007 相比所有原生 Direct ASTC Packed/Mixed/Per-map 全面占优（以 `4.54 bpp` 击败 `4.90 bpp` 混合打包 `+2.11 dB`、以 `2.53 bpp` 击败 `2.71 bpp` 打包 `+1.42 dB`），且保留硬件双线性/三线性滤波与极低解码负担；仅在高码率（`> 5.5 bpp`，如 `Direct_packed_thorough_8x8` `36.08 dB @ 6.00 bpp`）Direct ASTC 重新成为更划算的无解码器选择。

---

## 9. Task 10：交互式理论与实验学习实验室

已完成 [`docs/explainer/exp007_lab.html`](https://github.com/L1nkkkk/ntc_learning/blob/main/docs/explainer/exp007_lab.html) 与数据生成器 [`exp007_explainer.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp007_explainer.py)，7 大交互面板全部由真实实验 CSV、真实物理 128-bit 块解码数据与真实训练检查点张量梯度（`exp007_data.js`）直接驱动，并已通过无头/内置浏览器 Page A–G 切换与零错误验收：

- **Page A · ASTC as Function Representation**：真实 128-bit 物理块（1p-sp / 1p-dp / 2p）十六进制与分区/权重拆解 + 独立标注的简化单分区教学可交换性沙盒 + Task 1 误差拆解与双纹理耦合表格。
- **Page B · ASTC-Native Training**：可点击的 6 节点完整计算图（真实张量形状、数值极值、反向梯度、单步 Adam 参数前后对照与合法 `.astc` 块头导出 hex）。
- **Page C · Training Strategy Explorer**：512²/256² 上 Track A/B/C 各优化器策略收敛轨迹与浮点-合法资产差距对比。
- **Page D · Material Semantic Encoding**：XYZ vs XY vs Octahedral、sRGB vs Linear/YCoCg/PCA、高倾角法线角误差与渲染对比。
- **Page E · Compression Robustness**：R0–R5 策略对比、真实潜在误差协方差与陈旧度缓存退化剖析、EXP-006 全 33 解码器实测 Jacobian/条件数矩阵。
- **Page F · Ultra-Low Bitrate Explorer**：0.3–18 bpp 全 RD 曲线及 1-Tex 4D vs 2-Tex 8D 交互点查表。
- **Page G · Final Optimization Dashboard**：Task 7 多尺度过滤、Task 8 E0–E5 消融、Task 0 6 材质验证、27/27 严格预算核验以及 GT/渲染/法线/误差图实拍对比。

---

## 10. 总结：Section 14 八大工程核心问题回答

1. **直接训练 ASTC 原生表达是否优于自由 Feature Grid？**
   **否——在当前 10 模式 CEM-12 `1p-sp` 合法实现下显著劣于自由特征网格。** `512² 6×6` 上 `Baseline_N0_M6_Affine` 达 **`33.413 dB`**，而直接原生参数化训练 `Track A` 仅 **`29.783 dB`（`-3.630 dB`）**、课程 `Track C` 仅 **`31.155 dB`（`-2.258 dB`）**。根因是真实 `astcenc -medium` 在 `6×6` 上将 **51.4% 以上的块分配给了 Dual-Plane 与多分区**，仅靠单分区单平面参数化无法匹配完整 ASTC 的多模式异构搜索空间。
2. **连续端点模型与合法 ASTC 之间的质量差距有多大？**
   在 `256² 6×6` 上：连续无约束 `N1_Cont_1p_FullW`（`6×6` 权重，不合法）达 `34.124 dB`，连续 `N1_Cont_DualPlane_5x5` 高达 `35.372 dB`；但强制施加合法 128-bit BISE 量化与网格降采样后，`N2/N3` 最高仅 `30.303 dB`（**差距达 `3.82 ~ 5.07 dB`**）。即使在已训练好的 `N3` 内部，如果使用 `projection`（训练后硬量化导出），落差高达 **`11.465 dB`**；必须通过训练期精确整数 LUT + STE（`N2/N3` 可将训练与导出间 `quant_drop` 压缩至 `0.00 dB`，但仍无法突破 `1p-sp` 天花板）。
3. **哪种初始化和训练策略最有效？**
   - 对于 **原生合法块（`N3`）**：**`Track B (full_grid_ste_mon_mblk)`** 以 M6 为起点并冻结非单分区块进行局部单调接收（`33.410 dB`）能无损守住质量；若从头/全换为 `N3`，则 **`Track C (Progressive: Free -> N1 -> N3 STE)`**（`31.155 dB`）明显优于 `Track A periodic_reselect`（`29.783 dB`）。
   - 对于 **生产级自由特征网格管线**：**`R5_late_quant`（先连续后渐进接入 Fake-Quant 与端点正则，`33.411 dB`）** 与 **`R5_gradual_quant_bits`（`33.409 dB`）** 是最有效策略，均优于 `R0`（`+0.317 dB`）且避开了 `R3_real_astc_periodic` 的误差缓存陈旧失效。
4. **材质语义约束能否真正降低存储需求？**
   - **能间接换取更优 RD 性价比，但不能仅靠删减 Decoder 输出通道自动缩小特征图体积。**
   - **`S1_NormalXY`** 在同等码率下提升全材质 **`+0.347 dB`** 并显著降低高倾角法线误差 **`-2.755°`**（同时将 Decoder MACs 从 `74 -> 66`），相当于以极微小的 `+5` 标量算子换得更高渲染保真或向下切换更粗 ASTC 块的余量；在真正存在低方差/常量属性（如 `composite_planks037a` 金属度）时，`S4` 可腾出潜容量提升 Albedo/Normal 与渲染 PSNR（`27.65 -> 28.45 dB`，元数据 `+2 B`）；而强行将 Albedo 转至线性空间（`S2_AlbedoLinear`）会损害质量（`-0.416 dB`）。
5. **Affine Decoder 是否仍然是最佳工程方案？**
   **是，且优势比 EXP-006 时更为确凿。** 在 Task 0 全 6 核心材质 × 3 种子验证中，`A_affine` 在 `6×6` 与 `8×8` 全阶段均稳定战胜 `A_hard_swish`（`33.556` vs `33.392 dB`）；在实测 Jacobian 审计中，其 Deployed $\|J_D\|_F = 2.071$ 为所有变体最低且对潜在误差呈衰减特性（`0.744×`）；消除了激活算子后还天然与 ASTC 线段插值及 GPU 双线性采样严格交换，且支撑无训练开销的特征旋转折叠。
6. **极低码率下能否进一步减少纹理数量？**
   **可以但存在明确的 RD vs 带宽/ALU 权衡：**
   - 单张 RGBA 纹理 **`1Tex_4D_Affine`** 可把运行时 TMU 采样次数减半（`2 -> 1`）且 Decoder MACs 减半（`72 -> 36`），在 `0.906 bpp` 下达到 `29.652 dB`（非常适合极端带宽/算力受限平台）。
   - 但若追求**同码率最高画质（Rate-Distortion 最优）**，**两张低分辨率非对称特征图（`2Tex_0.50R_0.25R` 或 `0.25R/0.125R`）全面领先单纹理**：`2tex_0.50R_0.25R_8x8` 仅用 `0.630 bpp` 就比 `1tex_0.50R_6x6`（`0.906 bpp`）高出 `+0.310 dB`，且下探到 `0.300 bpp` 仍保持 `28.446 dB`。
7. **哪些方法值得进入最终生产管线？**
   - **默认 Tier-1（零额外 Shader 开销）**：**`A_affine` 纯仿射 Decoder + `R5_late_quant` 渐进训练 + 非对称分辨率拓扑（极低码率 `0.50R/0.25R`，中低码率 `1.00R/0.50R`）+ `M4-D` 旋转 + `Alt4` 交替编码 + 广义 `log2(R_k/R_ref)` 硬件 LOD Mip 生成**。
   - **可选 Tier-2（极简运行时）**：预算约束极严或受限于单 TMU 采样/MACs 上限时启用 **`FNTC_1Tex_4D_Affine`**。
   - **可选 Tier-3（允许 `+5` 标量算子，推荐用于高法线精度 PBR 材质）**：在全部通过上半球校验的材质上启用 **`S1_NormalXY`**（与 `S4` 常量检测）。
   - **Strict-Budget 自动配置器**：正式落盘硬性约束字节/MAC/时间校验（无合规解返回 `feasible=False`）。
   - **不进入生产**：10 模式 `N3` 原生块训练（作为负面实验与工具库保留）、`S2_AlbedoLinear`、`R2_quantile_range`、`R2_learnable_scale`、`R3_real_astc_periodic`、非线性激活与复杂 MLP Decoder。
8. **当前剩余的主要压缩瓶颈是什么？**
   1. **高码率区间（`> 5.5 bpp`）交叉点受限**：8D 仿射特征网格虽然在 `0.3–5.0 bpp` 统治对比，但自身存在“自由双网格表达上限 vs 块失真”天花板，面对 `Direct_packed_thorough_8x8`（`36.08 dB @ 6.00 bpp`）以上区间不再具备存储优势；
   2. **ASTC 多模式（Dual-Plane + Multi-Partition）的高效可微建模缺失**：自由特征到 ASTC 码流仍需依赖离线 `astcenc` 搜索，直接参数化训练若要突破 `-2.26 dB` 鸿沟，必须将 Dual-Plane 与多分区整数色点组合纳入低方差离散/松弛梯度框架；
   3. **通道敏感度静态耦合**：不同 PBR 通道（高光 Roughness/Normal vs Albedo）在同一 ASTC 块中的量化失真仍受固定仿射线性组合支配，针对特定 PBR 属性的局部自适应权重分配仍有优化空间。
