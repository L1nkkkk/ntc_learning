# EXP-006：FNTC 系统性率失真优化工程报告

**Systematic Rate-Distortion Optimization for Lightweight Neural Texture Compression (FNTC)**

- **项目仓库**：[L1nkkkk/ntc_learning](https://github.com/L1nkkkk/ntc_learning)
- **EXP-006 实验配置**：[`ntc_lab/configs/exp006_rd_optimization.yaml`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/configs/exp006_rd_optimization.yaml)
- **源码入口与 CLI**：[`ntc_lab/src/ntc_lab/exp006.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp006.py) (`python -m ntc_lab.cli exp006`)
- **交互式优化实验室**：[`docs/explainer/exp006_lab.html`](https://github.com/L1nkkkk/ntc_learning/blob/main/docs/explainer/exp006_lab.html)（由真实实验导出 [`exp006_data.js`](https://github.com/L1nkkkk/ntc_learning/blob/main/docs/explainer/exp006_data.js) 驱动）
- **前期基线**：[`ntc_lab/reports/exp005/REPORT.md`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp005/REPORT.md)（EXP-001 ~ EXP-005 全部源码、配置、检查点与报告完整保留未改）

---

## 0. 执行摘要（Executive Summary）

本阶段围绕工程实际率失真性能（**同包体更高质量、同质量更小包体、零/极低解码开销、原生 GPU 128-bit ASTC 与硬件 TMU 过滤兼容**），以 EXP-005 最优方案 **M6**（`Endpoint Fit Reg -> Decoder Metric Rotation -> 11-Candidate Block Selection -> 800-step Decoder Fine-tuning`）为主要对照对象，对 FNTC 编解码全链路进行了系统性优化与实证消融（所有结果均由真实 `ARM astcenc v5.3.0` 编解码与字节级 128-bit 验证产生；本地 RTX 5060 无硬件 ASTC 采样器，双线性/三线性过滤均在参考采样器上基于官方解码特征重建执行）。

核心工程结论汇总如下（Task 0–9）：

1. **Task 0（基线复现与统一度量口径）**：
   - 跨 18 组配对实验完全精确复现 EXP-005 **M0** 与 **M6**（最大偏差 **`0.0000 dB`**）。
   - 严格区分了 9 通道材质 `81` 参数与 10 通道材质 `90` 参数、FP32 与 FP16 权重载荷、GPU 纹理净载荷与磁盘 `.astc` 包体、Mip 0 与完整 Mip Chain、`zlib -9` 二次无损压缩体积，以及 `global_mse_psnr == channel_weighted_psnr` / `mean_channel_psnr` / `macro_map_psnr` / `semantic_weighted_psnr` 四种 PSNR 口径。
2. **Task 1（非对称 ASTC 码率分配，14×14 网格搜索）**：
   - 在固定 `(1.0R, 0.5R)` 分辨率下，Grid 0（全分辨率特征图）对重建质量起绝对主导作用。采用 **Grid 0 细块 + Grid 1 粗块** 的非对称组合构造了密集严格非支配前沿：例如 **`6×6 / 8×8`**（`4.121 bpp`, `32.900 dB`）仅用相近码率就超越对称 `8×5 / 8×5`（`4.041 bpp`, `32.727 dB`）**`+0.173 dB`**；**`5×4 / 6×6`**（`7.350 bpp`, `34.715 dB`）在几乎持平 Quality `6×6` 码率（`7.233 bpp`, `34.242 dB`）下提升 **`+0.473 dB`**，同时减少运行带宽与两张半分辨特征图面积。
   - **重要边界与负面观察**：在 `(1.0R, 0.5R)` 下实际可达最高码率为 `10.010 bpp`（`4×4 / 4×4`），故 `10–16 bpp` 必须通过 Task 2 提升 Grid 1 分辨率才能触及；此外，3 材质（`N=2` 训练集）上的线性 LOMO 自适应码率分配预测器在高频指标差异极大的材质（`composite_rusty_metal` `hf_ratio=0.318` vs `stone/ground` `0.92–1.15`）上发生外推失效（`-0.232 dB` vs 固定非对称），而固定非对称平均优于对称基线 **`+0.238 dB`**，接近每材质 Oracle（差距仅 `0.062 dB`）。物理水注比 `(tr_M0 * hf0) / (tr_M1 * hf1)` 清晰解释了材质差异：高频纹理（`3.40–3.67`）偏好激进偏置 Grid 0，而超平滑材质（`0.49`）反而受益于加强 Grid 1。
3. **Task 2（Feature Grid 分辨率 × ASTC Block 联合空间容量优化）**：
   - 完整从零重训 8 种分辨率配比 × 17 种 ASTC 块格式（408 个网格点 + 102 个完整 M6 抛光前沿点），直接回答 **“空间采样密度 vs 局部块编码精度”** 核心权衡：
     - **极低码率（`< 2.5 bpp`）**：降低网格分辨率 + 使用更小 ASTC Block 完胜全分辨率粗块！在 `1.149 bpp` 下 **`(0.50R, 0.25R) 6×6/6×6`**（`30.737 dB`）超越 `(1.00R, 0.50R) 12×12/12×12`（`29.681 dB`）高达 **`+1.056 dB`**；交叉点精确位于 **`~2.51 bpp`**（`0.50R/0.25R 4×4 = 31.761 dB` vs `1.00R/0.50R 8×8 = 31.747 dB`）。
     - **中低码率（`2.5–10.0 bpp`）**：`(1.00R, 0.50R)` 与高频材质向的 `(1.00R, 0.25R)` 严格支配 `(1.00R, 1.00R)` 与 `(0.75R, 0.75R)`：例如 **`(1.00R, 0.50R) 5×5`**（`6.510 bpp`, `34.290 dB`）与 **`(1.00R, 0.25R) 5×4`**（`6.854 bpp`, `34.367 dB`）在更少字节下全面超越 Quality `(1.00R, 1.00R) 6×6`（`7.233 bpp`, `34.242 dB`）。
     - **高码率（`> 10.5 bpp`）**：仅当 `(1.00R, 0.50R)` 触及 `4×4` 块上限（`10.010 bpp`, `35.750 dB`）后，升级至 `(1.00R, 0.75R) 4×4`（`12.510 bpp`, `36.168 dB`）与 `(1.00R, 1.00R) 4×4`（`16.010 bpp`, `37.345 dB`, 法线 `2.77°`）才能继续突破容量上限。
4. **Task 3（潜在空间基变换机制隔离与实证搜索）**：
   - 9 路机制隔离消融（全部保持预量化网络输出等价，最大偏差 $\le 4.4\times 10^{-7}$）首次剥离了 EXP-005 `M4-D` 收益来源：**单纯动态范围区间重填（`3_range_scale_only`）贡献 `+0.395 dB`，占 `M4-D` 总收益（`+0.615 dB`）的 `64.2%`**；正交特征旋转（`6_metric_rot_only` `+0.349 dB`）与缩放叠加至 **`32.983 dB`**；随机正交旋转（`-0.024 dB`）无效，一般斜交可逆变换（`32.979 dB`）无额外增益。
   - **代理指标 vs 真实 ASTC 优化**：二次型敏感度边界 `surr_decoder_quad`（组内 Spearman $\rho = -0.799$）与动态范围利用率 `surr_dyn_range_util`（$\rho = +0.774$）与真实质量强相关，但可微 `Cayley` 代理优化器在逼近稳态时过度追逐单点极值导致 `-0.037 dB` 退化；相反，直接在真实 `astcenc` 上运行 **14 维 Givens 旋转 + `[0.2–0.3%]` 分位数离群裁剪坐标下降（`givens_coord_descent`, 16.8s）** 进一步提升 **`+0.231 dB`**（`32.983 -> 33.214 dB`），且 FP16 导出解码误差漂移 $< 0.001\text{ dB}$。
5. **Task 4（ASTC Block <-> Decoder 迭代交替优化）**：
   - 从 M5 出发（`33.172 dB`），将单轮 M6 扩展至最多 16 轮严格单调接受交替优化：仅使用固定初始候选池过早饱和于 `33.355 dB`；而 **`keep_history_best`（跨轮保留历史最优候选池 + 刷新 `-cw` 与重评分）** 在 8 轮内稳定收敛至 **`33.416 dB`**（平均 8.3 轮触发早停，耗时 `37.9s`），比同池饱和上限再增 `+0.061 dB`。
6. **Task 5（直接 128-bit 合法 ASTC 物理块参数微调）**：
   - 实现了支持全部 21 个 BISE 量化等级及多分区 / 双平面 / CEM-12/13 的可编辑 128-bit ASTC 解析重打包器（全块 7,396 块 262,144 像素 `astcenc -dl` 逐像素校验零误差 `diff_pixels = 0`）。
   - §7.1 连续无约束单平面原型验证自动微分梯度相对误差为 $1.9\times 10^{-11}\text{--}1.5\times 10^{-10}$（非合法格式仅作上界参考：`33.97 dB @ 6×6`）；在此基础上，从合法 M6 出发对高误差 Top-25% Grid 0 物理块执行 **离散端点 + 权重索引 + 合法 Block Mode 切换 + Decoder 联合微调**，在全部 6 组真实 `.astc` 验证中均取得严格通过 `astcenc -dl` 复核的正增益：**`6×6: 33.322 -> 33.402 dB`（`+0.080 dB`）**，**`8×8: 31.883 -> 31.945 dB`（`+0.062 dB`）**（`composite_rusty_metal` 最高达 `+0.132 dB`），但其每秒收益明显低于 Task 3/4，故定位为 `Max Quality` 终段抛光步骤。
7. **Task 6（轻量 Decoder 架构与 ASTC 可压缩性悖论）**：
   - 在真实重训 + RGBA8 + ASTC + M6 完整闭环下对比 Track A（同预算 81 参数 / 72 MACs）与 Track B（二阶交互 `a⊙b`、平方特征、低秩交互、隐藏层 MLP `8->8/12/16->C`）：
   - **明确负面结果（Track B 全部失利）**：`B4_mlp_8_16_C`（297 参数，272 MACs）虽然在未压缩 FP32 上领先全场（**`42.314 dB`**, `+1.937 dB` vs `Hard-Swish`）且潜网格原始 ASTC MSE **低 2–3 倍**，但非线性解码放大器使 `FP32 -> Direct ASTC` 暴跌 **`9.73 dB`**（`8×8` 下 **`11.40 dB`**），最终真实 `ASTC 6×6` 反比 `A_hard_swish` 低 **`-0.381 dB`**（`32.937` vs `33.318 dB`）；`B1_cross_interact` 同样落后 **`-0.755 dB`**。结论：**在单材质神经特征场场景下，增加少量解码器 ALU 不仅不能降低纹理存储，反而显著损害 ASTC 压缩率。**
   - **Track A 正收益发现**：去除非线性激活的纯仿射解码器 **`A_affine`（`Wz+b`, 81 参数, 72 MACs, 0 额外标量算子）** 在全局任意点精确与双线性纹理插值及 ASTC 端点线段插值交换顺序，取得 **`33.418 dB @ 6×6`（`+0.100 dB` vs `Hard-Swish`）** 与 **`31.786 dB @ 8×8`（`+0.038 dB`）** 的最佳表现。
8. **Task 7（Mipmap 隐式 LOD 对齐修复与多尺度联合训练）**：
   - 修复 EXP-005 遗留的半分辨率 Grid 1 LOD 错位（强制 `lod1 = lod0` 改为尊重 GPU 原生隐式导数 `lod1 = max(0, lod0 - 1)`），**零运行时开销**下直接带来 Mip 1–4 与三线性过滤 **`+0.820 ～ +5.257 dB`** 暴涨（Mip 4 `28.025 -> 33.282 dB`）；进一步加入物理线性空间与法线重归一化的 **多尺度联合训练（`3_MultiScaleJoint_HWLOD`）** 后，Mip 1 再增 **`+0.153 dB`**、三线性 `1.5` 再增 **`+0.310 dB`**（`38.266 dB`），仅以 Mip 0 `-0.125 dB` 的极微弱代价换取全尺度稳定性，同时证伪了无正则逐 Mip 微调（`4_PerMipASTCOpt` 因过拟合降低 Mip 1 可压缩性）。

---

## 1. Task 0：基线复现验证与统一度量口径

源码实现：[`exp006_baseline.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp006_baseline.py)，数据归档：[`task0_baseline_audit.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp006/task0_baseline_audit.csv)。

### 1.1 M0 与 M6 精确可复现性核验

在 EXP-005 Phase 1 代表性 3 材质 × 3 配置 × 2 方法（共 18 组）上重新触发特征抽取、Metric Rotation、11 候选池生成与 800 步微调后，与 EXP-005 官方报告归档值比对：**全部 18 组 `max |ΔPSNR| = 0.0000 dB`**，确认代码路径、随机种子及 `astcenc v5.3.0` 版本完全确定性一致。

### 1.2 统一包体与失真统计口径

| 材质 | 配置 (`preset` / `block`) | 方法 | `C` | 解码参数 | 运行时 FP32 (bpp) | 运行时 FP16 (bpp) | 磁盘包体 (bpp) | 完整 Mip Chain (bpp) | Zlib-9 包体 (bpp) | Global/CW PSNR | Mean Ch PSNR | Macro-Map PSNR | Semantic PSNR |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stone_paving070` | `perf 8×8/8×8` | `M0` | 9 | 81 | 2.510 | 2.505 | 2.527 | 3.341 | 2.464 | 26.019 | 26.764 | 27.659 | 25.942 |
| `stone_paving070` | `perf 8×8/8×8` | `M6` | 9 | 81 | 2.510 | 2.505 | 2.527 | 3.341 | 2.477 | 26.691 | 27.842 | 28.895 | 26.595 |
| `composite_rusty_metal` | `perf 6×6/6×6` | `M0` | 9 | 81 | 4.524 | 4.519 | 4.541 | 6.064 | 4.182 | 40.580 | 40.934 | 40.321 | 40.630 |
| `composite_rusty_metal` | `perf 6×6/6×6` | `M6` | 9 | 81 | 4.524 | 4.519 | 4.541 | 6.064 | 4.255 | 43.468 | 43.936 | 43.867 | 43.438 |
| `ground_068` | `qual 6×6/6×6` | `M0` | 9 | 81 | 7.233 | 7.228 | 7.250 | 9.675 | 6.967 | 27.837 | 28.010 | 28.041 | 27.834 |
| `ground_068` | `qual 6×6/6×6` | `M6` | 9 | 81 | 7.233 | 7.228 | 7.250 | 9.675 | 7.105 | 29.194 | 29.882 | 29.748 | 29.155 |

- **口径注记**：在所有后续实验中统一以 **`channel_weighted_psnr`**（数学等价于全通道全局 MSE 对应的 `global_mse_psnr`）作为主要失真度量，并同步汇报 `normal_ang_mean_deg`、`albedo_ssim` 与 Cook-Torrance `render_mean_psnr`。

---

## 2. Task 1：非对称 ASTC 码率分配

源码实现：[`exp006_rate_alloc.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp006_rate_alloc.py)，图表与数据：[`task1_rate_alloc_14x14_sweep.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp006/task1_rate_alloc_14x14_sweep.csv)、[`task1_rate_alloc_pareto_m6.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp006/task1_rate_alloc_pareto_m6.csv)。

![非对称 ASTC 14x14 码率分配 Pareto 前沿与自适应配置](figures/fig01_rate_alloc_14x14_pareto.png)

### 2.1 14×14 组合搜索与 M6 Pareto 前沿

在固定 `(1.0R, 0.5R)` 分辨率下搜索 14 种合法 2D ASTC 格式的全体 $14 \times 14 = 196$ 组配对（利用 `ASTCEncodeCache` 将每材质每块形编码复用 14 次，3 材质共完成 1,176 行基线评估后，对 56 组非支配及对称点运行完整 M6 优化）：

| 代表工作点 (`b0 / b1`) | 对称? | Runtime bpp | FP16 bpp | Mip Chain bpp | Zlib-9 bpp | Mean PSNR (dB) | Normal Mean Err (°) | Albedo SSIM | 对比同等/相近对称基线 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `12×12 / 12×12` | Yes | 1.149 | 1.144 | 1.550 | 1.079 | 29.681 | 7.171 | 0.696 | `(1.0R, 0.5R)` 最低合法点 |
| `12×10 / 8×8` | No | 1.602 | 1.597 | 2.144 | 1.512 | 30.529 | 6.848 | 0.723 | 比 `10×10/10×10` (`1.660 bpp`, `30.636`) 省 3.5% |
| `10×8 / 8×8` | No | 2.135 | 2.130 | 2.845 | 2.036 | 31.256 | 6.397 | 0.764 | 比 `10×8/10×8` (`2.041 bpp`, `31.051`) `+0.206 dB` |
| `8×8 / 8×8` | Yes | 2.510 | 2.505 | 3.341 | 2.401 | 31.749 | 6.104 | 0.789 | Performance `8×8` 基线 |
| `8×6 / 6×6` | No | 3.600 | 3.595 | 4.820 | 3.459 | 32.558 | 5.663 | 0.826 | 填补 `2.5–4.5 bpp` 低码率空白 |
| `6×6 / 8×8` | No | 4.121 | 4.116 | 5.508 | 4.003 | 32.900 | 5.258 | 0.852 | **vs 对称 `8×5/8×5` (`4.041 bpp`, `32.727`): `+0.173 dB`** |
| `6×6 / 6×6` | Yes | 4.524 | 4.519 | 6.064 | 4.392 | 33.322 | 5.186 | 0.858 | Performance `6×6` 基线 |
| `6×5 / 6×6` | No | 5.238 | 5.233 | 7.024 | 5.086 | 33.699 | 4.880 | 0.872 | 比对称 `6×6` 多 0.71 bpp 即增 `+0.377 dB` |
| `5×5 / 4×4` | No | 7.190 | 7.185 | 9.621 | 6.933 | 34.480 | 4.513 | 0.894 | 与 `Qual 6×6` (`7.233 bpp`, `34.242`) 持平下 `+0.238 dB` |
| **`5×4 / 6×6`** | **No** | **7.350** | **7.345** | **9.837** | **7.127** | **34.715** | **4.082** | **0.905** | **比 `Qual 6×6` (`7.233 bpp`, `34.242`) 高 `+0.473 dB`、法线改善 `-0.35°`** |
| `4×4 / 6×6` | No | 8.913 | 8.908 | 11.896 | 8.596 | 35.319 | 3.652 | 0.921 | 比对称 `4×4/4×4` 省 11% 存储，法线几乎不退化 |
| `4×4 / 4×4` | Yes | 10.010 | 10.005 | 13.340 | 9.603 | 35.750 | 3.585 | 0.927 | `(1.0R, 0.5R)` 最高可达码率点 |

### 2.2 自适应配置规律与负面观察

对比 4 个码率区间内 **对称基线、固定非对称最优、留一材质特征预测（LOMO OLS）与逐材质 Oracle**（[`task1_rate_alloc_adaptive.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp006/task1_rate_alloc_adaptive.csv)）：
- **固定非对称 vs 对称**：`+0.238 dB`（在 `5.0–8.0 bpp` 达 `+0.536 dB`），而逐材质 Oracle 相对统一非对称最优仅再增 **`+0.062 dB`**，说明多数场景下固定“重 Grid 0 轻 Grid 1”的非对称配比已高度稳健。
- **材质物理机制**：由 [`task1_feature_stats.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp006/task1_feature_stats.csv) 可见，`stone_paving070`（`weighted_sens_ratio_01 = 3.668`）与 `ground_068`（`3.403`）在低中码率下 Oracle 为 `6×5/10×5`、`8×6/12×10` 等极度偏向 Grid 0 的组合；而超平滑 `composite_rusty_metal`（`mat_hf = 0.000418`, `weighted_sens_ratio_01 = 0.486`）低频背景信息集中在半分辨率 Grid 1，其 Oracle 反而为 `8×8/6×6`、`6×6/5×5`、`5×5/4×4`。
- **LOMO 线性预测器的负面结果**：由于阶段 1 只有 3 个材质，留一折只有 `N=2` 个训练点去拟合 3 参数线性回归 `[1, log(tr_ratio_01), log(hf_ratio_01)]`，模型欠定导致测试到外推点 `composite_rusty_metal` 时将 `r0_pred` 截断至 `0.55`（错误选出 `10×5/4×4`，造成 `-1.49 dB` 坍塌，总体 `pred_vs_unified = -0.232 dB`）。工程上在 Task 9 自动优化器中直接采用基于阈值分段的物理启发式规则，杜绝小样本回归外推风险。

---

## 3. Task 2：Feature Grid 分辨率与空间容量优化

源码实现：[`exp006_res_budget.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp006_res_budget.py)，归档数据：[`task2_res_x_block_sweep.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp006/task2_res_x_block_sweep.csv)、[`task2_res_pareto_m6.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp006/task2_res_pareto_m6.csv)。

![分辨率与 ASTC Block 联合优化及量化落差](figures/fig02_resolution_vs_block.png)

全部 8 组网格分辨率均采用统一训练预算从零独立训练 `FlexibleResFNTCModel`（3,500 步，`endpoint_fit w=0.05`）。先观察固定 ASTC `6×6` 下的潜在空间与量化退化（3 材质均值）：

| 分辨率配置 | Grid0 / Grid1 尺寸 | Runtime bpp | FP32 PSNR | RGBA8 PSNR | ASTC `6×6` PSNR | 亚像素采样 PSNR | 法线角误差 (°) | Grid0 1-line RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `0.50R_0.25R` | `256² / 128²` | 1.043 | 32.621 | 32.606 | 29.842 | 32.201 | 7.134 | 0.0480 |
| `0.50R_0.50R` | `256² / 256²` | 1.424 | 33.046 | 33.032 | 30.104 | 32.594 | 6.897 | 0.0431 |
| `0.75R_0.50R` | `384² / 256²` | 2.521 | 35.213 | 35.185 | 31.176 | 33.950 | 6.296 | 0.0424 |
| `0.75R_0.75R` | `384² / 384²` | 3.145 | 35.698 | 35.665 | 31.434 | 34.489 | 5.965 | 0.0400 |
| `1.00R_0.25R` | `512² / 128²` | 3.752 | 38.985 | 38.860 | 31.566 | 34.496 | 5.419 | 0.0396 |
| `1.00R_0.50R` | `512² / 256²` | 4.133 | 40.377 | 40.226 | 32.180 | 35.361 | 5.403 | 0.0386 |
| `1.00R_0.75R` | `512² / 384²` | 4.756 | 41.207 | 41.039 | 32.444 | 35.942 | 5.360 | 0.0389 |
| `1.00R_1.00R` | `512² / 512²` | 5.656 | 44.681 | 44.257 | 32.372 | 36.304 | 5.123 | 0.0356 |

- **核心工程结论（空间采样密度 vs 局部块编码精度，经完整 M6 抛光后严格同码率对比）**：
  1. **`< 2.5 bpp` 极低码率段，低分辨率网格 + 精细块绝对胜出**：在相同 `1.149 bpp` 下，**`0.50R_0.25R 6×6/6×6`** 达到 **`30.737 dB`**（`normal = 6.907°`），远超 `1.00R_0.50R 12×12/12×12`（`29.681 dB`, `normal = 7.171°`）整整 **`+1.056 dB`**；在 `1.660 bpp` 下 **`0.50R_0.25R 5×5`**（`31.175 dB`）超越 `1.00R_0.50R 10×10`（`30.636 dB`）**`+0.539 dB`**。甚至可下探至 `0.305 bpp`（`0.50R_0.25R 12×12 = 28.279 dB`）。
  2. **`~2.51 bpp` 发生体制交叉**：`0.50R_0.25R 4×4/4×4`（`31.761 dB`）与 `1.00R_0.50R 8×8/8×8`（`31.747 dB`）几乎重合。
  3. **`2.5–10.0 bpp` 中低码率段，全分辨率 Grid 0 + 小容量 Grid 1 完胜双倍全分辨率**：`(1.00R, 0.50R)` 与 `(1.00R, 0.25R)` 沿整个区间处于 Pareto 前沿——如 **`1.00R_0.50R 5×5`**（`6.510 bpp`, `34.290 dB`）与 **`1.00R_0.25R 5×4`**（`6.854 bpp`, `34.367 dB`, `normal = 4.084°`）全面优于 **`1.00R_1.00R 6×6`**（`7.233 bpp`, `34.242 dB`, `normal = 4.434°`），即原版 Quality `(1.00R, 1.00R)` 在 `< 10 bpp` 下并不 Pareto 最优！
  4. **`> 10.5 bpp` 高码率段**：只有当 `(1.00R, 0.50R)` 用尽 `4×4` 块精度上限（`10.010 bpp`, `35.750 dB`）后，升级至 `1.00R_0.75R 4×4`（`12.510 bpp`, `36.168 dB`）和 `1.00R_1.00R 4×4`（`16.010 bpp`, `37.345 dB`, 法线 `2.772°`）才能释放高质量容量。

---

## 4. Task 3：潜在空间基变换进一步优化

源码实现：[`exp006_latent_opt.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp006_latent_opt.py)，数据：[`task3_latent_mechanism_isolation.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp006/task3_latent_mechanism_isolation.csv)、[`task3_latent_search_optimizers.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp006/task3_latent_search_optimizers.csv)、[`task3_latent_surrogate_correlations.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp006/task3_latent_surrogate_correlations.csv)。

![潜在空间基变换机制拆解与黑盒搜索对比](figures/fig03_latent_transform_isolation.png)

### 4.1 九路机制隔离实验（Performance ASTC 6×6，3 材质均值）

| 机制 | Pre-Quant Max Diff | RGBA8 PSNR | Latent ASTC MSE | Real ASTC 6×6 PSNR | vs Identity | FP16 Decoder PSNR | Zlib-9 bpp |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1_identity` | `0.00e+00` | 40.226 | 0.000636 | 32.368 | +0.000 | 32.368 | 4.312 |
| `2_shift_only` | `3.58e-07` | 40.243 | 0.000633 | 32.427 | +0.059 | 32.426 | 4.327 |
| **`3_range_scale_only`** | `4.17e-07` | 40.318 | 0.001737 | **32.763** | **+0.395** | 32.764 | 4.371 |
| `4_pca_rot_only` (等方缩放) | `3.97e-07` | 40.275 | 0.000900 | 32.609 | +0.241 | 32.609 | 4.350 |
| `5_pca_rot_plus_scale` | `3.97e-07` | 40.323 | 0.001694 | 32.881 | +0.513 | 32.881 | 4.374 |
| `6_metric_rot_only` (等方缩放) | `3.97e-07` | 40.274 | 0.000937 | 32.717 | +0.349 | 32.716 | 4.359 |
| **`7_metric_rot_plus_scale`** | `4.17e-07` | 40.330 | 0.001572 | **32.983** | **+0.615** | 32.981 | 4.389 |
| `8_random_orth_plus_scale` | `4.37e-07` | 40.317 | 0.001598 | 32.739 | +0.371 (`-0.024` vs #3) | 32.738 | 4.385 |
| `9_general_invertible_linear` | `3.97e-07` | 40.330 | 0.001589 | 32.979 | +0.611 | 32.980 | 4.381 |

- **关键诊断**：
  - **64.2% 的 M4-D 收益来自量化动态范围重填充**：由于 M2 训练的潜网格只占据 `[-0.5, +0.5]` 区间的一部分，单纯逐通道填满 `8-bit` 动态范围（`3_range_scale_only`）直接带来 **`+0.395 dB`**（尽管潜特征自身均方误差由 `0.000636` 增至 `0.001737`，补偿后解码权重同步缩小使材质空间误差大幅下降）；在此基础上，`Metric` 特征旋转进一步叠加 **`+0.220 dB`**（超越 PCA `+0.102 dB`，超越随机旋转 `+0.244 dB`），明确划清了旋转解耦与动态范围利用各自的真实贡献。
  - 一般可逆斜交矩阵（`9_general_invertible_linear`）未超越正交 `MetricRot+Scale`，原因在于逐通道箱式缩放等价于将任意对称正定放缩吸收到线性输出层内，而斜交混叠反而略微增大条件数与块内耦合。

### 4.2 真实 ASTC 黑盒搜索与代理指标相关性

- **代理相关性（跨 3 材质 × 33 采样点 = 99 组样本）**：`surr_decoder_quad`（组内 Spearman $\rho = -0.799$，边界越紧画质越高）、`surr_combined`（$\rho = -0.796$）、`surr_dyn_range_util`（$\rho = +0.774$）、`surr_endpoint_fit`（$\rho = +0.721$）、`surr_block_cov_offdiag`（$\rho = +0.688$）。
- **搜索方法实测对比（以 `7_metric_rot_plus_scale = 32.983 dB` 为起点）**：
  - `cayley_surrogate` (`0.82s`)：`32.946 dB`（`-0.037 dB`）——虽然代理分群相关性高达 $|\rho|=0.80$，但在 `MetricRot+Scale` 邻域内优化 `max-min` 全局跨度极易追逐个别极值点而伤害 ASTC 块均值精度。
  - `es_real_astc` (`9.83s`)：`33.073 dB`（`+0.090 dB`）
  - `random_search_real` (`14.62s`)：`33.177 dB`（`+0.194 dB`）
  - **`givens_coord_descent` (`16.76s`)**：**`33.214 dB`**（**`+0.231 dB` 超过 MetricRot+Scale，`+0.846 dB` 超过 Identity**），通过 12 个 Givens 平面微调角与 `0.2–0.3%` 温和异常分位数裁剪显著提升 ASTC 量化效率，且 **FP16 导出解码与 FP32 一致（`33.215 dB`），对 `Zlib-9` 包体几乎无影响（`+0.022 bpp`），零额外运行时计算**。

---

## 5. Task 4：ASTC Block 与 Decoder 迭代交替优化

源码实现：[`exp006_alternating.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp006_alternating.py)，数据：[`task4_alternating_curves.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp006/task4_alternating_curves.csv)、[`task4_alternating_summary.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp006/task4_alternating_summary.csv)。

![ASTC Block 与 Decoder 交替优化收敛与耗时曲线](figures/fig04_alternating_convergence.png)

严格维护当前全局最优真实 `.astc` 与解码器检查点，仅在全图官方解码确认误差严格下降时接受更新（否则自动回退并计算早停）。以 M5（`33.172 dB`）为起点的 4 种候选池策略实测结果如下（Performance `6×6`，LOCF 跨材质平均）：

| 候选池策略 | Iter 1 | Iter 2 | Iter 4 | Iter 8 | Iter 16 (早停) | 平均耗时 (s) | 平均收敛轮次 | 结论 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `fixed_initial` | 33.316 | 33.345 | 33.354 | 33.355 | 33.355 | 28.1 | 7.0 | 第 4 轮后候选池枯竭饱和 |
| `refresh_cw` | 33.328 | 33.364 | 33.379 | 33.385 | 33.385 | 43.9 | 8.0 | 新 `-cw` 重编码偶发丢弃早轮优质块 |
| **`keep_history_best`** | **33.350** | **33.391** | **33.409** | **33.416** | **33.416** | **37.9** | **8.3** | **最优性价比（保留历史精英块并叠加新解码器重评分）** |
| `high_error_region` | 33.348 | 33.387 | 33.407 | 33.414 | 33.414 | 59.4 | 9.0 | 附加高误差局部增强但略慢于 `keep_history_best` |

- **性价比切分**：前 **4 轮**已捕获 `97%` 的交替收益（`33.350 -> 33.409 dB`, ~18s），第 8 轮接近完全饱和（`33.416 dB`），故 `Balanced` 预设锁定 `4` 轮交替优化。

---

## 6. Task 5：直接优化合法 128-bit ASTC Block 参数

源码实现：[`exp006_astc_block_opt.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp006_astc_block_opt.py)，数据：[`task5_block_opt_ablation.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp006/task5_block_opt_ablation.csv)。

![直接 ASTC Block 参数优化与原型对照](figures/fig05_astc_block_opt.png)

### 6.1 128-bit 物理层实现与精确性验证

- **完整 BISE 逆编码器 (`encode_ise`)**：覆盖全部 21 种 ASTC Trit / Quint / Bit 量化等级与尾部余数分组，经单元测试与全块重打包检验验证一致。
- **物理块重解析器 (`parse_editable_block_128bit` / `pack_astc_block_128bit`)**：支持 1..4 分区、CEM 0/1/4/5/6/8/9/10/12/13、Dual-Plane 与 Void-Extent；在开发验证中修复了多分区混合 CEM 类（如 `[13, 12]` 对应 `baseclass=3`, `bc=min(2, min(classes))`）及 `all_same` 块下保留原 `baseclass` 位宽的细节，实现 `512²` 全图 **7,396 个 6×6 ASTC 块 / 262,144 像素经官方 `astcenc -dl` 重解码 0 像素差异**。

### 6.2 对照实验结果（3 材质均值）

| 方法 | 合法 128-bit ASTC? | ASTC `6×6` PSNR (dB) | ASTC `8×8` PSNR (dB) | `6×6` 额外耗时 (s) | 平均接受修改（端点 / 权重 / 模式） |
|---|---:|---:|---:|---:|---|
| `1_M0_FreeGrid_ASTC` | Yes | 31.789 | 30.357 | — | — |
| `2_M2_EndpointFit_ASTC` | Yes | 32.340 | 30.963 | — | — |
| `3_Proto7_1_Continuous_NONLEGAL` | **No** | *33.972* | *33.202* | 4.9 | §7.1 数学连续原型上界参考（`grad_rel_err = 1.9e-11..1.5e-10`） |
| `4_M6_Start` | Yes | 33.322 | 31.883 | 0.0 | 合法 ASTC 起点 |
| `5_T5_EndpointOpt` (固定权重与模式) | Yes | 33.353 (`+0.031`) | 31.909 (`+0.026`) | 6.9 | 1,379 / — / — |
| `6_T5_WeightOpt` (固定端点与模式) | Yes | 33.358 (`+0.035`) | 31.907 (`+0.024`) | 8.1 | — / 3,429 / — |
| `7_T5_EpWtModeOpt` (端点+权重+模式切换) | Yes | 33.386 (`+0.064`) | 31.933 (`+0.050`) | 14.3 | 1,379 / 3,354 / 1.3 |
| **`8_T5_JointBlockDecoder`** (2 轮联合微调) | **Yes** | **33.402 (`+0.080`)** | **31.945 (`+0.062`)** | **28.4** | `composite_rusty_metal` 最高提升 `+0.132 dB` |

- **工程判断**：与未约束连续原型（`33.97 dB`）相比，ASTC 128-bit 的离散 BISE 格点与 4-bit 权重点阵下采样限制了大幅连续移动空间；直接针对高误差块执行物理参数微调虽稳定获得 **`+0.06 ～ +0.13 dB`** 的真实合法增益，但耗时 `17–28s`，性价比低于 Task 3/4，因此在工程中作为 `Max Quality` 模式的最终可选精修环节。

---

## 7. Task 6：轻量 Decoder 表达能力优化与 ASTC 可压缩性

源码实现：[`exp006_decoders.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp006_decoders.py)，数据：[`task6_decoders_track_ab.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp006/task6_decoders_track_ab.csv)。

![Track A 与 Track B Decoder 成本-质量前沿与 ASTC 可压缩性](figures/fig06_decoder_track_ab.png)

全部 11 种 Decoder 严格在同一流程下从零联合训练 `3,500` 步（`endpoint_fit w=0.05`）、RGBA8 量化、真实 `astcenc` 编码与完整 M6 抛光（3 材质均值，含 ASTC `6×6` 与 `8×8`）：

| Track | 架构变体 | 参数量 | MACs/像素 | 额外标量算子 | FP16 权重 (B) | FP32 重建 (dB) | `6×6` Direct ASTC | `6×6` 压缩落差 | **`6×6` M6 PSNR** | **`8×8` M6 PSNR** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Track A** | **`A_affine`** | 81 | 72 | **0** | 162 | 40.750 | 33.116 | 7.635 | **33.418** | **31.786** |
| **Track A** | `A_poly2_swish` | 81 | 72 | 0 | 162 | 40.464 | 32.984 | 7.480 | 33.322 | 31.729 |
| **Track A** | `A_hard_swish` (EXP-004/005) | 81 | 72 | 0 | 162 | 40.377 | 32.984 | **7.393** | 33.318 | 31.748 |
| **Track A** | `A_leaky_relu` | 81 | 72 | 0 | 162 | 40.802 | 33.003 | 7.799 | 33.301 | 31.709 |
| **Track A** | `A_hard_gelu` | 81 | 72 | 0 | 162 | 40.682 | 32.918 | 7.764 | 33.254 | 31.643 |
| **Track B** | `B4_mlp_8_16_C` | 297 | 272 | 0 | 594 | **42.314** | 32.585 | **9.729** | 32.937 (`-0.38`) | 31.290 (`-0.46`) |
| **Track B** | `B1_cross_interact` | 117 | 108 | 4 | 234 | 40.008 | 32.195 | 7.812 | 32.562 (`-0.76`) | 30.905 (`-0.84`) |
| **Track B** | `B3_lowrank_r4` | 181 | 172 | 4 | 362 | 40.377 | 31.919 | 8.458 | 32.467 (`-0.85`) | 30.832 (`-0.92`) |
| **Track B** | `B2_feat_square` | 153 | 144 | 8 | 306 | 40.309 | 31.913 | 8.396 | 32.445 (`-0.87`) | 30.752 (`-1.00`) |
| **Track B** | `B4_mlp_8_12_C` | 225 | 204 | 0 | 450 | 36.958 | 31.917 | 5.041 | 32.219 (`-1.10`) | 30.674 (`-1.07`) |
| **Track B** | `B4_mlp_8_8_C` | 153 | 136 | 0 | 306 | 37.716 | 31.780 | 5.936 | 32.135 (`-1.18`) | 30.601 (`-1.15`) |

- **回答 §8.2 核心问题（“增加少量 ALU 计算，能否显著降低纹理带宽与存储需求？”）**：
  - **不能，反而适得其反**。`B4_mlp_8_16_C` 的潜网格原始 `latent_astc_mse`（`0.00067` on `stone_paving070`）虽比 `A_affine`（`0.00207`）低 **3.1 倍**、FP32 重建高 **`+1.94 dB`**，但其非线性隐藏层放大了局部敏感度 $\|J_D\|$，导致 ASTC 后急剧崩溃 **`9.73–11.40 dB`**；所有 Track B 非线性结构（`a⊙b`, `z⊙z`, 低秩双线性, MLP）均全线输给基础 Track A。
  - **相反地，纯线性 `A_affine` 在完全兼容硬件双线性插值与 ASTC 端点插值交换律下（$D((1-w)E_0 + wE_1) = (1-w)D(E_0) + wD(E_1)$），不仅零额外标量激活算子，更超越 `Hard-Swish` 达 **`+0.100 dB @ 6×6`、`+0.038 dB @ 8×8`**。**在单材质 8 维特征解码任务上，Decoder 应当极简甚至完全线性。**

---

## 8. Task 7：Mipmap 与硬件过滤稳定性优化

源码实现：[`exp006_multiscale.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp006_multiscale.py)，数据：[`task7_multiscale_filtering.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp006/task7_multiscale_filtering.csv)。

![多尺度 Mipmap 与三线性过滤质量对比](figures/fig07_multiscale_mip_filtering.png)

所有多尺度参考真值严格按物理语义生成（Base Color 在线性光空间做 2×2 Box 降采样、法线经均值滤波后单位化、Roughness/AO/Height 采用空间 Box 均值）。下表展示 Performance `6×6`（完整 Mip Chain 净载荷 `6.064 bpp`）在全部真实 `.astc` Mip 层与亚像素/三线性 LOD 下的 3 材质平均重建 PSNR (dB) 与法线平均角误差 (°)：

| 采样 / 过滤模式 | `1_M6_SameIndexLOD` (旧强制对齐) | `2_M6_HWImplicitLOD` (仅修 LOD) | `3_MultiScaleJoint_HWLOD` (多尺度联合训练) | `4_PerMipASTCOpt_HWLOD` (共享解码器逐 Mip 优化) | `3_MultiScaleJoint` 相对 `1_SameIndex` 增益 |
|---|---:|---:|---:|---:|---:|
| `mip_0` | 33.322 (5.19°) | 33.322 (5.19°) | 33.197 (**5.18°**) | 33.197 (5.18°) | -0.125 dB (法线略优) |
| `subpixel_0.25_0.33` | 36.319 (3.41°) | 36.319 (3.41°) | 36.195 (**3.40°**) | 36.195 (3.40°) | -0.124 dB |
| `subpixel_0.5_0.5` | 36.960 (3.02°) | 36.960 (3.02°) | 36.865 (3.02°) | 36.865 (3.02°) | -0.095 dB |
| `mip_1` | 33.183 (4.56°) | 34.003 (4.42°) | **34.156 (4.33°)** | 33.284 (4.72°) | **`+0.973 dB` (-0.23°)** |
| `trilinear_0.5` | 37.401 (2.76°) | 37.602 (2.73°) | **37.633 (2.72°)** | 37.343 (2.83°) | **`+0.232 dB`** |
| `mip_2` | 31.969 (4.33°) | 33.714 (4.11°) | **33.772 (4.08°)** | 33.657 (4.11°) | **`+1.803 dB` (-0.25°)** |
| `trilinear_1.5` | 36.213 (2.64°) | 37.956 (2.48°) | **38.266 (2.42°)** | 37.978 (2.55°) | **`+2.053 dB` (-0.22°)** |
| `mip_3` | 30.007 (4.28°) | **33.421 (3.84°)** | 33.343 (3.86°) | 33.384 (3.92°) | **`+3.336 dB` (-0.42°)** |
| `trilinear_2.5` | 34.157 (2.65°) | 37.362 (2.36°) | 37.649 (**2.33°**) | **38.023** (2.34°) | **`+3.492 dB` (-0.32°)** |
| `mip_4` | 28.025 (3.76°) | 33.282 (3.40°) | 33.056 (3.47°) | **33.411** (3.44°) | **`+5.031 dB` (-0.29°)** |

- **关键诊断**：
  1. EXP-005 曾报告的 Performance Mip 1–4 失真根源在于错误地按同下标 `lod1 = lod0` 采样半分辨率 Grid 1；一旦保持 GPU 硬件原生隐式导数（`lod1 = max(0, lod0 - 1)`），无需任何额外 Shader 逻辑即可恢复 **`+0.820 ～ +5.257 dB`**。
  2. 多尺度联合训练 `3_MultiScaleJoint_HWLOD` 进一步全面抬高 `mip_1`（`+0.153 dB`）、`mip_2`（`+0.058 dB`）与全部三线性 LOD（`+0.310 dB @ LOD 1.5`），实现从 Mip 0 到 Mip 4 全尺度稳定、法线误差稳步随尺度收敛的真实 TMU 友好特性。
  3. `4_PerMipASTCOpt_HWLOD` 在高 Mip（`trilinear_2.5`, `mip_4`）进一步小幅领先，但在 `mip_1` 反而下降 `-0.87 dB`——表明冻结共享解码器下无正则地独立优化 Mip 1 特征会破坏局部块共线性并放大 ASTC 量化落差。

---

## 9. Task 8 & Task 9：多材质泛化验证、自动优化器与总率失真评估

源码实现：[`exp006_optimizer.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp006_optimizer.py)（含 `optimize_fntc_asset` 与 `run_task8_9_extended_validation`）；归档数据：[`task8_extended_validation.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp006/task8_extended_validation.csv)、[`task8_direct_astc_frontier.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp006/task8_direct_astc_frontier.csv)、[`task9_optimizer_presets.csv`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/reports/exp006/task9_optimizer_presets.csv)。

![总体率失真 Pareto 前沿与 1024²/未见材质泛化](figures/fig08_overall_pareto_validation.png)

![代表材质 stone_paving070 的 Albedo、法线误差与 Cook-Torrance 渲染对比](figures/fig09_visual_comparisons.png)

### 9.1 扩展对照实验（6 核心 + 3 未见材质 × 3 种子 × 512²/1024²，共 105 组三联配对）

在 6 组 EXP-005 核心材质（`ground_068`, `stone_paving070`, `brick_092`, `fabric_084`, `composite_rusty_metal` 为 `9` 通道 `81` 解码参数；`metal_plates013` 为 `10` 通道 `90` 解码参数）与 3 组未参与任何调参的全新保留材质（`wood_098`, `leather_037` 为 `8` 通道 `72` 参数；`composite_planks037a` 为 `10` 通道 `90` 参数）上完成总计 `105` 组配对实验（`315` 行真实合法 `.astc` 验证资产，全部 `all_valid_128bit=True`）。其中 `EXP006_Alt` 表示“无额外搜索开销下仅启用 8 轮 `keep_history_best` 交替块-解码器优化”，不含 `Givens` 搜索与 Task 5 块精修（完整组合见 §9.3）：

| 数据集 / 分辨率 | 配置 (`block0/block1`) | 对比组 | Runtime bpp (FP32 / FP16) | 磁盘包体 (bpp) | 完整 Mip Chain (bpp) | Zlib-9 (bpp) | M0 PSNR (dB) | M6 PSNR (dB) | `EXP006_Alt` PSNR (dB) | vs M6 / 胜率 | Normal Mean / P95 (°) | Albedo SSIM | Render PSNR / SSIM | 平均耗时 (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Core 512² (6×3) | `perf 8×8/8×8` | 18 | 2.510 / 2.505 | 2.527 | 3.341 | 2.392 | 30.238 | 31.734 | **31.758** | `+0.025` (13/18) | 5.267 / 13.02 | 0.854 | 32.114 / 0.798 | 32.0 |
| Core 512² (6×3) | `perf 6×6/6×6` | 18 | 4.524 / 4.519 | 4.542 | 6.064 | 4.348 | 31.664 | 33.305 | **33.392** | **`+0.088` (18/18)** | 4.434 / 11.03 | 0.898 | 33.813 / 0.856 | 31.3 |
| Core 512² Asym | `perf 5×5/10×8` | 18 | 5.596 / 5.591 | 5.614 | 7.500 | 5.386 | 31.239 | 33.329 | **33.498** | **`+0.169` (18/18)** | 4.125 / 10.23 | 0.911 | 34.186 / 0.875 | 37.6 |
| Core 512² (6×3) | `qual 6×6/6×6` | 18 | 7.233 / 7.228 | 7.250 | 9.675 | 6.956 | 32.061 | 34.441 | **34.638** | **`+0.196` (18/18)** | 3.711 / 9.19 | 0.918 | 35.180 / 0.893 | 39.4 |
| Core 1024² (6×1) | `perf 6×6/6×6` | 6 | 4.475 / 4.474 | 4.479 | 5.988 | 4.328 | 31.642 | 32.835 | **32.888** | **`+0.053` (6/6)** | 5.151 / 13.22 | 0.893 | 33.269 / 0.845 | 91.7 |
| Unseen 512² (3×3) | `perf 8×8/8×8` | 9 | 2.510 / 2.505 | 2.527 | 3.341 | 2.284 | 35.408 | **36.883** | 36.877 | `-0.006` (5/9) | 2.442 / 5.71 | 0.951 | 32.661 / 0.722 | 55.2 |
| Unseen 512² (3×3) | `perf 6×6/6×6` | 9 | 4.524 / 4.519 | 4.541 | 6.063 | 4.199 | 36.963 | 39.057 | **39.130** | **`+0.073` (9/9)** | 2.269 / 5.02 | 0.970 | 34.406 / 0.751 | 28.9 |
| Unseen 512² Asym | `perf 5×5/10×8` | 9 | 5.596 / 5.591 | 5.613 | 7.500 | 5.206 | 36.929 | 39.500 | **39.647** | **`+0.147` (9/9)** | 2.118 / 4.75 | 0.975 | 35.107 / 0.788 | 37.6 |
| **总计 (All Paired)** | **全部 105 组** | **105** | — | — | — | — | — | — | — | **`+0.103` vs M6 (96/105) / `+2.002` vs M0 (105/105)** | — | — | — | — |

- **稳定性解读**：跨 105 组配对实验，`EXP006_Alt` 相对 M0 实现 **100% 胜率（平均 `+2.002 dB`）**，相对强基线 M6 实现 **91.4% 胜率（96/105，平均 `+0.103 dB`）**。唯一近乎持平的点出现在极低码率 `8×8` 上（`unseen_512 8×8` `-0.006 dB`），因为 `8×8` 块内自由度极低、M6 的单轮微调已逼近局部交替极值；在需要跨块耦合与更细腻权重分配的 `6×6`、`5×5/10×8` 与 `Quality 6×6` 上则达成 **100% 胜率**。

### 9.2 与 Direct ASTC Pareto Frontier 全面对比（512²）

统一比较 `Direct ASTC Packed`、`Per-Map`、`Mixed Packed`（如 `A:8×8 / N:8×8 / S:12×12`）与 `Packed Thorough` 在各自实际合法码率下的工作点：

| 对比组 | 代表方法 | Runtime bpp | 磁盘包体 (bpp) | Mip Chain (bpp) | Zlib-9 (bpp) | Core PSNR / Normal | Unseen PSNR / Normal | 对比结论 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 极低码率 (~2.5–2.7 bpp) | Direct Packed `12×12` | 2.708 | 2.710 | 3.672 | 2.710 | 30.986 (5.25°) | 34.724 (2.11°) | 基线 |
| 极低码率 (2.510 bpp) | **EXP-006 MaxQ (`8×8/8×8`)** | **2.510** | 2.527 | 3.341 | 2.422 / 2.301 | **32.102** (5.95°) | **37.274** (2.40°) | **存储少 7.3%，画质反超 `+1.12 / +2.55 dB`** |
| 低码率 (~4.0–4.9 bpp) | Direct Packed `10×10` | 3.961 | 3.962 | 5.306 | 3.962 | 32.270 (4.73°) | 36.117 (1.91°) | 基线 |
| 低码率 (~4.90 bpp) | Direct Mixed `A8/N8/S12` | 4.903 | 4.904 | 6.560 | 4.211 / 3.740 | 32.339 (4.03°) | 35.528 (1.73°) | 法线较强但 Albedo/Spec 受损 |
| 低码率 (4.524 bpp) | **EXP-006 MaxQ (`6×6/6×6`)** | **4.524** | 4.541 | 6.064 | 4.413 / 4.259 | **33.653** (5.00°) | **39.501** (2.24°) | **完胜 Direct `10×10` (`+1.38 / +3.38 dB`) 与 Direct Mixed (`+1.31 / +3.97 dB`)** |
| 中高码率 (6.000 bpp) | Direct Packed Thorough `8×8` | 6.000 | 6.001 | 8.004 | 6.001 | 34.548 (**3.93°**) | 39.145 (**1.63°**) | 高频 Core 上 Direct `thorough` 开始反超同码率对称 FNTC |
| 中高码率 (7.350 bpp) | **EXP-006 MaxQ (`5×4/6×6`)** | **7.350** | 7.367 | 9.837 | 7.152 / 7.010 | **34.975** (3.95°) | **41.363** (1.68°) | **比 `Qual 6×6` M6 (`34.441 @ 7.233`) 高 `+0.534 dB`，在 Unseen 逼近 Direct `6×6` (`41.78 @ 10.83 bpp`) 省 32% 体积** |
| 高码率 (10.834 bpp) | Direct Packed Thorough `6×6` | 10.834 | 10.835 | 14.505 | 10.835 | **37.181** (2.98°) | **42.424** (1.23°) | 高码率下 Direct ASTC 逐步成为主导方案（见 §11.1 体制边界） |

### 9.3 Task 9：自动 FNTC Optimizer 与三档工程预设实测

`optimize_fntc_asset`（[`exp006_optimizer.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp006_optimizer.py)）已封装为端到端离线自动压缩管线，根据输入材质特性、目标 `bpp`、最大解码复杂度及预算自动选择分辨率配比、非对称块尺寸、Decoder 与潜空间策略，输出合法 128-bit `.astc` 纹理与参数。下表为 **3 核心材质（`stone_paving070`, `ground_068`, `composite_rusty_metal`）+ 3 未见材质（`wood_098`, `leather_037`, `composite_planks037a`）** 在 `2.5 / 4.5 / 7.2 bpp` 目标下的实测对比：

| 目标 bpp | 自动选择方案 (`Res`, `Block`) | 预设 (`Preset`) | Runtime bpp | Core 3 材质 PSNR (dB) | Core 法线 / SSIM / Render | Core 耗时 (s) | Unseen 3 材质 PSNR (dB) | Unseen 法线 / SSIM / Render | Unseen 耗时 (s) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| `2.5` | `1.00R/0.50R`, `8×8/8×8` | `fast` | 2.510 | 31.550 | 6.188° / 0.784 / 32.453 | 4.1 | 36.620 | 2.500° / 0.948 / 32.409 | 41.5* |
| `2.5` | `1.00R/0.50R`, `8×8/8×8` | `balanced` | 2.510 | 31.857 | 6.084° / 0.794 / 32.722 | 31.2 | 36.998 | 2.428° / 0.950 / 32.686 | 35.0 |
| **`2.5`** | `1.00R/0.50R`, `8×8/8×8` | **`max_quality`** | **2.510** | **32.102** (`+0.37` vs M6) | **5.952° / 0.800 / 32.958** | **75.1** | **37.274** (`+0.39` vs M6) | **2.396° / 0.954 / 32.959** | **91.7** |
| `4.5` | `1.00R/0.50R`, `6×6/6×6` | `fast` | 4.524 | 33.127 | 5.271° / 0.856 / 34.273 | 4.0 | 38.932 | 2.307° / 0.967 / 34.189 | 3.9 |
| `4.5` | `1.00R/0.50R`, `6×6/6×6` | `balanced` | 4.524 | 33.409 | 5.179° / 0.863 / 34.531 | 23.2 | 39.230 | 2.265° / 0.969 / 34.368 | 36.2 |
| **`4.5`** | `1.00R/0.50R`, `6×6/6×6` | **`max_quality`** | **4.524** | **33.653** (`+0.35` vs M6) | **5.003° / 0.866 / 34.746** | **77.2** | **39.501** (`+0.44` vs M6) | **2.237° / 0.971 / 34.669** | **92.1** |
| `7.2` | `1.00R/0.50R`, `5×4/6×6` | `fast` | 7.350 | 34.490 | 4.164° / 0.903 / 36.021 | 3.8 | 40.631 | 1.964° / 0.978 / 35.987 | 3.8 |
| `7.2` | `1.00R/0.50R`, `5×4/6×6` | `balanced` | 7.350 | 34.802 | 4.079° / 0.908 / 36.304 | 35.9 | 41.050 | 1.770° / 0.979 / 36.515 | 39.7 |
| **`7.2`** | `1.00R/0.50R`, `5×4/6×6` | **`max_quality`** | **7.350** | **34.975** (`+0.53` vs Qual M6) | **3.946° / 0.912 / 36.516** | **68.9** | **41.363** | **1.685° / 0.981 / 36.833** | **82.6** |

*\*注：`unseen 2.5 bpp fast` 行记录包含首次按需触发该材质 `1.00R/0.50R` 特征训练检查点（约 37s）的冷启动时间；同一材质一旦训练完毕，`fast` 纯优化编码仅需 **3.8–4.1 秒**。*

- **组合收益验证（对比 EXP-005 M6 基线）**：将 **非对称分配（Task 1）+ 空间分辨率决策（Task 2）+ Givens 潜旋转裁剪（Task 3）+ 8 轮 `keep_history_best` 交替优化（Task 4）+ 物理块精修（Task 5）** 有机整合后，`Max Quality` 预设相对 EXP-005 M6 基线在零运行时额外计算下实现：
  - `2.5 bpp`：`+0.368 dB`（Core） / `+0.391 dB`（Unseen）
  - `4.5 bpp`：`+0.348 dB`（Core） / `+0.444 dB`（Unseen）
  - `7.2 bpp`：`+0.534 dB`（Core 对比 Quality `6×6` M6 `34.441 dB`，同时将运行时显存载荷从双全分辨率大幅缩减至全+半分辨率）

---

## 10. Task 10：交互式 EXP-006 优化实验室

已扩展 [`docs/explainer/exp005_lab.html`](https://github.com/L1nkkkk/ntc_learning/blob/main/docs/explainer/exp005_lab.html) 的交叉链接并新建交互式实验室 [`docs/explainer/exp006_lab.html`](https://github.com/L1nkkkk/ntc_learning/blob/main/docs/explainer/exp006_lab.html)（由 [`exp006_explainer.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/exp006_explainer.py) 导出真实实验数据至 `exp006_data.js` 与 `exp006_assets/` 驱动，**未测试配置严格仅显示理论存储量而不虚构 PSNR**）：

1. **Page A — Rate Allocation Explorer**：`14×14` 非对称热力图、Task 1 + Task 2 联合 Pareto 前沿、材质下拉框、理论容量 vs 实测值查表器。
2. **Page B — Latent Transformation Explorer**：9 路机制隔离对比、`Cayley/ES/Random/Givens` 搜索对比、真实潜散点分布、Decoder 权重 `4×4` 热力图及 `Stone` 真实 Mip 0 重建画质对照图。
3. **Page C — Alternating Optimization**：4 种候选池收敛曲线（Iter 0–16）、收益-耗时帕累托、逐轮真实接受/拒绝事件表。
4. **Page D — ASTC Block Optimization**：从合法 `.astc` 二进制现场解析的高误差块（Block Mode、Dual Plane、Partition、CEM、真实端点 `E0/E1`、`w1` 权重网格与 `astcenc -dl` 重建误差对比图 + 128-bit 十六进制字面量）。
5. **Page E — Decoder Architecture**：Track A vs Track B SVG 数据流、MACs-PSNR 前沿、ASTC 压缩落差对比（清晰呈现 Track B 高浮点 / 低实测压缩率陷阱）。
6. **Page F — Optimization Dashboard**：全材质均值 (`__ALL__`) 与单材质可切换 Master RD 前沿（对 Direct ASTC Packed/Mixed/Per-Map、M0、M6、EXP-006）、`fast/balanced/max_quality` 预设表、Mip 0–4 质量曲线，以及 Albedo / Normal Error / Cook-Torrance 渲染实图对比。

---

## 11. 总结：有效方案、负面结论与工程建议

### 11.1 明确有效的工程推荐配置

- **通用首选（Zero Runtime Cost）**：
  1. **采用线性无激活解码器 `A_affine`**（`Wz + b`, `+0.10 dB` 且减少标量算子，FP16 权重仅 `162–180 B`）。
  2. **始终按真实纹理隐式 LOD 采样半分辨 Grid 1**（`lod1 = max(0, lod0 - 1)`，零成本提升 Mip 1–4 `0.8–5.3 dB`），若需频繁远距视角则开启多尺度联合训练。
  3. **弃用对称 `Quality (1.0R, 1.0R)`，改用分辨率与非对称块配比规则**：
     - `< 2.3 bpp`：`(0.50R, 0.25R)` + `6×6/6×6` 或 `5×5/5×5`（超越全分辨粗块 `+0.5–1.1 dB`）。
     - `2.3–10.3 bpp`：`(1.00R, 0.50R)` + 非对称重 Grid 0 组合（例如 `5×4/6×6 @ 7.35 bpp` 比 `Qual 6×6` 高 `+0.47 dB`）。
     - `> 10.5 bpp`：若必须突破 10 bpp，可开启 `(1.00R, 0.75R)` / `(1.00R, 1.00R) 4×4`；但在高频 9–10 通道材质的 `>= 6–8 bpp` 区间，**Direct ASTC Packed Thorough** 与混合码率传统贴图已在绝对保真度上具有强烈竞争力，FNTC 的最大护城河在 **`1.1–5.6 bpp` 低码率与高压缩多通道 PBR 存储区间**。
  4. **离线编解码管线**：`Balanced`（`keep_history_best` 4–8 轮交替优化，23–39s）已捕捉核心收益；`Max Quality` 再叠加 `Givens+Clip` 潜变换优化与合法 128-bit 物理块精修（69–92s），在零额外 Shader 成本下推高 **`+0.35 ～ +0.53 dB`**。

### 11.2 明确否定的方案与当前限制

- **否定的结构**：
  - Track B 非线性复杂解码器（`a⊙b`, `z⊙z`, 低秩二次型, 隐藏层 MLP `8→8/12/16→C`）：在真实 ASTC 下全部亏损 `-0.38 ～ -1.18 dB`。
  - 无约束代理黑盒优化器（`Cayley` 极差代理）与小样本线性回归自适应块选择器（`N=2` 欠定外推）。
  - 冻结共享解码器下无正则逐 Mip ASTC 优化（损伤 Mip 1 可压缩性）。
- **当前限制**：
  - 本地测试 GPU（RTX 5060）桌面驱动未暴露硬件 `ASTC` 纹理采样扩展，双线性与三线性过滤评估依托官方 `astcenc v5.3.0` 解码浮点特征与参考采样器精确模拟，与驱动厂商私有量化近似间可能存在微弱差异。
  - 当前自动优化器预设默认保留训练检查点中的原生解码器以保障复用加速；若在从零部署生产管线中全局切换至 `A_affine` 线性解码器，还可获得额外 `+0.04 ～ +0.10 dB` 稳定收益。

