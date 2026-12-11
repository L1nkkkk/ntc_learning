# EXP-004：FNTC 全链路复现与分阶段压缩分析

> 平台：`ntc_lab`（本仓库）；Git Commit：`47a8930`（运行期环境记录于 [env.json](env.json)）。
> 硬件与工具链：`NVIDIA GeForce RTX 5060 (8151 MB, SM 12.0)`、`Python 3.12.13`、`PyTorch 2.9.1+cu128`、ARM 官方 ASTC 编码器 `astcenc v5.3.0 (64-bit avx2)`。
> 实验边界：本阶段严格围绕 **Fast Neural Texture Compression (FNTC)** 的公开方案理解、完整训练-导出-重加载闭环复现、分阶段压缩失真归因、滤波与 Mipmap 数学验证以及统一码率 RD 对比展开，**暂不引入原创 ASTC 感知训练或自研改进结构**；**保留 EXP-001～003 的全部源码、配置与实验归档完整未覆盖**。

**阅读约定（贯穿全文）**：每条关键结论显式标明证据性质：

| 标注 | 含义 |
|---|---|
| **【事实】** | 本实验直接测得的数值，或可由归档 CSV / JSON / 导出二进制资产逐行复查的客观记录 |
| **【推导】** | 由数学定义、量化公式、比特计数或几何性质严格推出的结论 |
| **【解释】** | 与源码机制、梯度结构或空间频率特性相一致的机理解释（非单因子因果断言） |

---

## 摘要与核心研究结论

1. **【事实】四源源码核查与差异隔离（[docs/fntc_reference.md](../../../docs/fntc_reference.md)、[task1_discrepancy.csv](task1_discrepancy.csv)）**：逐行核查原版博客（`p/19284313`, `2025-11-28`）、博客示例 HLSL Shader 与官方训练库 `third_party/NeuralTextureTraining@4dda4c2`（`FNTC` 分支）后确认：博客正文采用 `Hard-Swish`（与 `config_mobile.yaml` 一致），而示例 Shader 误写了 `LeakyReLU(0.01)` 与错位采样变量名；官方 `config_pc.yaml` 已进一步演化为 1 隐藏层 MLP + BC1 + 残差超分 + Tile CNN，公开轻量化单层方案对应 **`config_mobile.yaml` 主干**。差异对照实测表明：Shader 简化反量化 `u/255 - 0.5` 会使 2 组核心材质 `512² Quality RGBA8` 平均 PSNR 掉 **`-0.79 dB`**（`composite_rusty_metal` 掉 `-1.37 dB`）；移除 `[0,1]` 截断会令 `Quality FP32` 跌 `-0.53 dB`。
2. **【事实】Task 1 基础复现与分辨率扩展（`256² → 512² → 1024²`，[task1_scaling_trials.csv](task1_scaling_trials.csv)）**：在全部 6 组原生完整 9/10 通道真实 PBR 材质上，公开 FNTC 方案稳定收敛。在 `1024²` 分辨率下，`Quality` 达到 **`FP32 = 45.60 dB`（法线 `0.391°`）→ `RGBA8 = 45.21 dB`（`0.461°`）→ `ASTC 6×6 = 31.97 dB`（`4.741°`, `7.15 bpp`）**；`Performance`（Grid 1 半分辨率）达到 **`FP32 = 40.70 dB`（`0.825°`）→ `RGBA8 = 40.61 dB`（`0.869°`）→ `ASTC 6×6 = 31.54 dB`（`5.415°`, `4.49 bpp`）**。
3. **【事实】Task 2 轻量解码器消融与“理论 FLOPs ≠ GPU 延迟”（[task2_ablation_summary.csv](task2_ablation_summary.csv)）**：4 组核心材质 × 3 种子（`512²`）表明，`8→9` 单层编码下 `LeakyReLU(0.01)`（`45.86 dB` FP32 / `32.92 dB` ASTC 6×6）略胜 `Hard-Swish`（`44.77 / 32.46 dB`）、`Hard-GELU`（`44.99 / 32.32 dB`）与纯 `Affine`（`44.80 / 32.53 dB`）；而 `EXP-003 MLP`（`5,321` 参数、`10,633 FLOPs/texel`）在 `FP32` 阶段领先 `+4.87 dB`（`49.64 vs 44.77 dB`），但在 `ASTC 6×6` 后优势大幅收窄至 **`+0.74 dB`**（`33.20 vs 32.46 dB`）。在 RTX 5060 `1024²` 全管线基准中，`EXP-003 MLP` 理论 FLOPs 是 `Hard-Swish`（`189 FLOPs`）的 **`56.3×`**，实测完整推理耗时仅多 **`2.42×`**（`8.44 ms` vs `3.48 ms`），`Hard-Swish` 相对 `Affine`（`153 FLOPs`）多出的 `23.5%` FLOPs 则因额外激活访存/算子启动导致全管线耗时增加 **`+56.2%`**（`3.48 ms` vs `2.23 ms`），**严禁将理论运算量直接视作真实 GPU 耗时**。
4. **【事实】Task 3 完整分阶段闭环失真归因（[task3_staged_summary.csv](task3_staged_summary.csv)、[task3_qat_ablation.csv](task3_qat_ablation.csv)）**：逐阶段严格从磁盘 `.npy / .png / .astc + .npz` 重加载解码证实：8-bit 标量量化（`FP32 → RGBA8`）在 QAT 约束下平均仅损失 **`-0.09` 至 `-0.39 dB`**（潜在特征 `MSE ≈ 1.9×10⁻⁶`, PSNR `57.1 dB`）；而未引入 ASTC 感知训练的 `astcenc v5.3.0 -cl` 块压缩（`4×4 / 6×6 / 8×8`）引入了 **`-6.7` 至 `-14.9 dB`** 的额外下跌，贡献了全链路总失真的 **`96%–99%`**。同时，颜色模式对比诊断（[task3_astc_colormode_diag.csv](task3_astc_colormode_diag.csv)）实证：若将潜在特征误作 sRGB 解码，PSNR 从 `27.79 dB` 暴跌至 `16.14 dB`；若误用 ASTC `-normal` 模式，更跌至 `12.09 dB`（法线均值误差 `52.48°`）。
5. **【事实】Task 4 纹理过滤与 Mipmap 验证（软件参考模拟，[task4_filtering_mipmap.csv](task4_filtering_mipmap.csv)）**：`vulkaninfo` 探明本机 RTX 5060 **无硬件 ASTC TMU**（[task4_env_probe.json](task4_env_probe.json)），所有过滤均通过软件参考实现验证（不声称硬件 TMU 性能）。无 `[0,1]` 截断的纯仿射解码器满足精确线性交换律（`|Method A − Method B|_raw_max = 2.38×10⁻⁷`），但施加输出 `[0,1]` 截断与 sRGB/法线物理域转换后，`Method B`（先过滤特征再解码）相对 `Method A`（先解码再物理过滤）仍产生偏差；随着 `Mip 1 → 4` 层级加深，尤其是 `Performance` 方案中半分辨率 `Grid 1` 与全分辨率 `Grid 0` 跨级降采样产生相位与频谱混叠，`Method B` 在 `Mip 4` 上相对 `Method A` 恶化 **`-12.3 dB`（Quality）至 `-26.9 dB`（Performance）**。
6. **【事实】Task 5 统一码率 Rate-Distortion 对比（[task5_rd_summary.csv](task5_rd_summary.csv)、[task5_same_format_vs_matched_rate.csv](task5_same_format_vs_matched_rate.csv)）**：在相同真实 `512²` 材质与打包总字节口径下，**FNTC Quality (`ASTC 8×8 / 6×6 / 4×4`) 在全部匹配码率（`~4 / ~8 / ~16 bpp`）上一致超越 EXP-003 Model D（`+0.83 / +1.08 / +1.93 dB`）**，且解码计算量缩减 **`>130×`**；但因为同 ASTC 块尺寸下 FNTC 只存 2 张纹理而 `Direct ASTC packed` 需存 3 张纹理（`512² 6×6` 为 `7.28 bpp` vs `10.84 bpp`，码率低 `32.8%`），直接按匹配码率对比时，**尚未加入 ASTC 感知训练的基线 FNTC 目前在 `~2.5 / ~4 / ~7 bpp` 上落后于 `Direct ASTC packed` 约 `0.34–1.95 dB`**（`1024²` 下差距进一步缩窄至 `0.34–1.57 dB`）。
7. **【事实】Task 6 交互教学实验室与 Task 7 EXP-003 勘误**：已完成由真实验数据与 PNG/二进制补丁驱动的 [交互式 FNTC 全链路页面](../../../docs/explainer/fntc.html)（JS 数学核通过 PyTorch 对拍单元测试 `< 1e-5`）；同时核查确认 EXP-003 源码、数据与交互核均无坐标错误，仅 `exp003/REPORT.md:328` 文本误标 `align_corners=False`，已独立归档勘误于 [../exp003/ERRATA.md](../exp003/ERRATA.md)。

---

## §1 原始源码核查与差异隔离验证

所有技术细节的逐行源码核查档案已单独固化为 **[docs/fntc_reference.md](../../../docs/fntc_reference.md)**，核查基线包括：
- **博客理论正文与示例 Shader**：`https://www.cnblogs.com/KillerAery/p/19284313`（发布于 `2025-11-28`）；
- **官方训练代码**：`third_party/NeuralTextureTraining`（`FNTC` 分支，commit **`4dda4c2`**）；
- **官方 ASTC 编码器**：`tools/astcenc/astcenc-5.3.0-windows-x64/bin/astcenc-avx2.exe`（实测 `-version` 输出 `astcenc v5.3.0, 64-bit avx2+popcnt+f16c`）。

### 1.1 关键源码差异汇总

| 核查项 | 官方 `config_mobile.yaml` / 核心代码 (`4dda4c2`) | 博客正文 / 示例 Shader 差异 | EXP-004 隔离验证处理 |
|---|---|---|---|
| **网络形态** | `config_mobile.yaml:106`：`n_hidden_layers=0`, `Hard-Swish`, 无 PE, 无 SR；`config_pc.yaml` 则演进为 1 隐藏层 `32`ch + `LeakyReLU` + `BC1` + `SR` + `Tile CNN` | 博客正文与 `config_mobile.yaml` 单层 `8→9` 思路一致，但示例 HLSL 误写为 `LeakyReLU` 且变量名 `SampledFeatures0/1` 与 `1/2` 错位 | 主线严格复现单层 `8→C`（Task 1/3/4）；`LeakyReLU` 与 `tcnn` 常量偏置均作独立消融验证 |
| **8-bit 值域映射** | `feature_grid.py:89-124`：`quant_min = -255/512 ≈ -0.498047`, `quant_max = 0.5`, `step = 1/256`（精确双射至 `0..255`） | 博客 Shader L288 直接写 `Sampled - 0.5f`，存在最大 `1/512 ≈ 0.00195` 零点偏置 | 默认采用源码精确双射公式，并新增 `shader_dequant_minus_half` 变体定量测量 `-0.5` 偏差 |
| **损失与通道权重** | `dataset.py:182-188` 用 `[1.0, 0.8, 0.3]`（`configs.py:309` 另一处为 `[1.0, 0.5, 0.5]`），并对输出做 STE `[0,1]` clamp | 博客未显式标注损失缩放与输出 `[0,1]` 截断 | 默认均匀通道 L2 + `[0,1]` STE 截断（保证同 EXP-003 公平可比），单列 `source_weighted_loss_10_08_03` 与 `no_output_clamp` 对照 |
| **亚像素采样 & Wrap** | `sampling.py:18-46` 采用 texel-center circular repeat + `subpixel_sampling(ratio=0.5, jitter=0.5)`，每 16 步约束边界均值 | 博客提及硬件双线性 + 周期平铺 | 完整实现 texel-center circular repeat（对拍 PyTorch `F.pad(circular)+grid_sample` 差 `< 1e-6`），并单独对比关闭 subpixel 或插值 GT |

### 1.2 Task 1 差异隔离实测（`512²`，2 组核心材质 `stone_paving070` & `composite_rusty_metal` 均值）

数据源：[task1_discrepancy.csv](task1_discrepancy.csv)（图见 `fig02` 左子图）。

| Preset | 变体 (`variant`) | FP32 PSNR (dB) | FP32 法线 (°) | RGBA8 PSNR (dB) | ASTC 6×6 PSNR (dB) | FP32 Albedo (dB) | FP32 Rough (dB) | 训练耗时 (s) |
|---|---|---|---|---|---|---|---|---|
| **Quality** | `baseline_official` | `45.88` | `0.385°` | `45.47` | `33.83` | `45.88` | `47.69` | `22.2` |
| Quality | `shader_leaky_relu` | **`47.57`** | **`0.246°`** | **`46.83`** | **`34.46`** | `45.46` | **`50.32`** | `20.1` |
| Quality | `extra_const_one_tcnn_bias` | `46.42` | `0.369°` | `46.02` | `33.77` | `45.57` | `49.55` | `21.2` |
| Quality | `shader_dequant_minus_half` | `45.88` | `0.385°` | **`44.68` (`-0.79`)** | `33.62` | `45.88` | `47.69` | `22.2` |
| Quality | `source_weighted_loss_10_08_03` | `45.53` | `0.324°` | `45.15` | `33.76` | **`47.31` (`+1.43`)** | **`42.62` (`-5.07`)** | `21.4` |
| Quality | `no_output_clamp` | `45.35` (`-0.53`) | `0.392°` | `44.98` | `33.90` | `45.31` | `48.10` | `21.4` |
| Quality | `subpixel_off_texel_only` | `45.73` | `0.378°` | `45.27` | `33.50` | `45.45` | `48.78` | `19.8` |
| Quality | `subpixel_output_bilinear` | `45.95` | `0.378°` | `45.54` | `33.81` | `45.92` | `47.71` | `40.5` |
| **Perf** | `baseline_official` | `42.80` | `0.641°` | `42.59` | `33.96` | `43.25` | `42.45` | `20.8` |
| Perf | `shader_leaky_relu` | **`43.14`** | `0.644°` | **`42.95`** | `33.81` | `42.86` | **`43.91`** | `20.6` |
| Perf | `shader_dequant_minus_half` | `42.80` | `0.641°` | **`41.94` (`-0.65`)** | `33.69` | `42.80` | `42.45` | `20.8` |
| Perf | `source_weighted_loss_10_08_03` | `41.75` | **`0.536°`** | `41.59` | `33.79` | **`45.76` (`+2.51`)** | **`38.50` (`-3.95`)** | `20.9` |
| Perf | `no_output_clamp` | `42.22` (`-0.58`) | `0.788°` | `42.00` | `33.86` | `43.20` | `42.12` | `20.9` |

- **【解释】** (1) **Shader `-0.5` 偏置不可忽视**：在高精度材质 `composite_rusty_metal`（FP32 PSNR `50.11 dB`）上，仅因解码端从 `u/255 - 255/512` 错写成博客 Shader 的 `u/255 - 0.5`，RGBA8 PSNR 便由 `49.41` 直降 `-1.37 dB` 至 `48.04 dB`。(2) **加权损失 `1.0 / 0.8 / 0.3` 的帕累托权衡**：提高 Albedo 权重与压低 Roughness/Height 权重使其 Albedo 提升 `+1.43～+2.51 dB`，代价是 Roughness 骤降 `-3.95～-5.07 dB`。(3) **Shader 的 `LeakyReLU` 反而显著优于 `Hard-Swish`**：由于单层 `8→C` 解码器不含隐藏层，Hard-Swish 在 `[-3, 0]` 区间的非单调负谷会限制斜率响应，而 `LeakyReLU(0.01)` 在正半轴保持恒等线性映射，使 `Quality FP32` 高出 `+1.68 dB`。

---

## §2 真实 PBR 材质数据集与非伪造通道口径

数据源：[fntc_dataset_manifest.csv](fntc_dataset_manifest.csv)。严格复用 EXP-003 真实 CC0 1.0 资产，经 sRGB 线性面积降采样与 OpenGL tangent-normal 单位化重采样生成 `256²` / `512²` / `1024²`：

- **纳入主实验的 5 组原生 9 通道材质**（`albedo(3) + normalGL(3) + roughness(1) + ao(1) + height(1)`）：`ground_068`、`stone_paving070`、`brick_092`、`fabric_084`、`composite_rusty_metal`。
- **纳入扩展对比的 1 组原生 10 通道金属材质**（额外含 `metalness(1)`，使用 **`8 → 10`** 单层解码器）：`metal_plates013`。
- **明确排除的 3 组资产**：`wood_098`、`leather_037` 原生仅 8 通道（无 AO，不人为补零造假 `8 → 9`）；`composite_planks037a` 虽有 10 通道但属非对称对比补充组，不混入 9/10ch 标准对比池。

![EXP-004 真实 PBR 材质数据集概览](figures/fig01_fntc_dataset_overview.png)

---

## §3 Task 1：FNTC 基础模型复现与分辨率扩展（`256² → 512² → 1024²`）

按研究目标先在 `256²`（`2500` steps）验证全链路训练、导盘与评价口径，再扩展至 `512²`（`3500` steps，3 种子）与 `1024²`（`4500` steps，2 种子），全部 `Quality` 与 `Performance` 训练超参固定记录于 [config.yaml](config.yaml)（`lr_grid0=0.005, lr_grid1=0.01, lr_decoder=0.005`，余弦退火至 `0.05×`，`subpixel=0.5/0.5`）。

| 分辨率 | 预设方案 | FP32 PSNR / 法线均值 | RGBA8 PSNR / 法线均值 | ASTC 6×6 PSNR / 法线均值 | ASTC 6×6 打包码率 | 平均训练耗时 |
|---|---|---|---|---|---|---|
| **256²** (6 mats × 3 seeds) | `Quality (H+H)` | `44.60 dB` / `0.473°` | `44.47 dB` / `0.495°` | `32.25 dB` / `3.704°` | `7.45 bpp` | `14.2 s` |
| **256²** (6 mats × 3 seeds) | `Performance (H+H/2)` | `39.57 dB` / `1.210°` | `39.53 dB` / `1.215°` | `31.54 dB` / `4.253°` | `4.78 bpp` | `14.1 s` |
| **512²** (6 mats × 3 seeds) | `Quality (H+H)` | `45.51 dB` / `0.371°` | `45.18 dB` / `0.425°` | `32.06 dB` / `4.204°` | `7.28 bpp` | `20.3 s` |
| **512²** (6 mats × 3 seeds) | `Performance (H+H/2)` | `40.29 dB` / `0.896°` | `40.21 dB` / `0.920°` | `31.66 dB` / `4.756°` | `4.57 bpp` | `20.2 s` |
| **1024²** (6 mats × 2 seeds) | `Quality (H+H)` | `45.60 dB` / `0.391°` | `45.21 dB` / `0.461°` | `31.97 dB` / `4.741°` | `7.15 bpp` | `46.4 s` |
| **1024²** (6 mats × 2 seeds) | `Performance (H+H/2)` | `40.70 dB` / `0.825°` | `40.61 dB` / `0.869°` | `31.54 dB` / `5.415°` | `4.49 bpp` | `35.7 s` |

![Task 1 差异验证与分辨率扩展曲线](figures/fig02_task1_discrepancy_and_scaling.png)

- **【事实】按材质跨度分析（[task1_scaling_trials.csv](task1_scaling_trials.csv)）**：在 `512² Quality FP32` 下，光滑联合度极高的 `composite_rusty_metal`（`49.90 dB`）与规则几何 `brick_092`（`45.61 dB`）表现最优；高高频细砂岩 `stone_paving070`（`41.25 dB`）与粗糙地面 `ground_068`（`42.31 dB`）受限于仅 8 维特征通道而最先触及表征天花板；到 `1024²` 时，由于总像素增至 `4×` 而 `FP32` 容量也同比例随纹理分辨率放大，FP32 与 RGBA8 重建精度不降反升（`+0.09` 至 `+0.41 dB`），但因为更高分辨率下的高频纹素梯度使未做感知训练的 ASTC 6×6 块边界拟合变难，`ASTC 6×6` 法线平均误差随分辨率从 `256² → 1024²` 略微升高（`Quality: 3.70° → 4.20° → 4.74°`）。

---

## §4 Task 2：轻量解码器消融与理论运算量 vs 真实 GPU 耗时

数据源：[task2_ablation_summary.csv](task2_ablation_summary.csv)（4 组核心 9ch 材质 × 3 种子，统一在 `512²` 训练，并在 RTX 5060 上用预热后 `torch.cuda.synchronize()` 精确测量 `1024²` 全管线推理与纯解码器耗时）。

| 预设 | 解码器 / 激活 | 参数量 | MACs/texel | 理论 FLOPs/texel | 512² 训练耗时 | **1024² 全管线延迟** | **1024² 纯解码器延迟** | FP32 PSNR / 法线 | RGBA8 PSNR | ASTC 6×6 PSNR / 法线 / Albedo SSIM |
|---|---|---|---|---|---|---|---|---|---|---|
| **Quality** | `Affine` | `81` | `72` | `153` | `19.26 s` | **`2.23 ms`** | `0.506 ms` | `44.80 dB` / `0.366°` | `44.50 dB` | `32.53 dB` / `4.21°` / `0.862` |
| Quality | **`LeakyReLU(0.01)`** | `81` | `72` | `171` | **`19.12 s`** | `2.30 ms` | `0.708 ms` | **`45.86 dB`** / **`0.324°`** | **`45.44 dB`** | **`32.92 dB`** / **`4.09°`** / `0.859` |
| Quality | `Hard-GELU` | `81` | `72` | `189` | `20.53 s` | `3.05 ms` | `1.399 ms` | `44.99 dB` / `0.386°` | `44.56 dB` | `32.32 dB` / `4.15°` / `0.860` |
| Quality | `Hard-Swish` | `81` | `72` | `189` | `20.40 s` | `3.48 ms` | `1.402 ms` | `44.77 dB` / `0.388°` | `44.46 dB` | `32.46 dB` / `4.15°` / `0.860` |
| Quality | `EXP-003 MLP` (`8→64→64→9`) | `5,321` | `5,184` | `10,633` (`56.3×`) | `21.42 s` | `8.44 ms` (`2.42×`) | `6.707 ms` | **`49.64 dB`** / **`0.227°`** | **`49.41 dB`** | **`33.20 dB`** / `4.35°` / **`0.871`** |
| **Perf** | `Affine` | `81` | `72` | `153` | `19.29 s` | **`1.88 ms`** | `0.506 ms` | `40.76 dB` / `0.669°` | `40.66 dB` | `32.39 dB` / `4.75°` / `0.843` |
| Perf | **`LeakyReLU(0.01)`** | `81` | `72` | `171` | `19.54 s` | `2.08 ms` | `0.703 ms` | **`40.99 dB`** / **`0.667°`** | **`40.88 dB`** | **`32.49 dB`** / `4.75°` / `0.844` |
| Perf | `Hard-GELU` | `81` | `72` | `189` | `20.32 s` | `2.82 ms` | `1.393 ms` | `40.46 dB` / `0.806°` | `40.32 dB` | `32.08 dB` / `4.71°` / `0.844` |
| Perf | `Hard-Swish` | `81` | `72` | `189` | `20.39 s` | `3.10 ms` | `1.394 ms` | `40.00 dB` / `0.864°` | `39.90 dB` | `32.17 dB` / **`4.65°`** / `0.846` |
| Perf | `EXP-003 MLP` (`8→64→64→9`) | `5,321` | `5,184` | `10,633` | `21.58 s` | `8.19 ms` | `6.733 ms` | **`45.51 dB`** / **`0.366°`** | **`45.42 dB`** | **`33.27 dB`** / `4.66°` / **`0.870`** |

![Task 2 轻量解码器消融与算力延迟对比](figures/fig03_task2_decoder_ablation.png)

- **【解释】不同非线性激活如何影响有限 8 维特征容量**：
  1. 在仅 8 维单层线性投影 (`h = W z + b`) 上，`EXP-003 MLP`（5,321 参数）靠隐藏层对不同材质区域执行分段曲面折叠，在 `FP32` 上比单层模型高出 **`+3.78` 至 `+5.51 dB`**；但这些强非线性曲面在遇到 `ASTC 6×6` 块量化噪声（特征扰动 RMS ≈ `0.031`）时对局部特征敏感度更高，导致 `EXP-003 MLP` 从 `FP32 → ASTC 6×6` 暴跌 `-16.44 dB`，最终仅领先 `LeakyReLU` **`+0.28 dB`**。
  2. 在 4 种 81 参数单层激活中，**`LeakyReLU(0.01)` 全面领先 `Hard-Swish` 与 `Hard-GELU`**：因为在 `[0, 1]` 输出空间中，绝大多数正确预测位于 `h > 0`，`LeakyReLU` 在全部 `h ≥ 0` 区间完美保持线性（相当于自适应可微仿射外加对负异常值的 `0.01` 抑制），而 `Hard-Swish` 在 `(0, 3)` 内施加了二次弯曲畸变且在 `(-3, 0)` 存在非单调下冲，反而耗费了珍贵的单层自由度。这也完全解释了为何博客作者示例 HLSL 最终写成 `LeakyReLU`、以及 `Performance` 下 `Hard-Swish` 表现甚至略低于纯 `Affine`（`-0.76 dB`）。
- **【事实】理论运算量 vs 真实 GPU 耗时**：`EXP-003 MLP` 的理论 FLOPs 为 `Hard-Swish` 的 **`56.3×`**，但在 PyTorch CUDA 实测 `1024²` 全管线延迟中仅为其 **`2.42×`**（`8.44 vs 3.48 ms`），纯解码部分亦仅为 **`4.78×`**；相反，`Hard-Swish` 比 `Affine` 仅多 `23.5%` 理论 FLOPs（+36 标量操作/texel），在未做单一融合 Shader 内核时却使全管线耗时增加 **`+56.2%`**（`2.23 → 3.48 ms`），源于多出的临时张量读写、内存带宽与核函数启动开销。在实时图形学中，**理论 FLOPs 只能作为算术上界参考，不可直接等同于实际帧时间**。

---

## §5 Task 3：完整分阶段压缩闭环与失真剥离

**闭环纪律**：在 [exp004.py](../../src/ntc_lab/exp004.py) 与 [fntc_export.py](../../src/ntc_lab/codecs/fntc_export.py) 中，同一训练完毕模型依次独立写出 Stage 1–5 磁盘包（`grid*.npy / *.png / *.astc` + `decoder.npz` + `meta.json`），再调用独立重加载接口从磁盘文件读回并经 `astcenc-avx2.exe -dl` 真实解码重建后评测，**绝不复用内存训练张量**。

### 5.1 典型真实导出资产字节分解（`stone_paving070`, `512² Quality`, `seed=0`）

原始未压缩 `512² × 9 × uint8` = **`2,359,296 B`**（`72.00 bpp`）；示例归档目录见 [staged_assets/stone_paving070__sz512__quality__s0](staged_assets/stone_paving070__sz512__quality__s0/)。

| 阶段 | Feature 实际容器字节 | Feature 纯载荷字节 | Decoder (`.npz` / raw) | Metadata (`meta.json`) | 总打包字节 | 总打包码率 (bpp) | 总压缩率 | 潜在特征 MSE | 材质加权 PSNR | 法线 Mean / P95 | Mean SSIM |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **1. FP32** | `8,388,864 B` (`.npy`) | `8,388,608 B` | `858 B` (`324 B`) | `535 B` | `8,390,257 B` | `256.050` | `0.28×` | `0` | `41.65 dB` | `0.307° / 0.508°` | `0.9964` |
| **2. RGBA8** | `1,535,946 B` (`.png`, 运行期 `2,097,152 B`) | `2,097,152 B` | `858 B` (`324 B`) | `536 B` | `1,537,340 B` | `46.916` (运行 `64.05`) | `1.53×` | `1.97×10⁻⁶` | `41.53 dB` | `0.391° / 0.674°` | `0.9956` |
| **3. ASTC 4×4** | `524,320 B` (2×`.astc`) | `524,288 B` | `858 B` (`324 B`) | `945 B` | `526,123 B` | `16.056` | `4.48×` | `6.10×10⁻⁴` | `30.62 dB` | `4.461° / 12.261°` | `0.8857` |
| **4. ASTC 6×6** | `236,704 B` (2×`.astc`) | `236,672 B` | `858 B` (`324 B`) | `945 B` | `238,507 B` | `7.279` | `9.89×` | `1.40×10⁻³` | `27.79 dB` | `6.780° / 18.780°` | `0.8206` |
| **5. ASTC 8×8** | `131,104 B` (2×`.astc`) | `131,072 B` | `858 B` (`324 B`) | `941 B` | `132,903 B` | `4.056` | `17.75×` | `2.03×10⁻³` | `26.45 dB` | `8.123° / 22.616°` | `0.7838` |

### 5.2 全部 6 组材质各阶段量化与画质汇总（`512²` & `1024²`，[task3_staged_summary.csv](task3_staged_summary.csv)）

| 分辨率 | 预设 | 压缩阶段 | 总打包码率 (bpp) | 压缩率 | 潜空间 MSE | 加权 PSNR (dB) | 相对 FP32 Δ | 相对 RGBA8 Δ | Mean SSIM | Albedo / Rough / AO / Height PSNR | 法线 Mean / P95 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **512²** | **Quality** | FP32 | `256.05` | `0.29×` | `0` | `45.51` | `0.00` | `—` | `0.9955` | `45.18 / 46.68 / 45.71 / 51.60` | `0.371° / 0.979°` |
| 512² | Quality | RGBA8 | `43.71` (`64.01` run) | `1.70×` | `1.98×10⁻⁶` | `45.18` | **`-0.33`** | `0.00` | `0.9945` | `45.03 / 46.04 / 45.02 / 50.17` | `0.425° / 1.042°` |
| 512² | Quality | ASTC 4×4 | `16.06` | `4.57×` | `4.37×10⁻⁴` | `34.39` | `-11.12` | **`-10.79`** | `0.8841` | `36.08 / 34.35 / 32.62 / 34.15` | `2.835° / 6.899°` |
| 512² | Quality | ASTC 6×6 | `7.28` | `10.07×` | `9.59×10⁻⁴` | `32.06` | `-13.44` | **`-13.12`** | `0.8292` | `33.69 / 32.52 / 30.82 / 32.42` | `4.204° / 10.226°` |
| 512² | Quality | ASTC 8×8 | `4.06` | `18.08×` | `1.38×10⁻³` | `30.80` | `-14.70` | **`-14.38`** | `0.7973` | `32.56 / 31.66 / 29.89 / 31.45` | `5.056° / 12.419°` |
| **512²** | **Perf** | FP32 | `160.05` | `0.46×` | `0` | `40.29` | `0.00` | `—` | `0.9717` | `41.28 / 39.98 / 40.14 / 43.00` | `0.896° / 2.772°` |
| 512² | Perf | RGBA8 | `27.04` (`40.01` run) | `2.80×` | `1.93×10⁻⁶` | `40.21` | **`-0.09`** | `0.00` | `0.9712` | `41.20 / 39.91 / 40.00 / 42.58` | `0.920° / 2.783°` |
| 512² | Perf | ASTC 4×4 | `10.06` | `7.29×` | `5.32×10⁻⁴` | `34.05` | `-6.24` | **`-6.16`** | `0.8945` | `35.85 / 34.81 / 32.52 / 35.43` | `3.402° / 8.556°` |
| 512² | Perf | ASTC 6×6 | `4.57` | `16.05×` | `1.16×10⁻³` | `31.66` | `-8.63` | **`-8.54`** | `0.8393` | `33.57 / 32.71 / 30.39 / 33.01` | `4.756° / 11.673°` |
| 512² | Perf | ASTC 8×8 | `2.56` | `28.69×` | `1.67×10⁻³` | `30.24` | `-10.06` | **`-9.97`** | `0.7998` | `32.40 / 31.46 / 29.15 / 31.55` | `5.600° / 13.709°` |
| **1024²** | **Quality** | FP32 | `256.01` | `0.29×` | `0` | `45.60` | `0.00` | `—` | `0.9956` | `44.78 / 47.57 / 47.30 / 53.43` | `0.391° / 1.026°` |
| 1024² | Quality | RGBA8 | `42.48` (`64.00` run) | `1.75×` | `1.98×10⁻⁶` | `45.21` | **`-0.39`** | `0.00` | `0.9941` | `44.59 / 46.69 / 46.31 / 51.03` | `0.461° / 1.117°` |
| 1024² | Quality | ASTC 4×4 | `16.01` | `4.58×` | `3.33×10⁻⁴` | `34.53` | `-11.07` | **`-10.68`** | `0.8939` | `36.45 / 34.66 / 33.51 / 34.73` | `3.069° / 7.524°` |
| 1024² | Quality | ASTC 6×6 | `7.15` | `10.25×` | `7.36×10⁻⁴` | `31.97` | `-13.63` | **`-13.24`** | `0.8444` | `33.94 / 32.93 / 31.56 / 33.20` | `4.741° / 11.921°` |
| 1024² | Quality | ASTC 8×8 | `4.01` | `18.27×` | `1.07×10⁻³` | `30.67` | `-14.93` | **`-14.54`** | `0.8116` | `32.75 / 32.12 / 30.64 / 32.63` | `5.791° / 14.876°` |
| **1024²** | **Perf** | FP32 | `160.01` | `0.46×` | `0` | `40.70` | `0.00` | `—` | `0.9766` | `41.67 / 39.04 / 42.06 / 44.12` | `0.825° / 2.682°` |
| 1024² | Perf | RGBA8 | `26.70` (`40.00` run) | `2.81×` | `1.91×10⁻⁶` | `40.61` | **`-0.09`** | `0.00` | `0.9759` | `41.58 / 38.97 / 41.83 / 43.92` | `0.869° / 2.697°` |
| 1024² | Perf | ASTC 4×4 | `10.01` | `7.32×` | `4.60×10⁻⁴` | `33.95` | `-6.75` | **`-6.66`** | `0.9067` | `36.13 / 34.70 / 32.98 / 36.74` | `3.785° / 9.640°` |
| 1024² | Perf | ASTC 6×6 | `4.49` | `16.35×` | `9.75×10⁻⁴` | `31.54` | `-9.16` | **`-9.07`** | `0.8564` | `33.81 / 32.94 / 30.97 / 34.55` | `5.415° / 13.750°` |
| 1024² | Perf | ASTC 8×8 | `2.51` | `29.17×` | `1.40×10⁻³` | `30.13` | `-10.57` | **`-10.48`** | `0.8154` | `32.58 / 31.86 / 29.73 / 33.15` | `6.409° / 16.440°` |

![Task 3 分阶段压缩与 RGBA8 vs ASTC 失真归因](figures/fig04_task3_staged_compression.png)

### 5.3 失真剥离、QAT 消融与 ASTC 线性色域诊断

1. **【事实】RGBA8 量化损失极小，ASTC 空间块压缩贡献 `>96%` 失真**：`FP32 → RGBA8` 仅由均匀步长 `1/256` 产生极微弱潜空间误差（`MSE = 1.98×10⁻⁶`, `SNR ≈ 57.0 dB`），全材质平均画质仅降 `0.09–0.39 dB`；而一旦对 8 维高空间对比度 Feature Textures 执行 **ASTC 块压缩**，潜空间 MSE 暴增 **`220×` 至 `700×`**（`4.37×10⁻⁴` 到 `1.67×10⁻³`），直接引发 `-6.16` 至 `-14.54 dB` 的二次跌幅。此外注意在 `ASTC 6×6` 后 `Quality`（`32.06 dB`）与 `Performance`（`31.66 dB`）之间原本 `5.21 dB` 的 `FP32` 差距被大幅压缩到只剩 `0.40 dB`——**解释**：未加 ASTC 感知训练的 `Quality` 模型把大量高频纹理编码在像素级高频噪声中，反而被 ASTC 块编码器抹除，而 `Performance` 的半分辨率 `Grid 1` 本身更为平滑（`4×4 / 6×6` 对低频场更友好），导致 `Performance` 相对保真度抗打能力强于 `Quality`！
2. **【事实】有 QAT vs 无 QAT 对照（`512²` 2 核心材质 × 3 种子，[task3_qat_ablation.csv](task3_qat_ablation.csv)）**：
   - `Quality` 下开启 QAT 使 `FP32 → RGBA8` 跌落从 `-0.474 dB` 收窄为 `-0.387 dB`（`Perf` 从 `-0.188 dB` 变为 `-0.158 dB`）；
   - 虽然 QAT 噪声略正则化了 `FP32` 上限（`45.89 → 45.57 dB`），但经 `ASTC 4×4 / 6×6 / 8×8` 后，QAT 组反而小幅高于无 QAT 组（`ASTC 6×6: 33.64 vs 33.61 dB`），说明余弦退火均匀量化噪声能在无感知损失的前提下赋予解码器轻微抗噪鲁棒性，但**均匀点噪声（QAT）无法替代针对 `4×4 / 6×6 / 8×8` 块内双端点量化与空间相关性的 ASTC 感知训练**。
3. **【事实】潜在特征线性色彩空间刚性验证（[task3_astc_colormode_diag.csv](task3_astc_colormode_diag.csv)，`stone_paving070 512² Quality ASTC 6×6`）**：

| ASTC 编码 / GPU 解码方式 | 潜空间 MSE | 加权 PSNR | Albedo PSNR | 法线 Mean / P95 | 失效原因 |
|---|---|---|---|---|---|
| **`-cl` 线性 LDR（正确）** | **`1.398×10⁻³`** | **`27.79 dB`** | `28.40 dB` | **`6.78° / 18.78°`** | 均匀四通道线性最小化 L2 |
| `-cs` 编码 + `-ds` 正确解码成线性（仅非均匀权重） | `1.398×10⁻³` | `27.77 dB` | `28.41 dB` | `6.78° / 18.79°` | 仅在暗部/亮部施加重加权 |
| **`-cs` 误配线性渲染或 `-cl` 误开硬件 sRGB 解码** (`srgb_gpu_decode`) | **`3.837×10⁻²` (`27×`)** | **`16.14 dB`** | `16.23 dB` | **`11.70° / 29.86°`** | 潜在特征遭 `pow(2.2)` 畸变 |
| **误用 `-normal` 法线块模式** | **`4.852×10⁻²` (`35×`)** | **`12.09 dB`** | `16.58 dB` | **`52.48° / 80.21°`** | 编码器强丢弃 B/A 通道并以球面单位向量约束重构 R/G |

### 5.4 原图、分阶段重建图与误差热力图视觉对比

![stone_paving070 分阶段视觉重建与误差热力图](figures/fig05_task3_visual_heatmaps_stone_paving070.png)

![composite_rusty_metal 分阶段视觉重建与误差热力图](figures/fig05_task3_visual_heatmaps_composite_rusty_metal.png)

---

## §6 Task 4：纹理过滤顺序与 Mipmap 级别验证（软件参考模拟）

> **硬件环境与模拟边界声明**：经 `vulkaninfo` 探测（[task4_env_probe.json](task4_env_probe.json)），本机 `NVIDIA GeForce RTX 5060` 桌面显卡不支持硬件 `ASTC_LDR` 纹理采样（`hardware_astc_tmu_available = false`），故本节全部对比均在 **CPU/PyTorch 软件参考实现（`simulation_mode = software_reference_simulation`）** 上精确执行数学验证，**未声称且未测得 GPU TMU 硬件实测性能**。

数据源：[task4_filtering_mipmap.csv](task4_filtering_mipmap.csv)（`stone_paving070` & `composite_rusty_metal`, `512²`, `Mip 0..4`）。对比两种路径：
- **Method A（物理参考顺序）**：先逐纹素运行神经解码得到材质 Mip0，再按物理域（Albedo 经 sRGB→Linear 盒滤后再转回 sRGB、Normal 经单位矢量平均后再归一化）进行双线性、三线性或 `2×` Mip 降采样。
- **Method B（硬件等价部署顺序）**：先对两张 4 通道线性特征纹理执行硬件等价的双线性采样 / `2×` Box Mip 链生成 / 三线性权重混合，再对最终特征向量运行 **单次神经解码**。

| 实验工况（`2 mats` 均值） | 方案 / 激活 / 阶段 | Method A vs GT (dB) | Method B vs GT (dB) | `B − A` (dB) | `|A − B|` 原始最大差 | 法线 `|A − B|` (°) |
|---|---|---|---|---|---|---|
| **亚像素双线性 (0.5 texel shift)** | Quality · `Affine (无截断证明)` · FP32 | `46.75` | `44.95` | `-1.80` | **`2.38×10⁻⁷`** | **`0.000004°`** |
| 亚像素双线性 | Quality · `Affine (含[0,1]截断)` · FP32 | `46.77` | `44.95` | `-1.82` | `0.0641` | `0.0047°` |
| 亚像素双线性 | Quality · `Hard-Swish` · FP32 | `49.07` | `46.85` | `-2.22` | `0.0869` | `0.1046°` |
| 亚像素双线性 | Quality · `Hard-Swish` · ASTC 6×6 | `38.29` | `37.58` | `-0.71` | `0.0951` | `0.0952°` |
| 亚像素双线性 | Quality · `EXP-003 MLP` · FP32 | `54.83` | `50.26` | **`-4.57`** | `0.1244` | `0.2422°` |
| 亚像素双线性 | **Perf** · `Affine (含[0,1]截断)` · FP32 | `47.26` | `43.93` | **`-3.32`** | `0.1183` | **`0.6563°`** |
| 亚像素双线性 | **Perf** · `Hard-Swish` · FP32 | `47.15` | `43.98` | **`-3.17`** | `0.1598` | **`0.5327°`** |
| 亚像素双线性 | **Perf** · `EXP-003 MLP` · FP32 | `52.90` | `46.92` | **`-5.98`** | `0.1522` | **`0.6047°`** |
| **三线性 LOD 0.5 / 1.5 / 2.5** | Quality · `Affine` · FP32 | `45.93 / 47.21 / 47.91` | `44.86 / 44.08 / 43.24` | `-1.07 / -3.13 / -4.66` | — | `0.03° / 0.06° / 0.09°` |
| 三线性 LOD 0.5 / 1.5 / 2.5 | Quality · `Hard-Swish` · FP32 | `48.01 / 49.34 / 50.21` | `46.46 / 45.05 / 43.05` | `-1.55 / -4.29 / -7.15` | — | `0.13° / 0.22° / 0.30°` |
| 三线性 LOD 0.5 / 1.5 / 2.5 | Quality · `EXP-003 MLP` · FP32 | `51.43 / 52.73 / 53.09` | `49.58 / 46.15 / 42.43` | `-1.85 / -6.58 / -10.66` | — | `0.27° / 0.39° / 0.59°` |
| 三线性 LOD 0.5 / 1.5 / 2.5 | **Perf** · `Hard-Swish` · FP32 | `47.23 / 49.06 / 50.05` | `44.33 / 40.19 / 35.73` | `-2.90 / -8.87 / -14.32` | — | `0.41° / 0.85° / 1.11°` |
| **Mip 1 / 2 / 3 / 4 金字塔** | Quality · `Hard-Swish` · FP32 | `48.57 / 50.34 / 51.98 / 53.86` | `46.46 / 45.45 / 43.50 / 41.60` | `-2.11 / -4.89 / -8.48 / -12.26` | — | `0.11° / 0.19° / 0.27° / 0.31°` |
| Mip 1 / 2 / 3 / 4 金字塔 | Quality · `Hard-Swish` · ASTC 6×6 | `38.01 / 42.29 / 46.54 / 49.97` | `34.25 / 33.16 / 32.28 / 31.53` | `-3.76 / -9.14 / -14.26 / -18.45` | — | `3.50° / 3.69° / 3.91° / 3.78°` |
| Mip 1 / 2 / 3 / 4 金字塔 | **Perf** · `Hard-Swish` · FP32 | `47.51 / 49.77 / 51.67 / 53.70` | `38.65 / 35.19 / 30.80 / 26.76` | `-8.86 / -14.58 / -20.88 / -26.94` | — | `1.35° / 1.85° / 2.28° / 2.73°` |

![Task 4 纹理过滤顺序与 Mipmap 级别软件参考模拟结果](figures/fig06_task4_filtering_and_mipmap.png)

### 6.1 核心机理发现

1. **【推导与事实】无截断仿射算子的精确交换律 vs 物理空间不可交换性**：当关闭 `[0, 1]` 输出截断且直接对比线性材质插值时，纯仿射解码器 `W z + b` 与双线性插值满足严格的分配律 \(W(\sum w_i z_i)+b = \sum w_i(W z_i+b)\)，实测最大全张量绝对差仅 **`2.38×10⁻⁷`**（FP32 舍入误差，`ab_psnr = 149.3–150.0 dB`）。但即便在此时，`Method B vs GT_phys`（`41.61 dB`）依然显著低于 `Method A vs GT_phys`（`45.01 dB`, `stone_paving070`），原因是 **Albedo 属于 sRGB 非线性域、Normal 属于单位球面流形**——对解出的输出直接执行硬件线性过滤（不转 Linear 光空间且不先归一再插值）本身就是物理近似误差（`gt_linear_vs_phys_ab_mse = 3.69×10⁻⁵`）。
2. **【事实】非线性深度放大过滤偏差**：在 `Quality FP32` 亚像素偏移上，线性运算的 `|A − B|` 依次按 `Affine (0.0047°) < Hard-Swish (0.105°) < EXP-003 MLP (0.242°)` 单调扩大；到 `Mip 4` 与 `Trilinear LOD=2.5` 时，由于宽核 `16×16` 盒滤将潜在特征向全局均值收缩，非线性模型（尤其是多层 `EXP-003 MLP`）在收缩区间的畸变使 `Method B` 急速塌缩（`-20.9 dB`），而 `Affine` 尚能保持稳定斜率（`-12.8 dB`）。
3. **【解释】`Performance` 半分辨率网格的跨尺度失配惩罚**：尽管 `Affine` 满足线性交换律，在 `Performance` 方案下，亚像素偏移和 Mip 1–4 上 **连 `Affine` 的 `Method A` 与 `Method B` 也产生了严重分歧**（亚像素法线差达 `0.656°`，`Mip 4` PSNR 掉 **`-27.1 dB`**）。因为 `Grid 0`（`512²`）与 `Grid 1`（`256²`）的纹素中心存在 **`0.5` 细网格像素的半格相位偏移**，且在低级 Mip 盒滤时，`Grid 1` 的采样支持域比 `Grid 0` 宽 `2×`——对两张不同分辨率网格分别做盒滤降采样后再送入未经过多 Mip 联合监督的解码器，等效于改变高频与低频潜在分量的空间配准关系，从而严重破坏高频重建。
4. **【事实】训练期 `subpixel_sampling` 的净益处**：开启 `subpixel_sampling (ratio=0.5, jitter=0.5)` 后，`Quality Hard-Swish FP32` 在亚像素偏移下的 `Method B` PSNR 提升 `+0.42 dB`（`stone_paving070`: `40.86 → 41.28 dB`）与 `+0.64 dB`（`composite_rusty_metal`: `51.79 → 52.43 dB`），证明训练期随机亚像素抖动确实有效抑制了未见插值点上的隐空间振铃。

---

## §7 Task 5：统一口径 Rate-Distortion 性能对比

### 7.1 环境约束与公平对比口径声明

- **原版 RTXNTC 本地状态（[rtxntc_status.json](rtxntc_status.json)）**：经实地核查，`third_party/RTXNTC` 仅包含源码骨架，外部子模块 `donut / implot / lodepng / optix` 为空目录且工作区不存在预编译 `ntc-cli.exe`。遵循科学诚信原则，**不伪造或转抄非本机统一材质口径的 RTXNTC 数字**。
- **统一数据与总存储口径**：全部对比统一基于 **EXP-004 全部 6 组原生 9/10 通道真实材质**（`512²` 与 `1024²`），采用统一总打包码率 `bpp = 8 × TotalBytes / (H · W)`：
  - **Direct ASTC (packed)**：按通道打紧为尽量少的 `RGBA8` 纹理（9ch/10ch 均需 **3 张** 4 通道纹理）+ 16B `.astc` 头，经 `astcenc -cl`（Albedo 使用 `-cs` sRGB 并经正确 sRGB 空间评估）；包含 `4×4 / 6×6 / 8×8 / 10×10 / 12×12`。
  - **Direct ASTC (per-map)**：按引擎贴图集分别压缩（`Albedo(RGBA/RGB) + Normal + Rough + AO + Height (+ Metal)`，共 `5–6` 张贴图，真实贴图拆分更贴近未合并槽位管线）。
  - **EXP-003 Model D (`512²`)**：多级金字塔 `FP32` 网格（`4 / 8 / 16 bpp` 三档预算）+ `6 → 64 → 64 → C` ReLU MLP（`2500` 步复现，并在表/图中同时标注其 `FP16-equiv` 纯浮点半精参考线）。
  - **FNTC Quality & Performance**：经实际导盘、`astcenc v5.3.0 -cl` 编码后重加载解码（包含 `.astc` 头 + 解码器 `.npz` + `meta.json` 全部字节）。

### 7.2 全部对比方法 Rate-Distortion 总表（6 组材质均值，[task5_rd_summary.csv](task5_rd_summary.csv)）

| 分辨率 | 方法族 (`method_family`) | 规格 / 块尺寸 | 总码率 (bpp) | 净载荷 (bpp) | 加权 PSNR (dB) | Albedo PSNR / SSIM | Mean SSIM | 法线 Mean / P95 |
|---|---|---|---|---|---|---|---|---|
| **512²** | **Direct ASTC (packed)** | `4×4 / 6×6 / 8×8 / 10×10 / 12×12` | `24.00 / 10.84 / 6.00 / 3.96 / 2.71` | `24.00 / 10.83 / 6.00 / 3.96 / 2.71` | **`42.89 / 36.67 / 34.01 / 32.27 / 30.99`** | `45.81 / 40.15 / 37.36 / 35.61 / 34.34` | `0.982 / 0.943 / 0.903 / 0.865 / 0.830` | `1.32° / 3.06° / 4.03° / 4.73° / 5.25°` |
| 512² | Direct ASTC (per-map) | `4×4 / 6×6 / 8×8 / 10×10 / 12×12` | `41.34 / 18.66 / 10.34 / 6.82 / 4.67` | `41.33 / 18.66 / 10.33 / 6.82 / 4.66` | `45.29 / 37.94 / 34.99 / 33.04 / 31.68` | `45.81 / 40.15 / 37.36 / 35.61 / 34.34` | `0.996 / 0.978 / 0.948 / 0.913 / 0.879` | `1.32° / 3.06° / 4.03° / 4.73° / 5.25°` |
| 512² | EXP-003 Model D (FP32) | `4 / 8 / 16 bpp target` | `4.08 / 8.07 / 16.06` | `3.99 / 7.97 / 15.96` | `29.97 / 30.98 / 32.46` | `32.65 / 33.50 / 34.83` | `0.772 / 0.804 / 0.851` | `6.44° / 5.95° / 5.17°` |
| 512² | **FNTC Quality (ASTC)** | `4×4 / 6×6 / 8×8` | `16.06 / 7.28 / 4.06` | `16.00 / 7.22 / 4.00` | `34.39 / 32.06 / 30.80` | `36.08 / 33.69 / 32.56` | `0.884 / 0.829 / 0.797` | `2.83° / 4.20° / 5.06°` |
| 512² | **FNTC Perf (ASTC)** | `4×4 / 6×6 / 8×8` | `10.06 / 4.57 / 2.56` | `10.00 / 4.51 / 2.50` | `34.05 / 31.66 / 30.24` | `35.85 / 33.57 / 32.40` | `0.894 / 0.839 / 0.800` | `3.40° / 4.76° / 5.60°` |
| **1024²** | **Direct ASTC (packed)** | `4×4 / 6×6 / 8×8 / 10×10 / 12×12` | `24.00 / 10.71 / 6.00 / 3.89 / 2.71` | `24.00 / 10.71 / 6.00 / 3.89 / 2.71` | **`42.70 / 36.22 / 33.54 / 31.88 / 30.78`** | `46.18 / 40.27 / 37.34 / 35.56 / 34.39` | `0.985 / 0.951 / 0.915 / 0.880 / 0.849` | `1.53° / 3.59° / 4.77° / 5.57° / 6.17°` |
| 1024² | **FNTC Quality (ASTC)** | `4×4 / 6×6 / 8×8` | `16.01 / 7.15 / 4.01` | `16.00 / 7.14 / 4.00` | `34.53 / 31.97 / 30.67` | `36.45 / 33.94 / 32.75` | `0.894 / 0.844 / 0.812` | `3.07° / 4.74° / 5.79°` |
| 1024² | **FNTC Perf (ASTC)** | `4×4 / 6×6 / 8×8` | `10.01 / 4.49 / 2.51` | `10.00 / 4.47 / 2.50` | `33.95 / 31.54 / 30.13` | `36.13 / 33.81 / 32.58` | `0.907 / 0.856 / 0.815` | `3.79° / 5.41° / 6.41°` |

### 7.3 “同块尺寸” vs “同真实码率”严密拆解（[task5_same_format_vs_matched_rate.csv](task5_same_format_vs_matched_rate.csv)）

![Task 5 统一码率 Rate-Distortion 对比曲线](figures/fig07_task5_rate_distortion.png)

1. **【事实】绝不能把“相同 ASTC 块尺寸”误认作“相同码率”**：
   - 在 **相同 ASTC `6×6` 格式**下，9/10 通道的 `Direct ASTC (packed)` 需要打包成 **3 张纹理**（`10.84 bpp` @ `512²`），未打包的 `per-map` 更需 `18.66 bpp`；而 `FNTC Quality` 仅存 **2 张纹理**（`7.28 bpp`，省 `32.8%` 码率），`FNTC Performance` 仅 **1.25 张等效全分辨率纹理**（`4.57 bpp`，省 `57.8%` 码率）。因此同格式 `6×6` 下 `FNTC Quality` 落后 `Direct ASTC packed` `4.61 dB` 并不在同一个码率纵切面上。
2. **【事实】相同近似真实码率下的公平胜负**：
   - **FNTC Quality vs EXP-003 Model D (`512²`)**：在完全匹配的真实码率下（`~4 / ~8 / ~16 bpp`），FNTC Quality 全面领先 EXP-003 Model D **`+0.83 dB`**（`4.06 vs 4.08 bpp`）、**`+1.08 dB`**（`7.28 vs 8.07 bpp`，且码率更省 `0.79 bpp`）与 **`+1.93 dB`**（`16.06 vs 16.06 bpp`），同时将单纹素解码 MACs 从 `10,758` 削减至 `72`（`>130×`）。
   - **当前基线 FNTC vs Direct ASTC (packed)**：在匹配码率切面上，**`FNTC Quality (6×6, 7.28 bpp)` 低于 `Direct ASTC packed (8×8, 6.00 bpp)` `-1.95 dB` (`512²`) / `-1.57 dB` (`1024²`)**；`FNTC Performance (6×6, 4.57 bpp)` 低于 `Direct ASTC packed (10×10, 3.96 bpp)` `-0.61 dB` (`512²`) / **`-0.34 dB` (`1024²`)**；`FNTC Performance (8×8, 2.56 bpp)` 低于 `Direct ASTC packed (12×12, 2.71 bpp)` `-0.75 dB` (`512²`) / `-0.65 dB` (`1024²`)。
   - **对比未合并 `Direct ASTC per-map`**：`FNTC Quality 4×4`（`16.06 bpp`, `34.39 dB`）仍略低于 `Direct ASTC per-map 6×6`（`18.66 bpp`, `37.94 dB`），而要达到接近 `Direct ASTC packed 12×12`（`30.99 dB @ 2.71 bpp`）的相近画质，`FNTC Quality 8×8`（`30.80 dB`）需 `4.06 bpp`（多约 `50%` 码率），`FNTC Performance 6×6`（`31.66 dB`）需 `4.57 bpp`；从反方向看，在 `512²` 下将 **未做 ASTC 感知训练的 FNTC** 提升至 `34.39 dB`（`Quality 4×4, 16.06 bpp`），而 `Direct ASTC packed` 只需 `8×8`（`6.00 bpp`, `34.01 dB`）或 `6×6`（`10.84 bpp`, `36.67 dB`）。
3. **【解释】根本物理原因（与 Task 3 闭环诊断严格互证）**：Task 3 已证实，未经过 ASTC 块压缩损失参与反传的基线 FNTC 在 `RGBA8` 阶段其实已具备高达 `40.2–45.2 dB` 的极高潜空间重构潜力；但训练期未模拟 ASTC 块的像素共享双端点/空间分区约束，导致学出来的 8 维特征纹素在空间上剧烈震荡（高局部对比度），令标准 `astcenc` 块编码器在 `4×4～8×8` 块上一次性抹掉 **`6.7–14.9 dB`** 的表征精度。这从实验上干净地解释了：**为什么公开基线 FNTC（无 ASTC-aware 训练 / 无 SR 基座）在同码率下尚不敌直接 ASTC packed，以及后续若要在 `2–5 bpp` 超越 Direct ASTC 必须引入可微 ASTC 块感知训练（或原生高频残差先验）**。

---

## §8 Task 6 交互式 FNTC 实验室 & Task 7 EXP-003 勘误归档

### 8.1 Task 6：交互式 FNTC 全链路与分阶段压缩教学实验室

- **页面入口**：**[docs/explainer/fntc.html](../../../docs/explainer/fntc.html)**（配套真实导出数据 [fntc_data.json](../../../docs/explainer/fntc_data.json)、188 张真重加载 PNG 缩略图 [fntc_assets/](../../../docs/explainer/fntc_assets/) 及纯前端精确数学核 [fntc_lab.js](../../../docs/explainer/fntc_lab.js)），并与已有 [EXP-003 NTC 实验室](../../../docs/explainer/index.html) 及 [FNTC 入门概览](../../../ntc_explainer.html) 互链。
- **真实数据 vs 教学示意严格界分**：
  1. **真实实验资产驱动模块**（绿标 `实测`）：支持切换 4 组完整 9/10ch 材质、**`NTC vs FNTC` 架构对比**、**`Quality vs Performance`**、4 个训练 **Checkpoint (`0 / 350 / 1400 / 3500`)**、5 阶段 (**`FP32 / RGBA8 / ASTC 4×4 / 6×6 / 8×8`**) 与 ASTC Block Size、以及所有实际打包字节数、PSNR/SSIM/法线指标、两张真实 4ch Feature Textures（RGB + Alpha 拆图）、可调 `(pxX, pxY)` / UV 双线性四邻域权重、8D 潜在向量（实时显示相对于 FP32 的量化漂移）、完整 `8→9 / 8→10` 逐项展开矩阵向量乘与真实训练反向传播梯度快照。
  2. **教学/软件模拟模块**（橙/蓝标明）：`Hard-Swish / Hard-GELU / LeakyReLU / Affine` 函数曲线可拖动探针（同步叠加当前 UV 全通道实测工作点）；**纹理过滤顺序 (`Method A` vs `Method B`) 与 `Mip 0..4`** 全盘显式标注为“**软件参考模拟（本地 RTX 5060 无硬件 ASTC TMU）**”。
- **跨语言数学对拍验证**：`tests/test_exp004.py::test_fntc_explainer_js_math_exactness` 直接调用 `Node.js` 加载 `fntc_lab.js` 与 PyTorch `FNTCModel` 对拍双线性采样、8D 潜变量、`8→9` Hard-Swish 与 `Method A/B` 过滤输出，全部数值误差 **`< 10⁻⁵`**。

### 8.2 Task 7：EXP-003 单纹素追踪与坐标约定勘误

- 核查对象：`ntc_lab/src/ntc_lab/models/grid.py`、`pbr_train.py`、`docs/explainer/exp003_lab.js`、`ntc_lab/reports/exp003/exp003c_trace.json` 与 `ntc_lab/reports/exp003/REPORT.md:328`。
- **核查结论**：全部 EXP-003 Python 训练代码、Trace JSON 三级连续网格坐标（`Level 0/1/2` 与 `F.grid_sample(align_corners=True)` 实测最大插值差均为 **`0.0`**）以及交互页 JS 数学核**完全一致且不存在任何坐标扰动错误**；唯一错误是 `ntc_lab/reports/exp003/REPORT.md:328` 表格文本误将 `align_corners=True` 写成了 `align_corners=False`。
- 已独立存档至 **[ntc_lab/reports/exp003/ERRATA.md](../exp003/ERRATA.md)**，未修改或覆盖任何原始 EXP-003 实验产物。

---

## §9 复现命令与交付物清单

### 9.1 一键复现与测试命令

```powershell
# 1. 运行全套单元与回归测试（包含 EXP-001/002/003 与 EXP-004 数学/JS/ASTC 闭环验证）
.\ntc_lab\.venv\Scripts\python.exe -m pytest -q ntc_lab\tests

# 2. 分阶段或全流程运行 EXP-004（默认会按 skip_existing 复用已验证产物或重跑）
.\ntc_lab\.venv\Scripts\python.exe -m ntc_lab.cli run --exp exp004 --config ntc_lab/configs/exp004_fntc.yaml
.\ntc_lab\.venv\Scripts\python.exe -m ntc_lab.cli publish --exp exp004 --dest ntc_lab/reports/exp004

# 3. 本地启动静态 HTTP 服务查看交互式 FNTC 实验室（需通过 HTTP 服务以 fetch fntc_data.json）
.\ntc_lab\.venv\Scripts\python.exe -m http.server 8765 --bind 127.0.0.1
# 浏览器打开 http://127.0.0.1:8765/docs/explainer/fntc.html
```

### 9.2 核心交付物索引

- **源码与编解码模块**：
  - `ntc_lab/src/ntc_lab/models/fntc.py`（texel-center circular repeat 双线性采样、STE 量化、`Affine / LeakyReLU / Hard-GELU / Hard-Swish / EXP-003 MLP`、`FNTCModel`）
  - `ntc_lab/src/ntc_lab/codecs/astc_codec.py`（`astcenc v5.3.0 -cl / -cs / -normal` 真实封装与字节/头校验）
  - `ntc_lab/src/ntc_lab/codecs/fntc_export.py`（5 阶段磁盘包序列化与严格磁盘重加载重建）
  - `ntc_lab/src/ntc_lab/fntc_train.py`、`ntc_lab/src/ntc_lab/fntc_filtering.py`、`ntc_lab/src/ntc_lab/exp004.py`、`ntc_lab/src/ntc_lab/analysis/plots4.py`
  - `ntc_lab/tests/test_exp004.py`、`ntc_lab/configs/exp004_fntc.yaml`
- **技术对照与勘误文档**：
  - [docs/fntc_reference.md](../../../docs/fntc_reference.md)（源码差异核查对照）
  - [ntc_lab/reports/exp003/ERRATA.md](../exp003/ERRATA.md)（Task 7 勘误）
- **交互式教学页**：[docs/explainer/fntc.html](../../../docs/explainer/fntc.html)、[docs/explainer/fntc_lab.js](../../../docs/explainer/fntc_lab.js)、[docs/explainer/fntc_data.json](../../../docs/explainer/fntc_data.json)
- **真实导出资产、统计归档与图表**：[staged_assets/stone_paving070__sz512__quality__s0](staged_assets/stone_paving070__sz512__quality__s0/)、`ntc_lab/reports/exp004/*.csv`、`ntc_lab/reports/exp004/figures/fig01..fig07.png`
