# EXP-010：C-SCA8 中心化尺度衰减实验报告

**C-SCA8: Centered Channel-Scale Attenuation on G2 Grouped FNTC**

- 分支：`codex/exp010-csca8`，基线提交 `f96bf29`（EXP-010 实现），实验代码与结果均由该分支本地运行生成
- 实验计划：[EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)
- 配置文件：[exp010_csca8.yaml](../../configs/exp010_csca8.yaml)
- 实现代码：[exp010.py](../../src/ntc_lab/exp010.py)、[exp010_model.py](../../src/ntc_lab/exp010_model.py)、[exp010_fit.py](../../src/ntc_lab/exp010_fit.py)、[exp010_train.py](../../src/ntc_lab/exp010_train.py)、[exp010_report.py](../../src/ntc_lab/exp010_report.py)
- 单元测试：[test_exp010.py](../../tests/test_exp010.py)（与 `test_exp009.py` 联合运行 19/19 通过）
- 原始 CSV：[results.csv](results.csv)、[summary.csv](summary.csv)、[frozen_results.csv](frozen_results.csv)、[joint_results.csv](joint_results.csv)
- 派生对比表：[center_effect_table.csv](center_effect_table.csv)、[budget16b_comparison.csv](budget16b_comparison.csv)、[budget_pairs_per_case.csv](budget_pairs_per_case.csv)、[quantization_comparison.csv](quantization_comparison.csv)、[quantization_pairs_per_case.csv](quantization_pairs_per_case.csv)、[scale_summary.csv](scale_summary.csv)
- 对比图表：[figures/](figures/)
- 原始运行目录（Git 忽略）：`ntc_lab/runs/exp010_csca8/`

> 边界声明：全部结果由本地 NVIDIA GeForce RTX 5060、256² 分辨率、3 种材质（stone_paving070 / ground_068 / metal_plates013）、seed 0、ASTC 6×6 medium 生成；配置为默认的 33 个冻结案例 + 17 个联合训练案例 / 材质，共 150 个案例、624 行结果。冻结阶段复用 EXP-009 Task 2 的 6×6 V4_G2_SCA8 检查点（原始文件名不含块规格）。联合阶段为从零开始的 L3 训练 + ASTC 联合选块 + Decoder 重拟合。本报告区分实测结果、数学关系与未验证假设；原生 GPU 耗时、真实显存分配、多 seed 统计与 512²/1024² 扩展均未执行。

---

## 0. 执行摘要

1. **中心化确实缓解了 DC 偏移，并让 Scale 真正离开 1**：冻结阶段（固定 EXP-009 V4 骨干，delta 目标，fp32，α=0.4）中，zero 中心下 8 个通道的 Scale 停在 `0.929–1.000`（min_scale 平均 `0.911`，且 α=0.1/0.2/0.4/1.0 结果完全相同，说明零点中心把最优缩放锁在接近 1 的边界）；改用 `mean` 中心后 min_scale 平均降到 `0.695`（stone_paving070 达到下界 `0.600`），且 `E_delta` 从 `0.965` 降至 `0.843`。其中 `E_delta_dc` 从 `0.026` 降至 `0.010`（−62%），`E_delta_ac` 从 `0.939` 降至 `0.832`（−0.107）；`learned`/`group` 中心的 `E_delta_dc` 分别进一步降到 `0.006`/`0.008`。
2. **Scale 摆脱“接近 1”的限制**：冻结 delta 下，`mean/learned/group` 的 min_scale 随 α 单调下探：α=0.1 → `0.900`（触及 α 下界），α=0.2 → `0.800`（触界），α=0.4 → `0.695/0.689/0.688`，α=1.0 → `0.686/0.678/0.671`；zero 中心始终为 `0.911`。逐通道看，细层分支（G_{2k} 的 4 个通道）衰减更明显（s0–s3 约 `0.70–0.82`），粗层分支（G_{2k+1} 的 4 个通道）衰减较弱（s4–s7 约 `0.86–0.94`）。联合训练（L3，从零）下 `mean` 的 min_scale 为 `0.750`（α=0.4）/`0.730`（α=1.0），`group` 可低至 `0.600`/`0.287`，zero 仍停在 `0.909–0.930`。
3. **相同 16 B 预算下画质收益显著且量化几乎无损**：同精度（W/b FP16）下，`zero/scale16`（8 个 FP16 增益 = 16 B）与 `mean/deploy`（8 B 归一化 u + 8 B 中心 = 16 B）总字节完全相同（256² 平均 `40,280 B`）。冻结 delta α=0.4 时，`mean/deploy` 相对 `zero/scale16`：`odd_psnr +0.563 dB`（stone +1.008 / ground +0.257 / metal +0.423）、`intra_half_psnr +0.110 dB`、`half_psnr −0.066 dB`、`cross_half_psnr −0.330 dB`、`E_delta −0.123`、`E_delta_normal −0.156`、`half_normal_deg −0.030°`。改用 `balanced` 目标后：`odd +0.555`、`half +0.025`、`intra +0.124`、`cross −0.124`、`E_delta −0.116`，连续与半整数质量转为净正收益。联合阶段 α=0.2 时：`odd +0.250`、`half +0.001`、`intra +0.100`、`cross −0.147`、`E_delta −0.100`、`lod0 +0.087 dB`。
4. **precision/量化影响可忽略**：FP32 → u8（归一化 u + 中心 8 bit）与 FP32 → deploy（FP16 W/b + u8 调制）的 odd PSNR 最大绝对变化不超过 `0.010 dB`；`direct_u8` 与 `u8` 的平均差 ≤ `0.002 dB`；`zero/deploy`（8 B 调制）相对 `zero/scale16`（16 B）平均差 ≤ `0.01 dB`。说明 16 B 预算下的收益主要来自“中心化带来的有效缩放”，而非额外比特精度。
5. **联合训练复现了中心化收益但幅度更小**：联合阶段 G2 对照（L3 训练后）的 odd_psnr 已达 `35.051`、E_delta `1.000`；`mean/deploy` α=0.4 相对同阶段 G2：`odd +0.174 dB`、`E_delta −0.126`、`lod0 +0.092 dB`、min_scale `0.750`；`learned` α=0.4：`odd +0.195`、`E_delta −0.129`、`lod0 +0.101`；`group` α=0.4：`odd +0.162`、`E_delta −0.183`、`lod0 +0.090`；而 `zero` α=0.4 仅 `odd −0.020`、`E_delta −0.029`。best odd 为 `learned` α=1.0 `35.263`（+0.212 dB）。
6. **拟合收敛情况**：96 次冻结拟合中 94 次 `fit_ok=True`；2 次达到 maxiter=150（`STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT`）：`stone_paving070` delta learned α=0.4 与 `metal_plates013` delta learned α=0.1。汇总中 `fit_warnings` 已保留，对应组均值包含这两个未收敛案例（其余中心/目标均收敛）。

---

## 1. 执行范围与环境

- 设备/环境：RTX 5060，`ntc_lab/.venv`（PyTorch 2.9.1+cu128），本地 `tools/astcenc`（v5.3.0）。
- 输入检查点：复用 EXP-009 Task 2 的 V4_G2_SCA8 检查点
  - `runs/exp009_shared_sca/models/task2_stone_paving070_sz256_V4_G2_SCA8_s0.pt`
  - `runs/exp009_shared_sca/models/task2_ground_068_sz256_V4_G2_SCA8_s0.pt`
  - `runs/exp009_shared_sca/models/task2_metal_plates013_sz256_V4_G2_SCA8_s0.pt`
  - 该分支 `--require-checkpoints` 校验全部找到；冻结阶段只丢弃旧 `sca_raw` 增益，保留网格、W、b。
- 覆盖：`centers = [zero, mean, learned, group]`，`alphas = [0.1, 0.2, 0.4, 1.0]`，`fit_losses = [delta, balanced]`，`joint = {objective: L3, lambda_delta: 0.5, refit_steps: 250, alt_rounds: 1}`；`fit_uv=8192`，测试整数 LOD 131,072 点，半整数 LOD 取同批前 32,768 点。
- 单元测试：`.venv\Scripts\python.exe -m pytest -q tests/test_exp010.py tests/test_exp009.py` → `19 passed`；`--phase both --smoke --device cpu` 端到端通过（14 案例，55 行，真实 ASTC）。
- 完整运行：`.venv\Scripts\python.exe -m ntc_lab.cli exp010 --phase both --device cuda --require-checkpoints`，共 150 个案例，日志 `runs/exp010_run.log`；运行时间 16:49:42 → 18:08:35（约 79 分钟）；输出 624 行 `results.csv` 与 `summary.csv`。

---

## 2. 变量与规则回顾

对同一 UV 的一对特征图，令 `x = concat(G[2k], G[2k+1])`（8 维）：

- 偶数端点（LOD 2k）：`T = W x + b`
- 奇数端点（LOD 2k+1）：`T = W (x − α u ⊙ (x − μ)) + b`，实际增益 `s = 1 − α u`，`u_i ∈ [0,1]`，`α ∈ {0.1, 0.2, 0.4, 1}`
- 组内连续 LOD 直接插值增益，跨组插值当前奇数端点与下一组偶数端点，最后执行 clamp 与法线归一化。
- 中心项在实现中写成奇数端点的偏置修正 `W @ (αu ⊙ μ)`，因此复用 EXP-009 的采样与解析 Jacobian；ASTC 选块期间固定中心，选块后刷新统计中心；仅 `group` 在未量化时逐组精确保留特征均值。

| center | 缩放中心 | 量化调制载荷（256² 9 通道实测 mod_bytes） |
|---|---|---:|
| G2 | 恒等对照 | 0 B |
| zero | 原点（无中心） | 8 B（`u8`） |
| mean | 前三组空间通道均值的等权平均（8 维共享） | 16 B（8 B u + 8 B 中心） |
| learned | 从共享均值初始化并优化 8 个中心 | 16 B（8 B u + 8 B 中心） |
| group | 每个完整组各自的通道均值 | 32 B（8 B u + 3×8 B 中心，3 组） |

> 实测 256²、6×6 下纹理净载荷为 `40,096 B`；9 通道材质的 FP16 W/b 为 `162 B`（metal_plates013 为 10 通道，`180 B`），9 通道 FP32 W/b 为 `324 B`。因此同精度 9 通道材质：G2 deploy `40,258 B`；zero deploy `40,266 B`；zero scale16 / mean deploy / learned deploy 均为 `40,274 B`（16 B 调制）；group deploy `40,298 B`。

**精度编码**（来自实验计划）：`fp32`（FP32 W/b + 浮点调制参考）、`direct_u8`（FP32 W/b，直接量化 s，中心按特征编码量化）、`u8`（FP32 W/b，归一化 u 与中心各 8 bit）、`scale16`（仅 zero 对照，FP16 W/b + 8 个 FP16 增益 = 16 B）、`deploy`（FP16 W/b + 归一化 u/中心 8 bit）。量化模拟先舍入再以 FP32 解码；`bpp` 统计整条 ASTC 净载荷 + W + b + 调制字节，按原图像素数折算，未计容器头/布局对齐/实验规格。`modulation.bin` 保存 8 个 `round(255u)` 及中心码，中心解码为 `code/256 − 255/512`。

---

## 3. 冻结阶段结果（固定 EXP-009 V4 骨干）

输出：[frozen_results.csv](frozen_results.csv)、[results.csv](results.csv)。以下均值均为 3 种材质均值（除逐材质表）。

### 3.1 恒等校验与 G2 对照

- 冻结阶段所有非 G2 变体的 LOD0 PSNR 与 G2 完全相同：`fp32` 最大绝对差 `0.000000 dB`，`deploy` 最大绝对差 `0.000000 dB`（因为缩放只作用于奇数端点/连续 LOD，偶数端点不受影响）。
- 冻结 G2 fp32 均值：LOD0 `31.995`、odd `34.244`、half `35.003`、intra_half `34.671`、cross_half `35.500`、`E_delta 1.000`、`E_delta_dc 0.002`、`E_delta_ac 0.998`、`E_delta_normal 1.000`、`half_normal_deg 2.268°`、bpp `4.936`。
- 逐材质 G2（fp32）：stone_paving070 odd `33.728` / half `34.876` / `E_delta 1.0`；ground_068 odd `35.669` / half `35.655`；metal_plates013 odd `33.335` / half `34.478`。

### 3.2 中心化与 E_delta 的 DC / AC 分解

**冻结 fp32 `delta` 目标（3 材质均值，E_delta_dc + E_delta_ac = E_delta）**：

| center | α | odd_psnr | half_psnr | intra_half | cross_half | E_delta | E_delta_dc | E_delta_ac | E_delta_normal | half_normal_deg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zero | 任意 | 34.404 | 35.035 | 34.713 | 35.517 | 0.965 | 0.026 | 0.939 | 1.034 | 2.238 |
| mean | 0.1 | 34.711 | 35.000 | 34.775 | 35.337 | 0.892 | 0.004 | 0.888 | 0.918 | 2.230 |
| mean | 0.2 | 34.910 | 34.984 | 34.814 | 35.238 | 0.852 | 0.008 | 0.844 | 0.891 | 2.214 |
| mean | 0.4 | 34.966 | 34.969 | 34.823 | 35.187 | 0.843 | 0.010 | 0.832 | 0.879 | 2.208 |
| mean | 1.0 | 34.966 | 34.968 | 34.823 | 35.186 | 0.843 | 0.010 | 0.832 | 0.879 | 2.208 |
| learned | 0.1 | 34.730 | 35.009 | 34.781 | 35.350 | 0.890 | 0.002 | 0.888 | 0.917 | 2.230 |
| learned | 0.2 | 34.951 | 35.002 | 34.826 | 35.265 | 0.847 | 0.004 | 0.843 | 0.891 | 2.214 |
| learned | 0.4 | 35.014 | 34.983 | 34.835 | 35.204 | 0.837 | 0.006 | 0.831 | 0.882 | 2.208 |
| learned | 1.0 | 35.015 | 34.982 | 34.835 | 35.203 | 0.837 | 0.006 | 0.830 | 0.882 | 2.208 |
| group | 0.1 | 34.688 | 34.994 | 34.764 | 35.338 | 0.892 | 0.004 | 0.888 | 0.918 | 2.234 |
| group | 0.2 | 34.884 | 34.989 | 34.800 | 35.271 | 0.851 | 0.007 | 0.844 | 0.887 | 2.218 |
| group | 0.4 | 34.957 | 34.974 | 34.810 | 35.220 | 0.838 | 0.008 | 0.830 | 0.868 | 2.213 |
| group | 1.0 | 34.957 | 34.973 | 34.810 | 35.218 | 0.838 | 0.008 | 0.830 | 0.869 | 2.214 |

**配对差（相对 zero，冻结 fp32 delta α=0.4）**：`mean − zero` = odd `+0.563 dB`、intra_half `+0.110`、half `−0.066`、cross_half `−0.330`、E_delta `−0.123`、E_delta_dc `−0.016`、E_delta_ac `−0.107`、E_delta_normal `−0.156`、half_normal_deg `−0.030°`；`learned − zero` = odd `+0.611`；`group − zero` = odd `+0.547`。逐材质 odd 增益（deploy，mean − zero）：stone_paving070 `+1.008`、ground_068 `+0.257`、metal_plates013 `+0.423`。

**冻结 fp32 `balanced` 目标（3 材质均值）**：

| center | α | odd_psnr | half_psnr | intra_half | cross_half | E_delta | E_delta_dc | E_delta_ac | E_delta_normal | half_normal_deg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zero | 任意 | 34.431 | 35.067 | 34.742 | 35.554 | 0.977 | 0.029 | 0.948 | 1.034 | 2.208 |
| mean | 0.1 | 34.721 | 35.083 | 34.798 | 35.511 | 0.903 | 0.004 | 0.899 | 0.929 | 2.228 |
| mean | 0.2 | 34.927 | 35.096 | 34.850 | 35.465 | 0.868 | 0.009 | 0.859 | 0.913 | 2.211 |
| mean | 0.4 | 34.988 | 35.092 | 34.866 | 35.430 | 0.861 | 0.013 | 0.848 | 0.902 | 2.203 |
| mean | 1.0 | 34.988 | 35.092 | 34.866 | 35.430 | 0.861 | 0.013 | 0.848 | 0.902 | 2.203 |
| learned | 0.1 | 34.833 | 35.166 | 34.885 | 35.588 | 0.924 | 0.025 | 0.900 | 1.006 | 2.169 |
| learned | 0.2 | 35.045 | 35.183 | 34.935 | 35.555 | 0.885 | 0.028 | 0.857 | 0.990 | 2.153 |
| learned | 0.4 | 35.104 | 35.180 | 34.948 | 35.527 | 0.877 | 0.030 | 0.846 | 0.977 | 2.148 |
| learned | 1.0 | 35.104 | 35.180 | 34.948 | 35.526 | 0.877 | 0.031 | 0.846 | 0.977 | 2.148 |
| group | 0.1 | 34.680 | 35.078 | 34.779 | 35.526 | 0.904 | 0.003 | 0.901 | 0.930 | 2.237 |
| group | 0.2 | 34.869 | 35.089 | 34.819 | 35.494 | 0.867 | 0.005 | 0.862 | 0.911 | 2.224 |
| group | 0.4 | 34.932 | 35.084 | 34.830 | 35.466 | 0.856 | 0.006 | 0.850 | 0.896 | 2.220 |
| group | 1.0 | 34.933 | 35.084 | 34.830 | 35.466 | 0.856 | 0.006 | 0.850 | 0.896 | 2.220 |

**观察**：
- `zero` 中心下 E_delta_dc 已很小（0.026/0.029，仅占总差分能量约 2.7%–3.0%），但绝对量仍比中心化方案高 2.6–5 倍；`mean` 中心将 E_delta_dc 压到 `0.010`（delta）/`0.013`（balanced），`learned`/`group` 为 `0.006`/`0.008`（delta 目标）。说明中心化确实抑制了缩放导致的均值漂移。
- `balanced` 目标下 `learned` 中心的 E_delta_dc 反而较大（0.025–0.031），因为它优化的是 PSNR 而非差分残差：它把中心偏移到更有利于半整数/奇数组 PSNR 的位置，而不强求保留通道均值。对 `mean`（统计均值）中心，DC 误差始终很低。
- `balanced` 目标比 `delta` 在 half/cross 指标上更均衡：`mean` α=0.4 时 half `35.092`（高于 G2 `35.003`）、cross `35.430`（仅比 G2 低 0.070 dB），同时 odd `34.988`（+0.744 dB vs G2）、E_delta `0.861`；`learned` α=0.4 取得最高的 odd `35.104`（+0.860 dB）、half `35.180`，cross `35.527`（甚至略高于 G2），但 E_delta `0.877` 高于 mean。
- `delta` 目标更偏向奇数组：`mean` α=0.4 odd `34.966`、cross `35.187` 比 G2 低 0.313 dB、half 34.969 略低于 G2 0.034 dB；说明用总差分能量最小化会让奇数端点更贴近独立奇数 LOD，但会牺牲跨组（1.5/2.5/3.5/4.5）插值位置，因为奇数端点被压小后与下一偶数端点的中点偏低。

![E_delta DC/AC](figures/fig1_edelta_dc_ac.png)
![PSNR vs alpha delta](figures/fig3_psnr_vs_alpha_delta.png)
![PSNR vs alpha balanced](figures/fig3_psnr_vs_alpha_balanced.png)

### 3.3 Scale 分布与 α 边界饱和

**冻结 delta，α=0.4 时逐通道 Scale（3 材质均值）**：

| center | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | min_scale | u≥0.999 通道数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zero | 0.967 | 0.929 | 0.958 | 1.000 | 1.000 | 1.000 | 0.994 | 1.000 | 0.911 | 0 |
| mean | 0.695 | 0.822 | 0.783 | 0.802 | 0.858 | 0.881 | 0.943 | 0.871 | 0.695 | 0.33/8 |
| learned | 0.689 | 0.819 | 0.774 | 0.800 | 0.855 | 0.877 | 0.940 | 0.865 | 0.689 | 0.33/8 |
| group | 0.690 | 0.813 | 0.771 | 0.754 | 0.901 | 0.898 | 0.961 | 0.960 | 0.688 | 0.33/8 |

**冻结 balanced，α=0.4 时逐通道 Scale（3 材质均值）**：

| center | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | min_scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zero | 0.963 | 0.945 | 0.967 | 0.981 | 0.998 | 1.000 | 1.000 | 0.999 | 0.921 |
| mean | 0.778 | 0.856 | 0.790 | 0.805 | 0.889 | 0.920 | 0.997 | 1.000 | 0.749 |
| learned | 0.772 | 0.852 | 0.785 | 0.824 | 0.886 | 0.934 | 0.998 | 1.000 | 0.744 |
| group | 0.790 | 0.854 | 0.793 | 0.800 | 0.951 | 0.970 | 0.999 | 1.000 | 0.752 |

- **细层衰减强于粗层**：delta 目标下 mean/learned 的 s0–s3 平均约 `0.77–0.80`，而 s4–s7 约 `0.87–0.94`；group 的 s0–s3（0.69–0.81）与 s4–s7（0.90–0.96）分离更明显。说明奇数 LOD 的对比度主要来自细层分支（G_{2k}），粗层分支（G_{2k+1}）需要较少衰减。
- **α 边界饱和**：冻结 delta 下，α=0.1 时有 4.67/8 个通道 `u≥0.999`（达到 s=0.9 下界），α=0.2 时有 2.00/8 个，α=0.4 时有 0.33/8 个；zero 中心恒为 0。这表示对部分通道最优增益仍在 α 允许下界之外（即需要 s < 0.6，如 stone_paving070 在 α=0.4/1.0 的 min_scale 分别为 0.600/0.572），但 α 从 0.4 放宽到 1.0 的额外画质收益已非常小（mean odd 34.966 vs 34.966）。
- 逐材质 min_scale（冻结 delta）：stone_paving070 为 `0.900/0.800/0.600/0.572`（α=0.1/0.2/0.4/1.0），ground_068 为 `0.900/0.800/0.772/0.772`，metal_plates013 为 `0.900/0.800/0.712/0.712`；zero 为 `0.921/0.910/0.903`（与 α 无关）。

![Scale values](figures/fig2_scale_values_min.png)

### 3.4 精度与量化对照

**冻结 delta α=0.4，deploy（FP16 W/b + u8 调制）与 fp32 均值差异**：所有中心下 odd_psnr 差 ≤0.002 dB（如 mean：fp32 `34.966` vs deploy `34.967`），E_delta 差 ≤0.001。全部 144 个冻结/联合调制案例中：
- `fp32 → u8`（FP32 W/b，量化调制）：odd_psnr 最大绝对变化 `0.0096 dB`（frozen）/`0.0097 dB`（joint）；
- `fp32 → deploy`（FP16 W/b + 量化调制）：最大绝对变化 `0.0100 dB`（frozen）/`0.0092 dB`（joint）；lod0 最大绝对变化 `0.0005 dB`；E_delta 最大绝对变化 `0.0016`；
- `direct_u8` 相对 `u8`（隔离归一化的收益）：各中心平均差 ≤`0.002 dB`，逐案例最大绝对差 ≤`0.010 dB`；`zero/deploy`（8 B）相对 `zero/scale16`（16 B）平均差 ≤`0.01 dB`。

结论：8-bit 归一化 u + 8-bit 中心与 FP16 权重已几乎无损，量化/精度不会掩盖中心化带来的收益。

![Quantization](figures/fig5_quantization.png)

### 3.5 相同 16 B 预算对比：zero/scale16 vs mean/deploy

两者均为 FP16 W/b，且调制载荷同为 16 B（256² 3 材质平均总字节均为 `40,280 B`；9 通道材质 `40,274 B`），差异只在“16 B 怎么花”：zero 用 8 个 FP16 直接增益；mean 用 8 B u8 归一化 u + 8 B u8 中心。配对差（`mean/deploy − zero/scale16`，正值表示 mean 更好）：

| 设置 | α | d_lod0 | d_odd | d_half | d_intra_half | d_cross_half | d_E_delta | d_E_delta_dc | d_E_delta_ac | d_E_delta_normal | d_half_normal_deg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| frozen delta | 0.1 | 0.000 | +0.306 | −0.036 | +0.061 | −0.181 | −0.074 | −0.023 | −0.051 | −0.117 | −0.008 |
| frozen delta | 0.2 | 0.000 | +0.506 | −0.052 | +0.100 | −0.280 | −0.114 | −0.018 | −0.095 | −0.144 | −0.024 |
| **frozen delta** | **0.4** | **0.000** | **+0.563** | **−0.066** | **+0.110** | **−0.330** | **−0.123** | **−0.016** | **−0.107** | **−0.156** | **−0.030** |
| frozen delta | 1.0 | 0.000 | +0.564 | −0.066 | +0.110 | −0.329 | −0.123 | −0.016 | −0.107 | −0.156 | −0.029 |
| frozen balanced | 0.1 | 0.000 | +0.288 | +0.016 | +0.055 | −0.044 | −0.074 | −0.025 | −0.049 | −0.104 | +0.021 |
| frozen balanced | 0.2 | 0.000 | +0.494 | +0.028 | +0.107 | −0.090 | −0.109 | −0.020 | −0.089 | −0.121 | +0.003 |
| **frozen balanced** | **0.4** | **0.000** | **+0.555** | **+0.025** | **+0.124** | **−0.124** | **−0.116** | **−0.016** | **−0.100** | **−0.131** | **−0.004** |
| frozen balanced | 1.0 | 0.000 | +0.554 | +0.025 | +0.124 | −0.123 | −0.116 | −0.017 | −0.099 | −0.132 | −0.004 |
| joint L3 | 0.1 | +0.064 | +0.237 | +0.052 | +0.108 | −0.034 | −0.073 | −0.007 | −0.066 | −0.076 | −0.032 |
| joint L3 | 0.2 | +0.087 | +0.250 | +0.001 | +0.100 | −0.147 | −0.100 | −0.004 | −0.096 | −0.112 | −0.006 |
| joint L3 | 0.4 | +0.087 | +0.193 | −0.046 | +0.060 | −0.205 | −0.097 | −0.002 | −0.095 | −0.124 | +0.003 |
| joint L3 | 1.0 | +0.075 | +0.126 | −0.082 | +0.020 | −0.236 | −0.097 | −0.000 | −0.097 | −0.123 | +0.014 |

全部案例总体均值（frozen，跨目标/α）：odd `+0.479`、half `−0.016`、intra_half `+0.099`、cross_half `−0.188`、E_delta `−0.106`、E_delta_dc `−0.019`、E_delta_ac `−0.087`、E_delta_normal `−0.132`、half_normal_deg `−0.009°`；joint 总体均值：lod0 `+0.078`、odd `+0.201`、half `−0.019`、intra_half `+0.072`、cross_half `−0.155`、E_delta `−0.092`、E_delta_dc `−0.004`、E_delta_ac `−0.089`、E_delta_normal `−0.109`、half_normal_deg `−0.005°`。

要点：
- 同 16 B 预算下，`mean` 中心在 **奇数 LOD（odd）** 与 **组内半整数（intra_half，LOD 0.5/2.5/4.5）** 上稳定优于 zero/scale16，并把 E_delta / E_delta_normal / half_normal_deg 全面压低；代价是 **跨组半整数（cross_half，LOD 1.5/3.5）** 下降。`delta` 目标下 cross 损失较大（−0.330 dB），`balanced` 目标显著缓和（−0.124 dB）且 half 转正（+0.025），odd 几乎不变（+0.555 vs +0.563）。
- `learned/deploy` 同为 16 B，也呈现同等或略优的奇数组增益（balanced α=0.4 达最高 odd）。
- `zero/deploy`（8 B）与 `zero/scale16`（16 B）几乎完全相同：多花 8 B 改用 FP16 增益并不能替代中心化。

![16B budget](figures/fig4_budget16b_comparison.png)

### 3.6 逐材质结果（冻结 deploy，delta，α=0.4）

| material | center | odd | half | intra_half | cross_half | E_delta | E_delta_dc | E_delta_normal | half_normal_deg | min_scale | total_bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stone_paving070 | zero | 33.830 | 34.913 | 34.678 | 35.265 | 0.972 | 0.033 | 0.971 | 2.817 | 0.921 | 40,266 |
| stone_paving070 | mean | 34.838 | 34.997 | 34.918 | 35.115 | 0.785 | 0.011 | 0.776 | 2.717 | 0.600 | 40,274 |
| stone_paving070 | learned | 34.870 | 35.007 | 34.930 | 35.124 | 0.782 | 0.008 | 0.776 | 2.711 | 0.600 | 40,274 |
| stone_paving070 | group | 34.825 | 35.013 | 34.891 | 35.196 | 0.774 | 0.006 | 0.757 | 2.734 | 0.600 | 40,298 |
| ground_068 | zero | 35.839 | 35.658 | 35.148 | 36.424 | 0.970 | 0.014 | 1.028 | 2.141 | 0.903 | 40,266 |
| ground_068 | mean | 36.096 | 35.501 | 35.176 | 35.989 | 0.910 | 0.003 | 0.894 | 2.128 | 0.772 | 40,274 |
| ground_068 | learned | 36.120 | 35.511 | 35.185 | 36.000 | 0.908 | 0.001 | 0.894 | 2.129 | 0.772 | 40,274 |
| ground_068 | group | 36.070 | 35.504 | 35.166 | 36.012 | 0.907 | 0.001 | 0.886 | 2.130 | 0.773 | 40,298 |
| metal_plates013 | zero | 33.544 | 34.535 | 34.316 | 34.864 | 0.954 | 0.032 | 1.106 | 1.754 | 0.910 | 40,284 |
| metal_plates013 | mean | 33.967 | 34.410 | 34.376 | 34.460 | 0.834 | 0.017 | 0.966 | 1.779 | 0.712 | 40,292 |
| metal_plates013 | learned | 34.053 | 34.429 | 34.392 | 34.485 | 0.820 | 0.010 | 0.977 | 1.777 | 0.696 | 40,292 |
| metal_plates013 | group | 33.960 | 34.401 | 34.369 | 34.449 | 0.834 | 0.016 | 0.962 | 1.775 | 0.692 | 40,316 |

- **逐材质收益不均**：stone_paving070 收益最大（odd +1.01–1.04 dB，E_delta 0.97→0.77–0.79），ground_068 收益较小（odd +0.23–0.28 dB），metal_plates013 居中（odd +0.42–0.51 dB，learned 最高 34.053）。三个材质上 E_delta / E_delta_normal / E_delta_dc 均较 zero 下降。
- 跨组 `cross_half` 在全部材质上都低于 zero：stone −0.07 至 −0.15 dB、ground −0.41 至 −0.44 dB、metal −0.38 至 −0.42 dB；`half` 也多在 −0.15 dB 左右（ground 最明显）。这与 delta 目标直接最小化总差分残差的特性一致：它不保留跨组中点。
- `balanced` 目标逐材质（deploy α=0.4）：stone mean odd `34.913`（vs zero 33.866，+1.047）、learned `35.057`（+1.191）；ground mean `36.091`、learned `36.220`；metal mean `33.954`、learned `34.031`。cross_half 损失收窄到 −0.1 dB 量级（stone mean 35.255 vs zero 35.280）。

![Per material](figures/fig7_per_material.png)

---

## 4. 联合训练阶段结果（L3，λΔ=0.5，ASTC 6×6）

输出：[joint_results.csv](joint_results.csv)。每个案例从相同种子独立训练（1500 步 training budget + 1 轮联合选块 + 2 次 250 步 decoder-only 重拟合），所有指标为 `deploy`（FP16 W/b + u8 调制）均值。

### 4.1 总览（3 材质均值）

| center | α | lod0 | odd | half | intra_half | cross_half | E_delta | E_delta_dc | E_delta_ac | E_delta_normal | half_normal_deg | min_scale | total_bytes | bpp | vs_g2_odd | vs_g2_edelta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G2 | 0.0 | 31.043 | 35.051 | 35.189 | 35.028 | 35.429 | 1.000 | 0.002 | 0.998 | 1.000 | 2.132 | 1.000 | 40,264 | 4.915 | 0.000 | 0.000 |
| zero | 0.1 | 31.064 | 34.972 | 35.141 | 34.983 | 35.377 | 0.974 | 0.010 | 0.963 | 1.005 | 2.147 | 0.930 | 40,272 | 4.916 | −0.079 | −0.026 |
| zero | 0.2 | 31.058 | 34.994 | 35.146 | 34.978 | 35.400 | 0.973 | 0.011 | 0.961 | 1.008 | 2.134 | 0.920 | 40,272 | 4.916 | −0.057 | −0.027 |
| zero | 0.4 | 31.048 | 35.031 | 35.164 | 35.006 | 35.401 | 0.971 | 0.011 | 0.960 | 1.009 | 2.128 | 0.915 | 40,272 | 4.916 | −0.020 | −0.029 |
| zero | 1.0 | 31.063 | 35.050 | 35.155 | 35.015 | 35.365 | 0.969 | 0.011 | 0.958 | 1.009 | 2.129 | 0.909 | 40,272 | 4.916 | −0.001 | −0.031 |
| mean | 0.1 | 31.129 | 35.208 | 35.192 | 35.091 | 35.344 | 0.901 | 0.003 | 0.898 | 0.930 | 2.115 | 0.900 | 40,280 | 4.917 | +0.157 | −0.099 |
| mean | 0.2 | 31.145 | 35.244 | 35.147 | 35.078 | 35.252 | 0.872 | 0.007 | 0.865 | 0.895 | 2.128 | 0.806 | 40,280 | 4.917 | +0.193 | −0.128 |
| mean | 0.4 | 31.135 | 35.225 | 35.118 | 35.066 | 35.196 | 0.874 | 0.009 | 0.865 | 0.885 | 2.131 | 0.750 | 40,280 | 4.917 | +0.174 | −0.126 |
| mean | 1.0 | 31.138 | 35.176 | 35.072 | 35.035 | 35.129 | 0.872 | 0.011 | 0.861 | 0.886 | 2.143 | 0.730 | 40,280 | 4.917 | +0.125 | −0.128 |
| learned | 0.1 | 31.142 | 35.162 | 35.163 | 35.044 | 35.341 | 0.900 | 0.003 | 0.898 | 0.934 | 2.119 | 0.900 | 40,280 | 4.917 | +0.111 | −0.100 |
| learned | 0.2 | 31.142 | 35.229 | 35.108 | 35.026 | 35.230 | 0.872 | 0.007 | 0.866 | 0.903 | 2.115 | 0.816 | 40,280 | 4.917 | +0.178 | −0.128 |
| learned | 0.4 | 31.144 | 35.246 | 35.136 | 35.071 | 35.234 | 0.871 | 0.008 | 0.863 | 0.891 | 2.131 | 0.762 | 40,280 | 4.917 | +0.195 | −0.129 |
| learned | 1.0 | 31.159 | 35.263 | 35.147 | 35.116 | 35.193 | 0.870 | 0.008 | 0.862 | 0.883 | 2.134 | 0.741 | 40,280 | 4.917 | +0.212 | −0.130 |
| group | 0.1 | 31.105 | 35.140 | 35.159 | 35.040 | 35.336 | 0.901 | 0.004 | 0.898 | 0.930 | 2.135 | 0.900 | 40,304 | 4.920 | +0.089 | −0.099 |
| group | 0.2 | 31.137 | 35.136 | 35.087 | 35.009 | 35.205 | 0.866 | 0.006 | 0.861 | 0.891 | 2.132 | 0.800 | 40,304 | 4.920 | +0.085 | −0.134 |
| group | 0.4 | 31.133 | 35.213 | 35.052 | 34.971 | 35.173 | 0.817 | 0.006 | 0.812 | 0.885 | 2.167 | 0.600 | 40,304 | 4.920 | +0.162 | −0.183 |
| group | 1.0 | 31.100 | 35.234 | 34.988 | 34.847 | 35.199 | 0.757 | 0.005 | 0.752 | 0.892 | 2.147 | 0.287 | 40,304 | 4.920 | +0.183 | −0.243 |

### 4.2 观察与对照

- **G2 对照差异**：联合阶段 G2 是 L3 训练的从零模型（LOD0 `31.043`、odd `35.051`、half `35.189`），而冻结 G2 是 EXP-009 Task 2 的 L0 训练 V4 骨干（LOD0 `31.995`、odd `34.244`、half `35.003`）。前者 LOD0 更低但 odd/连续更好，这是 L3 目标本身的权衡，因此“vs_g2”应按同阶段配对理解，不能跨阶段直接比较绝对 PSNR。
- **联合阶段 center 收益**：α=0.4 时 `mean` odd `+0.174`、E_delta `−0.126`、lod0 `+0.092`、half `−0.071`、cross `−0.233`；`learned` odd `+0.195`、E_delta `−0.129`、lod0 `+0.101`、half `−0.053`、cross `−0.195`；`group` odd `+0.162`、E_delta `−0.183`、lod0 `+0.090`、half `−0.137`、cross `−0.256`。三者在联合阶段都带来正向 odd 与 E_delta 改善；`mean` 在 half/cross 上代价较小。`zero` α=0.4 为 odd `−0.020`、E_delta `−0.029`。
- **联合阶段 Scale 行为**：`zero` 的 min_scale 仍停在 `0.909–0.930`；`mean` 为 `0.900/0.806/0.750/0.730`，`learned` 为 `0.900/0.816/0.762/0.741`，`group` 为 `0.900/0.800/0.600/0.287`（stone_paving070 在 α=1.0 时 s0≈0.055）。联合阶段 `mean/learned` 没有像冻结阶段那样大面积贴到 α 下界（α=0.4 时 0 个通道 u≥0.999；冻结时 0.33/8 个），说明联合训练同时调整网格与解码器，使最优 scale 与固定骨干时不同；`group` 则更自由、在 stone 上出现极端衰减并换来更低的 E_delta（0.662）但 half PSNR 下降约 0.44 dB。
- **与冻结阶段对比**：冻结阶段相对于自身 G2 的 odd 增益更大（mean α=0.4：+0.563 vs deploy zero；相对 G2 +0.722），联合阶段相对自己 G2 的 odd 增益为 +0.174。原因是联合阶段 G2 也经过 L3 训练与 ASTC 优化，骨干本身已提高 odd；中心化在联合训练中仍是净正收益（odd/lod0/E_delta）。
- **best joint 配置**：按 odd_psnr 看 `learned` α=1.0（`35.263`，+0.212 vs G2，E_delta `0.870`，min_scale `0.741`，half `35.147`、cross `35.193`）；按 E_delta 看 `group` α=1.0（`0.757`，min_scale `0.287`，但 half `−0.201`、cross `−0.230`）。`mean` α=0.2 是较均衡选择（odd +0.193、half −0.042、cross −0.177、lod0 +0.102、E_delta −0.128）。

![Joint results](figures/fig6_joint_results.png)
![Frozen vs joint](figures/fig8_frozen_vs_joint.png)

### 4.3 逐材质（联合 deploy α=0.4）

| material | center | lod0 | odd | half | intra_half | cross_half | E_delta | E_delta_dc | E_delta_normal | min_scale | vs_g2_odd | vs_g2_edelta |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stone_paving070 | G2 | 30.062 | 35.263 | 35.460 | 35.386 | 35.570 | 1.000 | 0.004 | 1.000 | 1.000 | 0.000 | 0.000 |
| stone_paving070 | zero | 30.034 | 35.284 | 35.428 | 35.349 | 35.547 | 0.980 | 0.016 | 0.989 | 0.915 | +0.021 | −0.020 |
| stone_paving070 | mean | 30.197 | 35.429 | 35.339 | 35.363 | 35.304 | 0.836 | 0.008 | 0.801 | 0.699 | +0.166 | −0.164 |
| stone_paving070 | learned | 30.204 | 35.426 | 35.299 | 35.299 | 35.299 | 0.835 | 0.008 | 0.805 | 0.692 | +0.164 | −0.165 |
| stone_paving070 | group | 30.175 | 35.448 | 35.206 | 35.189 | 35.232 | 0.765 | 0.004 | 0.774 | 0.600 | +0.185 | −0.235 |
| ground_068 | G2 | 30.893 | 35.623 | 35.639 | 35.344 | 36.082 | 1.000 | 0.002 | 1.000 | 1.000 | 0.000 | 0.000 |
| ground_068 | zero | 30.887 | 35.534 | 35.551 | 35.266 | 35.977 | 0.959 | 0.007 | 1.014 | 0.880 | −0.089 | −0.041 |
| ground_068 | mean | 30.918 | 35.689 | 35.534 | 35.335 | 35.833 | 0.899 | 0.005 | 0.911 | 0.776 | +0.065 | −0.101 |
| ground_068 | learned | 30.908 | 35.733 | 35.581 | 35.369 | 35.899 | 0.894 | 0.005 | 0.917 | 0.800 | +0.110 | −0.106 |
| ground_068 | group | 30.880 | 35.783 | 35.562 | 35.340 | 35.896 | 0.857 | 0.001 | 0.894 | 0.601 | +0.160 | −0.143 |
| metal_plates013 | G2 | 32.174 | 34.268 | 34.467 | 34.355 | 34.634 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| metal_plates013 | zero | 32.223 | 34.275 | 34.515 | 34.404 | 34.680 | 0.976 | 0.012 | 1.025 | 0.950 | +0.007 | −0.024 |
| metal_plates013 | mean | 32.289 | 34.557 | 34.481 | 34.501 | 34.452 | 0.887 | 0.015 | 0.945 | 0.775 | +0.290 | −0.113 |
| metal_plates013 | learned | 32.319 | 34.579 | 34.529 | 34.545 | 34.505 | 0.883 | 0.011 | 0.951 | 0.794 | +0.312 | −0.117 |
| metal_plates013 | group | 32.344 | 34.410 | 34.387 | 34.384 | 34.390 | 0.828 | 0.011 | 0.987 | 0.600 | +0.142 | −0.172 |

- metal_plates013 在联合阶段对 mean/learned 的 odd 提升最大（+0.29/+0.31 dB），stone_paving070 次之（+0.17 dB），ground_068 最小（+0.07–0.16 dB）；`group` 在 ground_068 上 odd 最高（+0.160 dB），在 metal_plates013 上最低（+0.142 dB）。
- 联合阶段 `group` 的 E_delta 最优（mean over materials 0.817 at α=0.4，α=1.0 0.757），因为逐组中心更贴合各组的均值结构；代价是参数载荷多 24 B（3 组 × 8 B 中心）与更低的 half/cross 分数。

---

## 5. 重点问题结论

### 5.1 中心化是否缓解 DC 偏移？

**是，但需要区分直接 DC 项与总残差**：
- 冻结 delta fp32 α=0.4（3 材质均值）：`E_delta_dc` 由 zero 的 `0.026` 降至 mean 的 `0.010`、learned 的 `0.006`、group 的 `0.008`；`E_delta_ac` 同时由 `0.939` 降至 `0.832/0.831/0.830`；总 `E_delta` 由 `0.965` 降至 `0.843/0.837/0.838`。
- 从占比看，zero 的 DC 仅占自身 E_delta 的 2.7%，因此 **DC 项的绝对下降（−0.016）小于 AC 项的下降（−0.107）**；但中心化的关键机制在于：去掉中心后，缩放不再移动通道均值，优化器可以继续压低 `s` 而不付出 DC 代价——于是 Scale 从“锁在 0.91 附近”变为“下探到 0.60–0.70”，这反过来又带来 AC 残差下降和 odd PSNR 提升（+0.56 dB）。
- `balanced` 目标下 `mean` 中心仍保持低 DC（0.013），而 `learned` 中心 DC 略高（0.030），说明 learned 中心在 PSNR 目标下会偏离“保持均值”，不是专门的去 DC 策略；`delta` 目标下 learned 的 DC 最低（0.006）。
- 联合阶段同样成立：frozen 与 joint 的 zero 中心 DC 都相对更高（0.026/0.010+），mean/learned/group 的 DC 更低；joint `mean` α=0.4 的 `E_delta_dc=0.009` vs `zero` 0.011 / `G2` 0.002（joint zero 因骨干/训练不同已与 frozen 不同）。

### 5.2 Scale 是否摆脱接近 1 的限制？

**是——零中心是主要障碍，中心化后 Scale 摆脱了“接近 1”的束缚**：
- 固定骨干（冻结）下，zero 中心的 8 通道 Scale 在 α=0.1/0.2/0.4/1.0 下完全一致（mean 上 s=[0.967, 0.929, 0.958, 1.0, 1.0, 1.0, 0.994, 1.0]，min_scale 平均 0.911），说明即使 α 放宽到 1.0，零中心的最优解也不往下降。
- `mean/learned/group` 中心下 min_scale 随 α 下探：α=0.4 时 `0.695/0.689/0.688`（逐材质最低 stone `0.600`），α=1.0 时 `0.686/0.678/0.671`（stone 0.572/0.567/0.549）；且冻结 delta α=0.1 时有 4.67/8 通道、α=0.2 时有 2.00/8 通道触及 α 下界，说明允许更小 scale 仍有边际需求，只是 α 从 0.4 继续放宽的 PSNR 收益已经饱和（mean odd 34.966 不变）。
- 联合阶段（L3 从零训练）同样脱离接近 1：`mean` min_scale 0.75（α=0.4）/0.73（α=1.0），`learned` 0.76/0.74，`group` 0.60/0.287（stone 在 α=1.0 时低至 0.055）；zero 仍为 0.909–0.930。联合阶段没有像冻结阶段那样大面积贴 α 下界（α=0.4 0 个饱和通道），说明网格与解码器共同适应后，最优 scale 更温和。
- 逐通道结构上，衰减集中在更细的 4 维分支（s0–s3，约 0.70–0.82 at α=0.4），粗分支（s4–s7）衰减较弱（约 0.86–0.94）；`group` 的分组独立中心使细分支更低（0.69–0.81）。

### 5.3 相同 16 B 参数预算下的画质收益

**结论：在相同 16 B 调制预算（zero/scale16 vs mean/deploy，二者 W/b 均为 FP16、总字节相同）下，中心化带来显著且稳定的 odd/组内/尺度响应收益**：
- 冻结 delta α=0.4：odd `+0.563 dB`、intra_half `+0.110 dB`、E_delta `−0.123`（0.965→0.843）、E_delta_normal `−0.156`、half_normal_deg `−0.030°`、E_delta_dc `−0.016`；代价是 half `−0.066 dB` 与 cross_half `−0.330 dB`。逐材质 odd：stone `+1.008`、ground `+0.257`、metal `+0.423 dB`。
- 冻结 balanced α=0.4：odd `+0.555`、half `+0.025`、intra_half `+0.124`、cross_half `−0.124`、E_delta `−0.116`、E_delta_normal `−0.131`——与 delta 相比 odd 几乎相同，但 half 转正、cross 损失缩小 62%。**平衡目标下整体连续 LOD 质量仍是净正收益**。
- 联合阶段 α=0.2（mean/deploy vs zero/scale16）：odd `+0.250`、half `+0.001`、intra_half `+0.100`、cross_half `−0.147`、E_delta `−0.100`、lod0 `+0.087`；α=0.4：odd `+0.193`、E_delta `−0.097`、lod0 `+0.087`。
- 与 `learned/deploy`（同为 16 B）相比，`mean` 差异很小（冻结 delta α=0.4 odd：learned 相对 zero 为 +0.611 vs mean +0.563），但 learned 在 balanced 下略高 odd（35.104 vs 34.988）而 E_delta 略差（0.877 vs 0.861）；`learned` 中心还引入 8 个需拟合的中心参数，`mean` 中心无需拟合、统计确定，工程上更简单。
- `group/deploy` 需 32 B（多 24 B），在冻结/联合阶段 E_delta 最低、partial odd 相当，但总载荷更高且 half/cross 更差。16 B 预算内 `mean/deploy` 是最佳的简单方案。

**实践建议（基于本轮证据）**：优先采用 `mean` 中心（无需学习的统计中心）+ `deploy` 编码（8-bit u + 8-bit 中心，16 B）+ `balanced` 目标（或联合训练时 L3 λΔ=0.5 配 α=0.2–0.4）。若要极致 E_delta 可考虑 `group` 中心（付出 32 B 与 half/cross 损失）；`learned` 中心的边际收益很小。

---

## 6. 拟合收敛与数据质量

- 冻结拟合（L-BFGS-B，`maxiter=150`）：3 材质 × 2 目标 × 4 中心 × 4 α = 96 次（zero 也走同一拟合流程；zero 在各 α 下收敛到相同解）。`fit_ok=False` 共 2 例：
  - `stone_paving070`，delta，learned，α=0.4：`STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT`，`fit_steps=150`，`fit_cost=0.778953`；
  - `metal_plates013`，delta，learned，α=0.1：同状态，`fit_cost=0.875357`。
  - `summary.csv` 中 `fit_warnings` 已记录这 2 例（各影响 4 个 precision 分组，每组 3 次运行中 1 次警告）；对应均值包含未收敛拟合。其余 94 次 `fit_ok=True`；`fit_status` 保留在 `results.csv`。
- 其余备注：`edelta_metalness` 列对 stone_paving070/ground_068 为空（这两个材质无 metalness 属性，分母能量接近 0 按要求留空；416 行为 NaN），仅 metal_plates013 有值。
- 高精度复现：`result.json` 保存输入指纹、参数（`scale_values`、`u`、`center`）、阶段记录（joint 的 `pre_astc/standard_astc/refit_0/blocks_1/refit_1` 及换块数）与逐 precision 指标；`modulation.bin` 为 8 个 `round(255u)` + 中心码；joint 另存 `model.pt`。所有运行文件在 `runs/exp010_csca8/`（Git 忽略）。

---

## 7. 局限与未验证项

- 仅 3 材质 × 1 seed × 256²；缺少多 seed 置信区间、材质胜率统计与 512²/1024² 扩展，不能把本轮数值外推为最终结论。
- 冻结阶段基于 EXP-009 Task 2 的 6×6、单轮联合选块检查点（原始文件名不含块规格）；联合阶段每案例独立从零训练（1500 步 + 1 轮联合选块 + 2×250 步重拟合），不同阶段 G2 对照骨干不同，跨阶段比较需注意。
- 16 B 预算指“调制字节”，不含 W/b；同精度下两个对比方案 W/b 相同（FP16 162/180 B）。256² 下 bpp 差异主要在调制字节（40,272 / 40,280 / 40,304 B）；`bpp` 未计容器头、布局对齐与实验规格；纹理净载荷固定 `40,096 B`。
- 未测量原生 GPU 耗时/显存/占用、Texture Cache 命中、Warp 分支发散；alpha=1.0 与 alpha=0.4 的差异小说明可能 α 范围可以更紧，但本轮未做更细 α 网格。
- 未测试噪声/遮挡、真实渲染着色与各向异性渲染；未做与 EXP-009 Task 5 联合 ASTC 选块的直接同预算对照（本轮 alt_rounds=1 为计划固定）。
- `balanced` 目标下 `learned` 的 DC 偏高（0.030）提示“学习中心未按 DC 约束”；这是目标函数差异，不是实现错误（`edelta_dc + edelta_ac = edelta` 恒等式已在单元测试校验）。

---

## 8. 交付物与复现

运行环境与命令（从 `ntc_lab` 目录）：

```powershell
# 单元测试（EXP-010 + EXP-009 回归）
.venv\Scripts\python.exe -m pytest -q tests/test_exp010.py tests/test_exp009.py

# 冒烟（32² 合成材质、短训练、真实 ASTC，写入 runs/exp010_csca8/smoke）
.venv\Scripts\python.exe -m ntc_lab.cli exp010 --phase both --smoke --device cpu

# 完整实验（3 材质、256²、seed 0、4 中心 × 4 α，冻结 + 联合共 150 案例；复用 EXP-009 检查点）
.venv\Scripts\python.exe -m ntc_lab.cli exp010 --phase both --device cuda --require-checkpoints

# 由 runs 结果重新生成报告 CSV 与图表
.venv\Scripts\python.exe -m ntc_lab.exp010_report
```

交付物清单：
- 报告与计划：`REPORT.md`、`EXPERIMENT_PLAN.md`
- 原始 CSV：`results.csv`（624 行）、`summary.csv`、`frozen_results.csv`、`joint_results.csv`
- 派生 CSV：`center_effect_table.csv`、`budget16b_comparison.csv`、`budget_pairs_per_case.csv`、`quantization_comparison.csv`、`quantization_pairs_per_case.csv`、`scale_summary.csv`
- 图表：`figures/fig1_edelta_dc_ac.png`、`fig2_scale_values_min.png`、`fig3_psnr_vs_alpha_delta.png`、`fig3_psnr_vs_alpha_balanced.png`、`fig4_budget16b_comparison.png`、`fig5_quantization.png`、`fig6_joint_results.png`、`fig7_per_material.png`、`fig8_frozen_vs_joint.png`
- 运行产物（Git 忽略）：`runs/exp010_csca8/{material}_256_s0/{frozen,joint}/{objective}_{center}_{alpha}/{result.json,modulation.bin,model.pt}`、`runs/exp010_run.log`
- 复现脚本：`src/ntc_lab/exp010_report.py`

**未完成/未验证（明确标注）**：多 seed 与 512²/1024² 完整重现、原生 GPU 耗时与显存实测、与 EXP-009 Task 5 同预算联合 ASTC Block 网格（8×5/8×6/8×8）交叉对照、更细 α 网格与 α=1 以上的增益范围。
