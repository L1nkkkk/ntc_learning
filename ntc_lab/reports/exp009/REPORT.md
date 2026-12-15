# EXP-009：FNTC-G2-SCA 分组 Mip 共享与跨组通道衰减实验研究报告

**FNTC-G2-SCA: Grouped Mip Sharing with Shared Channel Attenuation**

- 项目仓库：[L1nkkkk/ntc_learning](https://github.com/L1nkkkk/ntc_learning)
- 实验配置：[exp009_sca.yaml](../../configs/exp009_sca.yaml)
- 实验计划：[EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)
- 核心代码：[exp009_infra.py](../../src/ntc_lab/exp009_infra.py)、[exp009_eval.py](../../src/ntc_lab/exp009_eval.py)、[exp009_engine.py](../../src/ntc_lab/exp009_engine.py)、[exp009_tasks0_1.py](../../src/ntc_lab/exp009_tasks0_1.py)、[exp009_task1.py](../../src/ntc_lab/exp009_task1.py)、[exp009_tasks2_3.py](../../src/ntc_lab/exp009_tasks2_3.py)、[exp009_task4.py](../../src/ntc_lab/exp009_task4.py)、[exp009_task5.py](../../src/ntc_lab/exp009_task5.py)、[exp009_benchmark.py](../../src/ntc_lab/exp009_benchmark.py)、[exp009_task7.py](../../src/ntc_lab/exp009_task7.py)、[exp009_plots.py](../../src/ntc_lab/exp009_plots.py)、[exp009.py](../../src/ntc_lab/exp009.py)
- 单元测试：[test_exp009.py](../../tests/test_exp009.py)（6/6 通过）
- Shader 参考：[fntc_g2_sca.hlsl](shader_reference/fntc_g2_sca.hlsl)、[fntc_g2_sca.glsl](shader_reference/fntc_g2_sca.glsl)、[WebGL2 移动端基准](shader_reference/g2_sca_benchmark_webgl2.html)
- 部署参数：[deploy/](deploy/)、ASTC 二进制：[astc_binaries/](astc_binaries/)
- 对比可视化：[compare_stone_paving070_dynamic.png](visualizations/compare_stone_paving070_dynamic.png)、[dynamic_compare_stone_paving070.gif](visualizations/dynamic_compare_stone_paving070.gif)

> 边界声明：全部训练、评估与 PyTorch CUDA 基准均在本地 NVIDIA GeForce RTX 5060 上完成。该桌面 GPU 无原生硬件 ASTC TMU（textureCompressionASTC_LDR=false），因此本报告中的耗时均为“PyTorch CUDA 未压缩 FP32 特征网格 + Decoder”参考测量，不代表移动 GPU 原生 ASTC 硬件采样耗时；原生 ASTC 硬件测试标记为未验证。本报告严格区分实际测量、数学推导、理论复杂度与未验证假设。

---

## 0. 执行摘要

1. **评价协议与数学实现通过全部硬校验**：G2 Original 在组内相邻 LOD 的尺度响应误差 `E_delta = 1.000000`，误差分解恒等式残差 `2.0e-8`，连续 LOD 端点线性等价最大绝对误差 `5.6e-9`，V4 强制 `scale=1` 退化为原始 G2 的最大误差 `0.0`。V4_G2_SCA8 在 512² 9 通道 6×6 下 `89` 个 FP16 参数（`178 B`），完整载荷 `158,610 B`（`4.8404 bpp`），相对 EXP-008 `B0` 节省 `20.17%`；V5 为 `340 B`、`158,772 B`。
2. **PCA 证实跨尺度残差高度低维，但存在明显属性差异**：全 9 材质 512² 联合 PCA 中，前 4 维平均解释 `94.51%`、前 8 维 `99.73%`，DC Bias 可直接解释比例近似 `0`。`metal_plates013` 的 Normal 残差前 4 维仅解释 `0.15%`，将 Normal 权重提高到 1.5、2、4 后升至 `57.69% / 57.85% / 92.97%`；`wood_098` 的 Normal 残差即使加权也仅 `0.16%`（但其 Normal 残差能量占比仅 `0.2%`）。三个分组的最优 4D 子空间平均余弦相似度 `0.80–0.92`，支持“跨分组共享子空间/衰减规律”的可行性。
3. **本轮受约束共享通道衰减没有学出有效衰减（核心负面结果）**：在 256²、3 个代表材质、seed=0 的统一预算下，V4_G2_SCA8 / V5_G2_SCA8_Bias / V6_G2_PerGroup8 的 0≤s≤1 通道尺度在训练后收敛到上界 `1.0`，调制输出变化 `0.0000`，`E_delta = 1.000`，质量与 V0_G2_Original 基本相同（V4 vs V0 的随机 UV LOD0 均值 `31.995 vs 32.001 dB`）。追加 L1/L2/L3 训练目标仍保持 `scale=1`；V8 放开到 `[0,2]` 学到 `0.915–1.090` 的混合增减，但 `E_delta` 升至 `1.021`、LOD0 降 `0.026 dB`。
4. **逐 LOD Bias 在 G2 Grouped 上没有复现 D1_Bias 的收益**：V1/V5/V7 的随机 UV LOD0 均值较 V0 低约 `0.22 dB`（`31.78 vs 32.00`），`E_delta ≈ 1.002–1.003`；与 EXP-008 固定奇偶角色下 `D1_Bias` 的增益形成对照。
5. **ASTC 块搜索与同预算对照**：256²、2 材质下，G2-SCA8 `8×6`（`3.637 bpp`, `29,794 B`）相对等预算 `Dual 8×8/8×6`（`3.619 bpp`, `29,650 B`）在 LOD0 高 `+0.174 dB`、MeanInt 高 `+0.324 dB`、Normal 误差更低（`4.86° vs 5.33°`）、`E_delta` 更低（`1.000 vs 1.069`）；`8×5` 节省 `29.53%`，`8×6` 节省 `41.32%`，`8×8` 节省 `56.54%`（相对 B0）。FP16 部署参数舍入对随机 UV LOD0 的影响不超过 `0.02 dB`。
6. **Shader 成本与基准**：G2-SCA8 组内连续 LOD 仅 2 次双线性采样 + 一次共享 Affine Decoder，额外 `8 MUL + 8 FMA` 与 `16 B` FP16 参数；跨组 4 次采样、一次 Decoder。PyTorch CUDA 未压缩参考基准中，G2-SCA8 相对 G2 Original 在 512² 全场景均值 `10.11 vs 10.41 ms`、1080p `71.97 vs 70.69 ms`（`+1.8%`）、1440p `140.48 vs 135.01 ms`（`+4.1%`，满足 ≤5% 目标）；相对 Dual 纹理在 512²/1080p/1440p 分别快约 `22.6% / 19.7% / 23.3%`。

---

## 1. 认知分层声明

| 类别 | 内容 |
|---|---|
| 实验前假设 | (1) G2 组内缺失尺度响应导致连续/奇数 LOD 损失；(2) 共享 8 通道衰减可恢复低通过滤且只需 16 B；(3) 不同 Mip 分组可共享同一 Scale；(4) 允许增益/Bias/连续目标可改善表达。 |
| 数学推导 | 组内连续 LOD 公式 `T_lambda = W[(1+t(s-1))⊙X_k]+b` 与端点线性插值严格等价；跨组 `Z=(1-t)(s⊙X_k)+tX_{k+1}` 预先混合再一次 Decoder；误差分解 `endpoint_MSE = common_MSE + 0.25*scale_diff_MSE`；线性解码使连续 0.5 位置特征雅可比等于相邻整数 LOD 雅可比平均（已用单元测试验证）。 |
| 实际测量结果 | Task 0（9 材质 512² EXP-008 基线 54 组新协议评估）、Task 1（9 材质 512²、131,072 UV 残差 PCA/加权 PCA）、Task 2（3 材质 256² × V0–V8 = 27 模型全流程）、Task 3（15 条训练目标消融记录）、Task 4（2 材质 × 4 变体特征分析 + 3 档高通正则）、Task 5（2 材质 256²、4 块尺寸 + 5 双纹理基线 = 18 条）、Task 6（512² 100 行 + 1080p/1440p 各 36 行 CUDA 未压缩基准）、Task 7（18 帧动态渲染 6 模型指标与视觉产物）。 |
| 已被实验否定/未获支持 | (1) 受约束 [0,1] 共享通道衰减 V4/V5/V6 未学出衰减；(2) 标量衰减 V2、4 维衰减 V3 与 V8 未带来稳定收益；(3) G2 Grouped 上逐 LOD Bias（V1/V5/V7）使 LOD0 下降；(4) L2/L3 配对端点/尺度残差监督在 256² 上降低 LOD0 且未改变 Scale；(5) 弱高通正则化仅带来轻微质量下降；(6) 高分辨率 Block 搜索、完整 9 材质 × 3 种子验证与原生 ASTC 硬件测试尚未完成。 |
| 理论复杂度估算 | G2-SCA8 整数/组内连续：72 MAC（9 通道）+ 2 次双线性采样 + 8 MUL +（连续时）8 FMA；跨组连续：4 次双线性采样 + 1 次 Decoder；理论平均采样 `N = 2 + 2p`（p 为跨组像素比例）。D1_Bias 连续为 3 次采样；Dual 为 4 次双线性等效。 |
| 未测量/待验证 | RTX 5060 无原生 ASTC TMU，移动 GPU 原生 ASTC 采样耗时、真实 Warp 分支发散、Texture Cache 命中率、寄存器数与 Occupancy、真实 GPU Allocation 对齐字节数未测量；HLSL/GLSL 未在目标引擎编译验证。 |

---

## 2. Task 0：基线审计与评价协议修正

输出：[task0_baseline_audit.csv](task0_baseline_audit.csv)、[task0_protocol_checks.csv](task0_protocol_checks.csv)、[task0_eval_protocol.csv](task0_eval_protocol.csv)。

协议硬校验全部通过：G2 Original `E_delta_group0_all=1.0`；误差分解残差 `1.997e-8`；全变体连续端点代数最大绝对误差 `5.59e-9`；V4 强制 Scale=1 退化 G2 最大误差 `0.0`；V4/V5 Decoder 参数与字节数逐字节匹配（`89/178 B`、`170/340 B`）。

**EXP-008 基线在 EXP-009 随机 UV 协议下的结果（9 材质 × 512² × seed=0 均值）**：

| 架构 | LOD0 PSNR | Mean Int (0..5) | Mean Cont | E_delta | Normal MAE (°) | Albedo Linear PSNR | Roughness PSNR | EXP-008 旧纹素中心 LOD0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_Dual_6x6_6x6` | 36.427 | 38.505 | 39.238 | 0.628 | 2.714 | 44.887 | 36.568 | 34.316 |
| `B1_Dual_8x6_6x6` | 35.811 | 38.032 | 38.762 | 0.703 | 2.950 | 44.316 | 36.217 | 33.685 |
| `D1_FixedRole_6x6` | 36.069 | 36.374 | 37.228 | 1.010 | 2.867 | 43.159 | 35.837 | 34.105 |
| `D1_Bias_6x6` | 36.297 | 37.172 | 37.811 | 0.927 | 2.761 | 43.517 | 36.095 | 34.267 |
| `D2_FixedMod_6x6` | 35.920 | 37.387 | 37.881 | 0.861 | 2.872 | 44.245 | 35.976 | 34.023 |
| `G2_Grouped_6x6` | 36.603 | 37.231 | 37.968 | 1.000 | 2.753 | 45.042 | 36.765 | 34.313 |

说明：新协议 D1_Bias E_delta 0.927、D2_FixedMod 0.861、B0 0.628 均显示更强的组内尺度响应；G2 的 `E_delta=1.000` 精确验证其固定 UV 下相邻组内 LOD 输出相同；G2 的随机 UV LOD0 较高（36.603 dB）但 Mean Int / Mean Cont 低于 B0/B1，符合“LOD0 好但跨尺度质量不足”的现象。

![Task0 Protocol](figures/fig1_task0_protocol.png)

---

## 3. Task 1：跨尺度残差维度分析（PCA/SVD）

输出：[task1_residual_pca_summary.csv](task1_residual_pca_summary.csv)、[task1_residual_pca_properties.csv](task1_residual_pca_properties.csv)、[task1_residual_pca_variance.csv](task1_residual_pca_variance.csv)、[task1_residual_pca_dc_bias.csv](task1_residual_pca_dc_bias.csv)、[task1_subspace_similarity.csv](task1_subspace_similarity.csv)。

**全 9 材质 512²、131,072 固定随机 UV 配对、normal_weight=1.0 的三分组联合 PCA**：

| 材质 | Top-1 | Top-2 | Top-3 | Top-4 | Top-8 | DC Bias 比例 | Normal Top-4 解释率 | Albedo Top-4 解释率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ground_068 | 0.3305 | 0.5309 | 0.7106 | 0.8506 | 0.9939 | ~0 | 0.9796 | 0.8461 |
| stone_paving070 | 0.4896 | 0.6859 | 0.8445 | 0.9233 | 0.9960 | ~0 | 0.9432 | 0.9151 |
| brick_092 | 0.7589 | 0.8381 | 0.9009 | 0.9407 | 0.9984 | ~0 | 0.6812 | 0.9911 |
| fabric_084 | 0.3920 | 0.7087 | 0.8571 | 0.9766 | 1.0000 | ~0 | 0.9846 | 0.3965 |
| composite_rusty_metal | 0.8670 | 0.9335 | 0.9855 | 0.9973 | 0.9999 | ~0 | 0.9938 | 0.9861 |
| metal_plates013 | 0.6666 | 0.7882 | 0.8681 | 0.9068 | 0.9955 | ~0 | **0.0015** | 0.9414 |
| wood_098 | 0.7599 | 0.9113 | 0.9769 | 0.9972 | 1.0000 | ~0 | 0.0015 | 0.9982 |
| leather_037 | 0.8835 | 0.9393 | 0.9926 | 0.9994 | 1.0000 | ~0 | 0.9980 | 0.2694 |
| composite_planks037a | 0.3427 | 0.6454 | 0.8038 | 0.9143 | 0.9921 | ~0 | 0.9160 | 0.8462 |
| **9 材质均值** | — | — | — | **0.9451** | **0.9973** | ~0 | 0.7222 | — |

**关键观察**：
1. 四维线性子空间可解释约 `85%–99.7%` 的联合尺度残差，DC Bias 可直接解释比例几乎为 0，残差不是简单逐通道均值偏移。
2. `metal_plates013` 的 Normal 残差 Top-4 仅解释 `0.15%`，提高 Normal 权重至 `1.5 / 2.0 / 4.0` 后分别升至 `57.69% / 57.85% / 92.97%`；`brick_092` Normal Top-4 从 `68.12%` 提升至 `97.59%`，说明法线属性尺度残差需要更高权重或额外表达维度。
3. 残差能量占比：`composite_rusty_metal` Height 占 `71.9%`，`leather_037` Height 占 `79.4%`，`brick_092` Albedo 占 `62.8%`，`metal_plates013` Metalness 占 `59.8%`，`fabric_084` Normal 占 `47.3%`。
4. 各分组最优 4D 子空间相似度：组 0-1 平均余弦 `0.875`（最小主角 `0.71°`）、组 0-2 `0.797`（`1.18°`）、组 1-2 `0.924`（`0.56°`），说明不同尺度组存在较强共享子空间，理论上支持共享衰减规律；但理想线性诊断不能直接等价为实际网络可学习性。

![Task1 PCA](figures/fig2_task1_pca.png)

---

## 4. Task 2：核心架构消融（V0–V8）

输出：[task2_architecture_ablation.csv](task2_architecture_ablation.csv)（3 材质：stone_paving070 / ground_068 / metal_plates013，256²，seed=0，6×6，联合 ASTC 1 轮）。表中为随机 UV 协议指标均值与渲染均值：

| 变体 | LOD0 | Mean Int | Mean Cont | E_delta | Normal (°) | Albedo Linear | Roughness | Render Mean | Scale min/max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V0_G2_Original | 32.001 | 33.520 | 34.182 | 1.000 | 3.710 | 36.554 | 31.870 | 28.744 | 1.000 / 1.000 |
| V1_G2_Bias | 31.782 | 33.359 | 34.001 | 1.002 | 3.771 | 36.199 | 31.248 | 28.686 | 1.000 / 1.000 |
| V2_G2_Scalar | 31.999 | 33.543 | 34.206 | 1.000 | 3.712 | 36.542 | 31.871 | 28.740 | 1.000 / 1.000 |
| V3_G2_SCA4 | 32.000 | 33.530 | 34.193 | 1.000 | 3.711 | 36.554 | 31.868 | 28.738 | 1.000 / 1.000 |
| V4_G2_SCA8 | 31.995 | 33.537 | 34.202 | 1.000 | 3.714 | 36.547 | 31.879 | 28.740 | 1.000 / 1.000 |
| V5_G2_SCA8_Bias | 31.778 | 33.369 | 34.006 | 1.003 | 3.763 | 36.184 | 31.204 | 28.686 | 1.000 / 1.000 |
| V6_G2_PerGroup8 | 31.994 | 33.511 | 34.174 | 1.000 | 3.714 | 36.538 | 31.870 | 28.736 | 0.950 / 1.000 |
| V7_G2_Full | 31.780 | 33.405 | 34.040 | 1.002 | 3.763 | 36.184 | 31.219 | 28.688 | 0.950 / 1.000 |
| V8_G2_SharedGain | 31.975 | 33.470 | 34.145 | 1.021 | 3.694 | 36.515 | 31.806 | 28.791 | 0.915 / 1.090 |

**结论**：
1. **Scale 未学习衰减**：V4/V5/V6 的 `sca_raw` 训练中从 `-0.05` 被推高并 clamp 到 `1.0`，最终输出与 `s=1` 的 G2 Original 等价（差异仅来自早期优化轨迹），V4 vs V0 随机 UV LOD0 差 `-0.006 dB`。V2 标量、V3 四维同样停留在 `1.0`。
2. **逐 LOD Bias 负收益**：V1/V5/V7 LOD0 下降约 `0.22 dB`，Mean Int 下降约 `0.16–0.25 dB`，Roughness 下降约 `0.62–0.67 dB`，E_delta 略大于 1。与 EXP-008 固定奇偶角色下 `D1_Bias` 的表现不同，G2 Grouped 的组内共享特征 + 逐 LOD Bias 在本预算下没有正面作用。
3. **允许增益（V8）**：学到 `0.915–1.090` 混合增减，LOD0 略降 `0.026 dB`，E_delta 升至 `1.021`，但 Normal 略好（`3.694° vs 3.710°`）、Render 略高（`28.791 vs 28.744`），幅度很小。
4. **V3 SCA4 与 V4 SCA8 差距为 0**（`31.9996 vs 31.9952 dB`），两者均未真正启用 Scale；从 PCA 角度 4D 已捕获大部分线性残差（均值 94.5%），但 Metal Plates 的 Normal 需要额外维度/权重。

![Task2 Ablation](figures/fig3_task2_ablation.png)

---

## 5. Task 3：连续尺度联合训练目标

输出：[task3_training_objectives.csv](task3_training_objectives.csv)。`L0/L1/L2/L3_lam0.5` 为 2 材质（stone_paving070, ground_068）×256² 均值；`L3_lam0.1/0.25/1.0` 与属性加权为 stone_paving070 单材质 FP32 协议结果。

| 目标/配置 | LOD0 (dB) | Mean Int | E_delta | Normal (°) | Albedo Linear | Roughness |
|---|---:|---:|---:|---:|---:|---:|
| L0（原始 EXP-008 目标） | **38.196** | 36.261 | 1.000 | 0.749 | 40.531 | 33.550 |
| L1（随机连续 LOD 监督） | 37.164 | **37.276** | 1.000 | 1.104 | 39.523 | 32.981 |
| L2（L1 + 固定 UV 配对端点） | 34.716 | 36.256 | 1.000 | 1.394 | 38.956 | 31.936 |
| L3 λ=0.1 | 34.812 | 35.929 | 1.000 | 1.443 | 36.556 | 32.743 |
| L3 λ=0.25 | 34.640 | 35.930 | 1.000 | 1.534 | 36.420 | 32.718 |
| L3 λ=0.5 | 33.986 | 36.089 | 1.000 | 1.741 | 38.546 | 31.968 |
| L3 λ=1.0 | 33.875 | 35.869 | 1.000 | 1.962 | 35.637 | 32.549 |
| attr_normal1.5_rough1.2 | 37.635 | 35.440 | 1.000 | 0.704 | 38.049 | 34.947 |
| attr_normal2.0 | 36.820 | 35.140 | 1.000 | 0.684 | 37.775 | 33.248 |
| attr_normal4.0 | 35.094 | 34.481 | 1.000 | **0.663** | 37.249 | 31.191 |
| attr_uniform_loss | 38.003 | 35.785 | 1.000 | 0.927 | 36.226 | **37.135** |

**结论**：
- L1 提升 Mean Int（`36.26 -> 37.28 dB`）但牺牲 LOD0 `-1.03 dB`；L2/L3 的配对端点与尺度残差监督进一步拉低 LOD0（`-3.5 ~ -4.3 dB`），全部配置 `Scale max=1.0`、`E_delta=1.000`，说明尺度残差监督未能驱动共享衰减参数；数学上配对端点项等价于 `common + 0.25*scale_diff`，L3 额外加大 `scale_diff` 权重但仍未改变最优尺度边界。
- 属性加权对法线有效（Normal 角度 `0.749° -> 0.704° -> 0.684° -> 0.663°`，但 LOD0 同步下降），`uniform_loss` 明显提升 Roughness（`33.55 -> 37.14 dB`）却显著拉低 Albedo Linear（`40.53 -> 36.23 dB`），说明 PBR 属性间存在表达竞争。

![Task3 Objectives](figures/fig4_task3_objectives.png)

---

## 6. Task 4：高低频分工与特征分析

输出：[task4_channel_stats.csv](task4_channel_stats.csv)、[task4_channel_scale.csv](task4_channel_scale.csv)、[task4_property_contribution.csv](task4_property_contribution.csv)、[task4_fft_radial.csv](task4_fft_radial.csv)、[task4_modulation_change.csv](task4_modulation_change.csv)、[task4_highpass_ablation.csv](task4_highpass_ablation.csv)。

**2 材质 × 4 变体（Task 2 最终训练 checkpoint）通道级统计均值**：

| 变体 | FFT 高频能量占比 | 跨尺度梯度冲突余弦 | ASTC 量化 RMS | Decoder 权重范数 | LOD1 调制 PSNR 变化 (stone / ground) |
|---|---:|---:|---:|---:|---:|
| V4_G2_SCA8 | 0.0546 | +0.6047 | 0.0263 | 1.5174 | 0.0000 / 0.0000 dB |
| V5_G2_SCA8_Bias | 0.0479 | +0.6617 | 0.0249 | 1.6102 | 0.0000 / 0.0000 dB |
| V6_G2_PerGroup8 | 0.0547 | +0.6045 | 0.0262 | 1.5218 | 0.0000 / 0.0000 dB |
| V8_G2_SharedGain | 0.0544 | +0.5928 | 0.0262 | 1.5190 | +0.0519 / -0.0655 dB |

- V4/V5/V6 的 Scale 全部停在 `1.0`，调制前后输出变化严格为 `0`；V8 混合增益只造成均值绝对输出变化 `0.002–0.003`，对 LOD1 PSNR 影响仅 ±0.05–0.07 dB。
- 各变体潜在通道 FFT 高频能量占比均约 `0.05`，Decoder 权重范数、ASTC 量化误差接近；未观察到“高频通道自然获得更强衰减、低频通道保持接近 1”的自发分工（主要原因是衰减参数未离开 1）。
- 跨尺度梯度余弦约为 `+0.59 ~ +0.66`（正相关，非 EXP-008 滑动窗口强负冲突），说明 G2 Grouped 的固定组结构已基本避免奇偶角色反转冲突；本轮问题不是梯度冲突，而是尺度参数优化停在边界。
- 弱高通正则化消融（stone_paving070, V4）：`λ=0` LOD0 `38.155 dB`、MeanInt `35.609 dB`；`λ=0.001` `38.082 / 35.567`；`λ=0.01` `37.374 / 35.331`，未触发 Scale 变化，仅轻微质量下降。

![Task4 Channel Scale](figures/fig5_task4_scale_channels.png)
![Task4 FFT](figures/fig5b_task4_fft_radial.png)

---

## 7. Task 5：ASTC 联合压缩与率失真优化

输出：[task5_block_search.csv](task5_block_search.csv)、[task5_astc_stages.csv](task5_astc_stages.csv)，ASTC 二进制资源与 manifest：[astc_binaries/stone_paving070_V4_G2_SCA8_6x6/manifest.json](astc_binaries/stone_paving070_V4_G2_SCA8_6x6/manifest.json)。

256²、2 材质（stone_paving070 / ground_068）、seed=0、2 轮联合 ASTC 交替优化均值：

| 架构 | 完整 bpp | 完整字节 | 相对 B0 节省 | 相对 G2 6×6 节省 | ASTC LOD0 | Mean Int | 随机 UV LOD0 | Normal (°) | E_delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dual_6x6_6x6 (B0) | 6.198 | 50,770 | 0.00% | -26.11% | 29.240 | 31.600 | 31.490 | 4.508 | 0.879 |
| Dual_8x6_6x6 (B1) | 4.918 | 40,290 | 20.64% | -0.08% | 28.706 | 31.261 | 31.004 | 4.843 | 0.948 |
| Dual_8x8_6x6 | 3.975 | 32,562 | 35.86% | 19.12% | 28.272 | 30.964 | 30.544 | 5.221 | 1.010 |
| **Dual_8x8_8x6** | **3.619** | **29,650** | **41.60%** | **26.35%** | **28.122** | **30.723** | **30.321** | 5.334 | 1.069 |
| Dual_8x8_8x8 | 3.364 | 27,554 | 45.73% | 31.56% | 27.946 | 30.445 | 30.065 | 5.424 | 1.116 |
| **V4_G2_SCA8_6x6** | **4.916** | **40,274** | **20.67%** | -0.04% | 28.908 | 31.573 | 31.197 | **4.429** | 1.000 |
| V4_G2_SCA8_8x5 | 4.367 | 35,778 | 29.53% | 11.13% | 28.679 | 31.353 | 30.973 | 4.552 | 1.000 |
| **V4_G2_SCA8_8x6** | **3.637** | **29,794** | **41.32%** | **25.99%** | **28.296** | **31.047** | **30.523** | **4.857** | **1.000** |
| V4_G2_SCA8_8x8 | 2.694 | 22,066 | 56.54% | 45.19% | 27.737 | 30.516 | 29.863 | 5.298 | 1.000 |

**核心对比与阶段分析**：
1. **同预算对照**：`G2-SCA 8×6 (3.637 bpp, 29,794 B)` 对比 `Dual 8×8/8×6 (3.619 bpp, 29,650 B)`，LOD0 `+0.174 dB`、Mean Int `+0.324 dB`、随机 UV LOD0 `+0.202 dB`、Normal 更优（`4.857° vs 5.334°`）、E_delta 更优（`1.000 vs 1.069`），字节仅多 `144 B`。
2. **相对 B0 的载荷节省-质量**：`6×6` 节省 `20.67%`、ASTC LOD0 降 `0.332 dB`（随机 UV 降 `0.293 dB`）；`8×5` 节省 `29.53%`、降 `0.561 dB`（随机 UV 降 `0.517 dB`）；`8×6` 节省 `41.32%`、降 `0.944 dB`（随机 UV 降 `0.967 dB`）；`8×8` 节省 `56.54%`、降 `1.503 dB`（随机 UV 降 `1.627 dB`）。
3. **压缩阶段链路（stone_paving070 6×6 为例）**：FP32 `35.695` → RGBA8 `35.688` → ASTC Standard `27.800` → ASTC Standard + Refit `27.997`（`+0.197`）→ 联合/Decoder-aware ASTC `28.394`（`+0.397`）→ FP16 部署参数舍入后随机 UV LOD0 `30.703` 与 FP32 随机协议 `30.701`（`-0.002 dB`）。ASTC 块压缩是质量主瓶颈（`-7.9 dB`），联合多 LOD 选择与 Decoder 重拟合贡献正向增益。
4. **跨尺度联合 ASTC 包含 Scale 与 Bias**：候选误差评估通过 `effective_jacobian_for_lod_mip` 将 SCA 尺度雅可比与 per-LOD Bias 纳入多 LOD 损失；单元测试验证线性解码快速路径与完整解码在整数与连续 0.5 位置的一致性（误差 `<2e-5`）。
5. **FP16 部署**：全部架构 FP16 参数舍入对随机 UV LOD0 影响在 `±0.02 dB` 内，V4/V5/V6/V8 均保持 FP16 部署能力。
6. 说明：Task 5 仅在 256² 的 2 个材质上完成；512² 全 6 材质、≥3 seed 与 1024² 扩展未完成，列为待验证。

![Task5 RD](figures/fig6_task5_rd_curve.png)

---

## 8. Task 6：推理性能优化与 GPU 基准

输出：[task6_benchmark.csv](task6_benchmark.csv)，Shader 参考与说明见 [shader_reference/README.md](shader_reference/README.md)。

**理论复杂度（9 输出通道）**：

| 架构 | 整数/组内采样 | 跨组连续采样 | Decoder MACs | 额外调制 | FP16 参数字节 |
|---|---:|---:|---:|---:|---:|
| Dual B0/B1 | 2 纹理三线性 = 4 双线性等效 | 4 | 72 | 0 | 162 |
| D1_Bias | 2 | 3 | 72 | per-LOD bias lerp | 324 |
| G2 Original / G2 Bias | 2 | 组内 2 / 跨组 4 | 72 | 0 | 162 / 324 |
| G2 Scalar (V2) | 2 | 2 / 4 | 72 | 1 标量 MUL | 164 |
| G2-SCA4 (V3) | 2 | 2 / 4 | 72 | 4 MUL + 4 FMA | 170 |
| **G2-SCA8 (V4)** | **2** | **2 / 4** | **72** | **8 MUL + 8 FMA** | **178** |
| G2-SCA8-Bias (V5) | 2 | 2 / 4 | 72 | 8 MUL + 8 FMA + bias lerp | 340 |
| G2-PerGroup8 (V6) | 2 | 2 / 4 | 72 | 8 MUL + 8 FMA + group index | 242 |
| G2-Full (V7) | 2 | 2 / 4 | 72 | 8 MUL + 8 FMA + bias lerp | 404 |

**PyTorch CUDA 未压缩特征网格基准**（CUDA Event 中位数，chunk=262,144；512² 全 10 模型 × 10 场景，1080p/1440p 为 6 个关键模型 × 6 个关键场景；repeats=3，warmup=1）：

| 模型 | 512² 全场景均值 ms | 1080p 关键场景均值 ms | 1440p 关键场景均值 ms |
|---|---:|---:|---:|
| V0_G2_Original | 10.41 | 70.69 | 135.01 |
| V3_G2_SCA4 | 9.98 | — | — |
| **V4_G2_SCA8** | **10.11** | **71.97**（+1.8% vs V0） | **140.48**（+4.1% vs V0） |
| V5_G2_SCA8_Bias | 10.45 | 74.92 | 143.72 |
| V6_G2_PerGroup8 | 10.17 | — | — |
| V8_G2_SharedGain | 10.34 | 74.46 | 150.23 |
| D1_Bias_6x6 | 10.96 | 80.72 | 152.78 |
| Dual_1R_0.5R | 13.06 | 89.58 | 183.09 |

- 512² 指定场景中位耗时（ms）：`A_lod0` V4 `6.41` vs V0 `6.48` vs Dual `6.35`；`C_lod1` V4 `6.61` vs V0 `5.14`；`J_mixed_intra_cross` V4 `12.97` vs V0 `15.14` vs Dual `16.33`。计时噪声与场景分支比例影响明显。
- 跨组像素比例 p：`A/B/C/E` 为 0（理论平均采样 2），`D_lod1.5` 为 1（4 次），`F_lod_gradient` 0.5（3.0），`G_perspective_ground` 0.510（3.02），`H_grazing_angle` 0.506（3.01），`I_multi_material` 0.25（2.5），`J_mixed_intra_cross` 0.5（3.00）；理论平均采样 `N=2+2p` 与实测 J 场景约 2 倍于 A 场景方向一致。
- **测量边界**：上表全部为未压缩 FP32 特征网格的 PyTorch CUDA 参考计时，不是移动 GPU 原生 ASTC TMU 计时；寄存器数量、Occupancy、分支发散、Texture Cache 命中率、实际硬件带外对齐未测；无原生 ASTC 硬件结果，G2-SCA 不能标记为已通过最终性能验收。
- 已提供 HLSL/GLSL 参考实现（覆盖 G2 Original/Bias/Scalar/SCA4/SCA8/SCA8-Bias/PerGroup8/Full/SharedGain、D1_Bias、Dual B0/B1）与可在移动 GPU 上运行的 [WebGL2 基准页面](shader_reference/g2_sca_benchmark_webgl2.html)。

![Task6 Benchmark](figures/fig7_task6_benchmark.png)

---

## 9. Task 7：动态渲染与视觉质量

输出：[task7_dynamic_metrics.csv](task7_dynamic_metrics.csv)、[task7_dynamic_frames.csv](task7_dynamic_frames.csv)；视觉对比：[compare_stone_paving070_dynamic.png](visualizations/compare_stone_paving070_dynamic.png)、[dynamic_compare_stone_paving070.gif](visualizations/dynamic_compare_stone_paving070.gif)。

场景：stone_paving070；18 帧（放大前进、后退缩放、亚像素平移、慢速连续 LOD 变化、整数边界跨越、透视地面、掠射角梯度、移动光源高光）；屏幕 160²、静态对比图 256²；`B0_Dual` 与 `G2_Grouped(EXP008)` 为 512² 保存模型，`V0/V4/V5/V8` 为 Task 2 的 256² 保存模型（分辨率差异会拉低 V 系绝对画质）。

| 架构 | 随机UV LOD0 | Mean Int | Mean Cont | E_delta | Normal Mean/P95 (°) | Albedo Linear | Roughness | Dynamic Render Mean | Dynamic Specular Mean | Temporal Error PSNR | LOD Boundary Error | Aniso PSNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0_Dual_6x6_6x6 | 30.281 | 33.170 | 33.785 | 0.768 | 5.782 / 15.073 | 31.889 | 35.468 | 35.155 | 33.944 | 30.543 | 0.034 | 33.626 |
| G2_Grouped(EXP008) | 30.592 | 32.648 | 33.448 | 1.000 | 5.521 / 14.621 | 32.012 | 35.935 | 33.900 | 33.192 | 29.868 | 0.057 | 32.683 |
| V0_G2_Original | 26.788 | 30.754 | 31.098 | 1.000 | 7.541 / 20.673 | 27.230 | 32.652 | 31.020 | 30.713 | 27.980 | 0.137 | 31.915 |
| V4_G2_SCA8 | 26.780 | 30.763 | 31.105 | 1.000 | 7.550 / 20.710 | 27.225 | 32.627 | 31.009 | 30.716 | 27.983 | 0.137 | 31.944 |
| V5_G2_SCA8_Bias | 26.626 | 30.467 | 30.818 | 1.000 | 7.497 / 20.250 | 26.953 | 31.079 | 30.978 | 30.604 | 27.750 | 0.141 | 31.421 |
| V8_G2_SharedGain | 26.790 | 30.750 | 31.096 | 1.005 | 7.530 / 20.658 | 27.217 | 32.647 | 31.034 | 30.779 | 27.998 | 0.135 | 31.959 |

- V4 与 V0 的动态 PSNR、Temporal Error、Render、各向异性参考几乎相同，再次说明 Scale 未起作用；V8 的 Temporal Error 略好（`27.998 vs 27.980 dB`）、Aniso PSNR 略高（`31.959 vs 31.915`），E_delta 略差。
- B0 的 E_delta（0.768）和 Temporal Error（`30.543 dB`）明显好于 G2 系；G2_Grouped 的 LOD Boundary Error 更低（`0.057`），连续线性解码有效控制了边界质量跳变。
- `dynamic_compare_stone_paving070.mp4` 因本地无可用 ffmpeg 编码器写入失败（见 `video_mp4_note_stone_paving070.txt`），已提供 GIF 动画作为连续运动对比视频替代。

![Task7 Dynamic](figures/fig8_task7_dynamic.png)
![Task7 Frames](figures/fig8b_task7_frame_curve.png)

---

## 10. 最终必须回答的 18 个问题

1. **G2 的主要损失是否确实来自缺失的组内尺度响应？** 部分成立但未被本轮实验证实为“主要原因”。G2 Original 的 E_delta 精确为 1.0，证明其完全不响应组内尺度变化；B0 的 E_delta 0.628、D2 0.861、D1_Bias 0.927 更优并与更好的连续 LOD 均值一致。但本轮 SCA 未学出衰减，无法做因果隔离；Task 1 又显示 4D 线性残差可解释 94.5%，说明跨尺度表达维度本身也是因素。
2. **Scale 调制能否恢复真实低通过滤行为？** 数学形式上可以表达（组内 scale(t) 线性变化、跨组先混合再一次 Affine Decoder）；本轮受约束 [0,1] 的 V4/V5/V6 优化后 Scale 停留在 1.0、调制输出变化为 0，未观察到低通恢复；V8 学到混合增减但 E_delta 变差至 1.021。该假设未被本轮实验支持，保留为负面结果。
3. **单个标量是否已经足够？** 无证据支持“足够”。V2 标量同样停在 1.0，与 V0 等价；V8 的逐通道结果呈混合正负方向，说明若要让尺度调制生效，逐通道自由度可能必要，但在当前训练下无法判定标量上限。
4. **四维与八维尺度调制的实际差距有多大？** 本轮 V3_SCA4 与 V4_SCA8 均未离开 Scale=1，实际指标差仅约 `0.004 dB`（LOD0），无实质差距；从 PCA 看 4D 对联合残差均值解释 94.5%，但 `metal_plates013` Normal 4D 仅 0.15%（加权至 4 后 92.97%），特定属性上 4D 不够。
5. **不同 Mip 分组能否共享相同 Scale？** 子空间分析支持可共享：不同组最优 4D 子空间平均余弦 0.797–0.924；架构上 V4 共享与 V6 分组独立性能相同（`31.995 vs 31.994 dB`），两者均未学习有效 Scale；目前无证据反对共享。
6. **哪些 PBR 属性最需要额外表达维度？** `metal_plates013` Normal 最突出（Top-4 0.15%，加权后大幅提升）；`brick_092` Normal 亦提升明显；残差能量占比看，Height（composite_rusty_metal 71.9%、leather 79.4%）、Albedo（brick 62.8%）、Metalness（metal_plates 59.8%）、Normal（fabric 47.3%、ground 32.7%）是主要能量承载属性。
7. **Bias 的收益来自何种机制？** 本轮 G2 Grouped 上 V1/V5/V7 的逐 LOD Bias 没有收益且使 LOD0 下降约 0.22 dB、E_delta 略 >1，未复现 EXP-008 固定奇偶角色下 D1_Bias 的增益；机制在本轮配置下不成立/未验证。
8. **是否需要允许部分通道随 LOD 增强？** V8 允许 [0,2] 后学到 0.915–1.090 混合尺度，Normal/Render 略好但 LOD0 与 E_delta 退化；收益幅度很小，暂不需要优先允许增强，但在更强训练策略下可继续研究。
9. **模型是否自然形成高低频分工？** 本轮未观察到清晰分工：V4/V5/V6 Scale 恒定，通道 FFT 高频占比约 0.05 且相近，Decoder 权重范数与 ASTC 误差相近；跨尺度梯度余弦为正（约 0.6），没有高频通道被自然衰减、低频通道保持 1 的现象。
10. **ASTC 压缩是否破坏了这种分工？** 无法判定：由于未观察到分工，谈不上破坏；ASTC 量化 RMS 约 0.025–0.026，压缩阶段主要质量损失来自块编码（FP32 35.70 → ASTC 27.80 dB），联合 ASTC 与 refit 可恢复约 0.6 dB。
11. **G2-SCA 相对原始 G2 增加多少真实解码开销？** 理论：额外 16 B FP16（V4，89 vs 81 参数）与 8 MUL + 8 FMA；采样次数组内仍 2 次、跨组 4 次、1 次 Affine Decoder。未压缩 CUDA 参考中 V4 vs V0：1080p +1.8%、1440p +4.1%、512² 全场景均值 -2.9%（噪声内）；原生 ASTC 硬件开销未测。
12. **相对原始 FNTC 是否具有推理速度优势？** 在未压缩 CUDA 参考中 G2-SCA8 相对 Dual 纹理在 512²/1080p/1440p 平均耗时分别约低 22.6%/19.7%/23.3%，且理论采样 2–4 次 vs Dual 4 次双线性等效；但这是未压缩参考，不能替代移动 GPU 原生 ASTC 测量。
13. **跨组采样和分支发散造成多大影响？** 理论采样次数 N=2+2p；测试场景 p 在 0～1 之间（梯度/混合/透视约 0.5，对应理论 3 次；LOD1.5 p=1 对应 4 次）。PyTorch 实测 `J_mixed_intra_cross` 中位耗时约 `A_lod0` 的 2 倍（V4 12.97 vs 6.41 ms），与额外采样及向量化分支循环一致；真实 GPU Warp 分支发散未测。
14. **相同预算下是否超过最优双纹理方案？** 256² 2 材质上：G2-SCA8 8×6 (3.637 bpp) 超过 Dual 8×8/8×6 (3.619 bpp) `+0.174 dB` LOD0 / `+0.324 dB` MeanInt；6×6 (4.916 bpp) 尚未超过 B0 Dual 6×6（-0.332 dB）；8×5（4.367 bpp）超过低码率 Dual 8×8/6×6（+0.407 dB）但字节更多约 10%。因此“同预算超过最优双纹理”在 8×6 近预算档成立，在 6×6 档不成立。
15. **能否同时获得 20% 载荷节省、接近原版的质量和速度？** 256² 2 材质 + 未压缩 CUDA 参考下：G2-SCA8 6×6 节省 20.67%、随机 UV LOD0 降 0.293 dB（ASTC 纹素中心降 0.332 dB，略超 0.3 dB 建议线）、1080p/1440p 参考耗时 +1.8%/+4.1%；组内 2 采样 + 1 Decoder 保持。但 E_delta 未改善且原生 ASTC 未测，不能宣称最终性能验收通过。
16. **在可接受的质量损失下最大能够节省多少载荷？** 相对 B0 Dual 6×6（256² 2 材质）：降 ≤0.3 dB 对应 6×6 节省 20.67%；降 ≤0.6 dB 对应 8×5 节省 29.53%；降 ≤1.0 dB 对应 8×6 节省 41.32%；降 ≤1.7 dB 对应 8×8 节省 56.54%。不同材质/分辨率可能有偏差。
17. **最终哪种架构值得进入实际引擎部署？** 就本轮证据，G2-SCA8 的 0≤s≤1 版本与 G2 Original 质量等价且额外 16 B 参数未带来收益，暂不建议为质量目的部署 SCA；若目标是紧凑存储，`G2-SCA8 8×6`（3.637 bpp，256² 下优于等预算 Dual 8×8/8×6）可列为候选，但需先在移动 GPU 原生 ASTC 上验证速度与质量。D1_Bias 的 E_delta 更好但未压缩参考更慢；B0/B1 仍是质量/尺度响应的强基线。
18. **下一轮最值得研究的方向是什么？** (1) 重新设计衰减参数化与初始化（避免边界饱和/共享 Bias 吸收 DC 的问题，可尝试中心化特征后再缩放、log 参数与学习率分离、逐通道独立 bias 吸收）；(2) 更强尺度响应监督（直接优化 E_delta、先拟合尺度再联合微调 Decoder）；(3) PCA 引导的 Normal 加权与低秩子空间约束；(4) 512² 全 6 材质与多 seed 验证，再扩展到 8×5/8×6/8×8 Block 搜索；(5) 使用真实支持 ASTC 的移动 GPU 做 Shader 实测（已提供 WebGL2 基准工程与 HLSL/GLSL 参考）。

---

## 11. 交付物与复现

运行环境：`ntc_lab/.venv`，RTX 5060，PyTorch 2.9.1+cu128；测试：

```powershell
cd C:\Users\linkkzhu\Desktop\Projs\ntc_learning\ntc_lab
.venv\Scripts\python.exe -m pytest tests/test_exp009.py -v
```

核心复现命令（从 `ntc_lab` 目录执行）：

```powershell
.venv\Scripts\python.exe -m ntc_lab.cli exp009 --config configs/exp009_sca.yaml --phases phase2 --tasks 0,1
.venv\Scripts\python.exe -m ntc_lab.cli exp009 --config configs/exp009_sca.yaml --phases phase1 --tasks 2 --materials stone_paving070,ground_068,metal_plates013 --seeds 0 --alt-rounds 1
.venv\Scripts\python.exe -m ntc_lab.cli exp009 --config configs/exp009_sca.yaml --phases phase1 --tasks 3 --materials stone_paving070,ground_068 --seeds 0 --task3-kinds main --alt-rounds 1
.venv\Scripts\python.exe -m ntc_lab.cli exp009 --config configs/exp009_sca.yaml --phases phase1 --tasks 4,4h --materials stone_paving070,ground_068 --seeds 0
.venv\Scripts\python.exe -m ntc_lab.cli exp009 --config configs/exp009_sca.yaml --phases phase2 --tasks 5 --materials stone_paving070,ground_068 --seeds 0 --size 256 --alt-rounds 2
.venv\Scripts\python.exe -m ntc_lab.cli exp009 --config configs/exp009_sca.yaml --phases phase1 --tasks 7 --materials stone_paving070 --seeds 0
.venv\Scripts\python.exe -m ntc_lab.cli exp009 --config configs/exp009_sca.yaml --phases benchmark --tasks 6 --benchmark-repeats 3
.venv\Scripts\python.exe -m ntc_lab.cli exp009 --config configs/exp009_sca.yaml --phases figures
```

交付物清单：
- 计划与报告：`EXPERIMENT_PLAN.md`、`REPORT.md`
- 原始 CSV：`task0_protocol_checks.csv`、`task0_baseline_audit.csv`、`task0_eval_protocol.csv`、`task1_residual_pca_*.csv`、`task1_subspace_similarity.csv`、`task2_architecture_ablation.csv`、`task3_training_objectives.csv`、`task4_*.csv`、`task5_block_search.csv`、`task5_astc_stages.csv`、`task6_benchmark.csv`、`task7_dynamic_metrics.csv`、`task7_dynamic_frames.csv`
- 图表：`figures/`（fig1–fig8 及 5b/8b）
- 可视化：`visualizations/compare_stone_paving070_dynamic.png`、`visualizations/dynamic_compare_stone_paving070.gif`
- 模型/部署：`deploy/stone_paving070_V4_G2_SCA8_sz256_fp16.npz`、`deploy/stone_paving070_V8_G2_SharedGain_sz256_fp16.npz` 及 `.meta.json`
- ASTC 资源：`astc_binaries/stone_paving070_V4_G2_SCA8_6x6/`（16 字节头 `.astc` 文件逐 mip 导出，manifest 记录头校验与字节数）
- Shader：`shader_reference/fntc_g2_sca.hlsl`、`fntc_g2_sca.glsl`、`g2_sca_benchmark_webgl2.html`、`README.md`

**尚未完成的计划项（明确标记为待验证）**：Phase 3 完整 9 材质 × 3 种子 × 512² 正式验证、Phase 4 1024² 验证、512²/多材质 Block 搜索、真实移动 GPU 原生 ASTC 硬件 Shader 测试、MP4 编码（本地缺 ffmpeg，已用 GIF 替代）、HLSL/GLSL 在目标引擎中的编译与指令数静态分析。
