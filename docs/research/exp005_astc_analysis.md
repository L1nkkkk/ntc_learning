# EXP-005 Task 2：ASTC 格式机制与神经潜在特征可压缩性数学诊断

> 源码核验基准：`ARM astc-encoder v5.3.0` (`Source/*.cpp`) + [`ntc_lab/src/ntc_lab/codecs/astc_inspector.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/codecs/astc_inspector.py)（已与 `astcenc-avx2.exe -dl` 在 4×4 / 6×6 / 8×8 上逐像素验证对齐）  
> 实测样本：EXP-004 真实训练模型（512²，`stone_paving070`、`composite_rusty_metal`、`ground_068`）与对应原始 PBR 贴图。

---

## 1. ASTC 2D 物理块编码结构梳理（基于 `astcenc v5.3.0` 源码）

每个 ASTC 2D 压缩块固定占用 **128 bit（16 字节）**，无论块尺寸是 $4\times 4$（$8.00\text{ bpp}$）、$6\times 6$（$3.56\text{ bpp}$）还是 $8\times 8$（$2.00\text{ bpp}$）。这 128 bit 内部并不是均匀量化 4 个通道或直接做空间正交变换，而是一种高度非线性的**参数化几何字典**：

```
┌───────────────────────────────────────────────────────────────────────────────┐
│                         128-bit ASTC 2D Physical Block                        │
├────────────┬──────────────┬─────────────────┬───────────────┬─────────────────┤
│ Block Mode │ Part Count & │ CEM & Dual-Plane│ Color         │ Weight Grid     │
│ (11 bits)  │ Index        │ Metadata        │ Endpoints     │ (24..96 bits,   │
│ [0..10]    │ (2 + 10 bits)│ (below weights) │ (BISE, forward│  BISE, bit-rev  │
│            │              │                 │  from bit 17/ │  from bit 127   │
│            │              │                 │  29 upward)   │  downward)      │
└────────────┴──────────────┴─────────────────┴───────────────┴─────────────────┘
```

结合 `astcenc_symbolic_physical.cpp`、`astcenc_block_sizes.cpp`、`astcenc_integer_sequence.cpp`、`astcenc_partition_tables.cpp` 与 `astcenc_color_unquantize.cpp`，ASTC 的实际表达受限于五个结构性约束：

1. **Color Endpoint 与 Endpoint Mode（CEM 0..15）**：
   - 单分区块有 1 对 RGBA 端点 $(\mathbf{e}_0, \mathbf{e}_1)$；$P \in \{2,3,4\}$ 分区块有 $P$ 对端点。
   - **本质假设**：同一分区内所有纹素的四通道颜色近似落在**连接 $\mathbf{e}_0$ 与 $\mathbf{e}_1$ 的一维线段上**（单平面模式），或对其中 3 个通道共享线段、第 4 个通道额外使用独立权重的**双线性超平面 / 正交双线**（双平面模式）。
   - 对于 4 通道均携带重要信息（`RGBA Direct` CEM 12 / `RGBA Delta` CEM 13）的潜特征，**1 对端点需要 8 个整数**。随着分区数增加（$2 \to 16$ 整数，$3 \to 24$ 整数超过 18 整数上限，只能改用降低自由度的 RGB+A 或 Luminance+Alpha 混合 CEM），Color Quantization 精度迅速恶化。
2. **Partition（空间分区，1..4 分区）**：
   - 不是任意像素掩膜，而是由 10-bit `partition_index` 经程序化哈希 `hash52` 生成的 1024 张固定线性/平面分割模式之一（`select_partition_2d`）。
   - 若块内两个不共线特征区域恰好与固定哈希分区表几何不一致，多分区也无法彻底消除混叠。
3. **Weight Grid Decimation（权重网格降采样与双线性填充）**：
   - 当块尺寸为 $6\times 6$（36 纹素）或 $8\times 8$（64 纹素）时，完整存储每纹素权重会耗尽比特预算。因此 `Block Mode` 允许权重网格尺寸 $(x_w, y_w) \le (b_x, b_y)$（例如 $6\times 6$ 常用 $4\times 4$ 或 $5\times 5$ 权重网格，$8\times 8$ 常用 $5\times 5$ 或 $6\times 6$）。
   - 解码时使用定点双线性插值（`init_decimation_info_2d`，4-bit 小数权重加和 `>> 4`）将 $(x_w, y_w)$ 还原到 $(b_x, b_y)$，这相当于对块内权重场施加了**低通空间滤波器**。
4. **Weight Quantization 与 Integer Sequence Encoding（BISE）**：
   - 权重（量化级数 $2\dots 32$）与颜色端点（量化级数 $6\dots 256$）采用基于 `trit`（$\log_2 3 \approx 1.585$ bit/符号）和 `quint`（$\log_2 5 \approx 2.322$ bit/符号）的混合进制打包（BISE），在固定 128 bit 内动态权衡「权重网格分辨率 vs 权重精度 vs 分区数 vs 端点精度」。
5. **Dual Plane（双平面）**：
   - 通过将权重预算拆半（`weight_count * 2`），允许 1 个选定通道（`plane2_component` $\in \{0,1,2,3\}$）使用独立权重网格插值。受限于 64 权重上限，双平面常伴随更粗的权重网格降采样或更低的权重量化级数，且 ASTC 协议禁止双平面与 4 分区同时使用。

### 关键区分：为什么 ASTC 不等于 PCA、低秩近似或单纯空间平滑？

| 抽象概念 | 单纯数学近似的假设 | ASTC 真实硬件格式的额外限制 |
|---|---|---|
| **块内 PCA / 秩-1** | 允许任意 $\mathbf{e}_0, \mathbf{e}_1 \in \mathbb{R}^4$ 构成的连续 1D 仿射直线 | 仅限有限线段 $[\mathbf{e}_0, \mathbf{e}_1] \subset [0,1]^4$；端点受 BISE 整数截断与 $[0,255]$ 包围盒限制 |
| **块内秩-2** | 任意 2D 子空间 | **Dual Plane** 仅允许**标准坐标轴对齐**的第 4 通道独立插值（而非任意斜平面！）；**2-Partition** 则要求两个 1D 线段在**空间上可被 `hash52` 分离** |
| **空间平滑 / TV** | 仅假设局部高频幅值小 | 若四通道沿**同一空间梯度变化**（例如清晰边缘但四通道共线性强），ASTC 可用 1 条线 + 2 分区近无损编码；反之即使空间梯度不大，若 4 个通道各自呈现相互正交的小振幅抖动，ASTC 仍会失真严重 |

---

## 2. 真实潜特征块与原始 PBR 贴图块的实测诊断

利用 [`ntc_lab/src/ntc_lab/codecs/astc_inspector.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/codecs/astc_inspector.py) 对 EXP-004 导出的真实 512² 特征纹理与原始 PBR 贴图在 ASTC $6\times 6$ 与 $8\times 8$ 下进行逐块解剖（每组跨 3 种代表性材质 `stone_paving070`、`composite_rusty_metal`、`ground_068` 取均值）。

### 2.1 结构指标与 ASTC 重建对比（ASTC 6×6，均值 across 3 材质）

| 纹理来源 | ASTC PSNR (dB) | 有效秩 $\exp(H(p))$ | 第1奇异能量比 $\sigma_1^2/\sum\sigma_i^2$ | 块内 TV | 1-Line 残差 | 2-Part 残差 | 权重降采样残差 | Dual-Plane 占比 | 1/2/3+ 分区占比 | 联合线性回归 $R^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `gt_albedo` (3ch+1) | **38.87** | 1.370 | 0.912 | 0.0254 | 0.00019 | 0.00008 | 0.00046 | 2.8% | 77.7 / 17.8 / 4.4% | 0.908 |
| `gt_normal` (3ch+1) | **36.39** | 1.763 | 0.734 | 0.0251 | 0.00070 | 0.00030 | 0.00046 | 52.1% | 90.5 / 7.8 / 1.7% | 0.952 |
| `gt_scalars_packed` | **39.32** | 1.596 | 0.846 | 0.0149 | 0.00017 | 0.00008 | 0.00021 | 22.2% | 90.9 / 8.7 / 0.4% | 0.871 |
| `fntc_quality_grid0` | **31.58** | **2.710** | **0.590** | 0.0370 | **0.00115** | 0.00062 | 0.00037 | 52.1% | 80.6 / 19.1 / 0.3% | **0.966** |
| `fntc_quality_grid1` | **31.80** | 2.385 | 0.677 | 0.0360 | 0.00110 | 0.00059 | 0.00046 | 35.1% | 74.6 / 24.8 / 0.6% | **0.963** |
| `fntc_perf_grid0` | **31.85** | 2.559 | 0.637 | 0.0390 | **0.00149** | 0.00082 | 0.00047 | 45.1% | 81.5 / 18.2 / 0.3% | **0.969** |
| `fntc_perf_grid1` | **31.38** | 2.281 | 0.706 | 0.0393 | 0.00122 | 0.00059 | 0.00050 | 28.0% | 63.8 / 35.6 / 0.6% | **0.925** |

### 2.2 ASTC 8×8 下对比（均值 across 3 材质）

| 纹理来源 | ASTC PSNR (dB) | 有效秩 | 第1奇异能量比 | 1-Line 残差 | Dual-Plane 占比 | 1/2/3+ 分区占比 | 联合 $R^2$ |
|---|---:|---:|---:|---:|---:|---|---:|
| `gt_albedo` | **35.80** | 1.364 | 0.915 | 0.00022 | 0.9% | 79.2 / 16.4 / 4.4% | 0.933 |
| `gt_normal` | **34.19** | 1.670 | 0.770 | 0.00081 | 33.2% | 87.6 / 11.1 / 1.3% | 0.952 |
| `gt_scalars_packed` | **36.69** | 1.607 | 0.847 | 0.00022 | 15.2% | 92.9 / 6.9 / 0.2% | 0.922 |
| `fntc_quality_grid0` | **30.17** | 2.771 | 0.586 | 0.00139 | 43.6% | 87.4 / 12.3 / 0.3% | **0.968** |
| `fntc_perf_grid0` | **30.11** | 2.601 | 0.626 | 0.00178 | 40.8% | 86.7 / 12.8 / 0.5% | **0.962** |
| `fntc_perf_grid1` | **29.56** | 2.370 | 0.687 | 0.00145 | 32.9% | 73.9 / 25.5 / 0.6% | **0.946** |

### 2.3 分材质差异与潜特征不可压缩性的直接数学原因

- **通道维度膨胀（4 个活跃正交通道 vs 实际 3 通道共线 PBR 块）**：
  在 `gt_albedo` 中，有效通道为 3 且 RGB 高度共线（第 1 奇异方向吸收 $91.2\%$ 块内方差，有效秩仅 $1.37$）。而在 `fntc_quality_grid0` 中，四个潜在通道几乎全满秩活跃（$\bar\sigma = [0.406, 0.274, 0.179, 0.103]$，有效秩高达 $2.71\text{--}2.98$），导致 `line1_residual` 为 `gt_albedo` 的 **6.1–7.8 倍**（`0.00115–0.00149` vs `0.00019`）。
- **高频材质下潜特征退化更剧烈**：
  在强高频 `stone_paving070` 上，`fntc_perf_grid0` 的 ASTC 6×6 PSNR 仅 **27.11 dB**（`effective_rank = 2.772`，`line1_residual = 0.00242`）；即使在高度规则的 `composite_rusty_metal` 上，`gt_albedo` 可达 **47.79 dB**，而 `fntc_quality_grid0` 仅 **37.93 dB**（低出近 **10 dB**）。
- **为什么 `fntc_perf_grid1`（半分辨率）比 `grid0` 分区更多却压缩 PSNR 更低？**：
  Grid 1 的 1 个 $6\times 6$ 块在空间上跨越相当于原图 $12\times 12$ 像素的跨度，空间相关性更低，迫使 `astcenc` 将 **35.6%** 的块分配给 2-Partition（而 Grid 0 为 18.2%），严重挤占色度端点量化精度，造成潜在空间 PSNR 反而低于 Grid 0（`31.38 dB` vs `31.85 dB`）。

---

## 3. 哪些局部统计量能预测真实 ASTC 块级压缩误差？（相关性 vs 因果性警示）

下表统计块级局部统计量与真实 ASTC 块级 MSE 的 Spearman 秩相关系数 $\rho$（ASTC 6×6，跨 3 种材质均值）：

| 局部统计量 | `fntc_perf_grid0` | `fntc_perf_grid1` | `fntc_qual_grid0` | `fntc_qual_grid1` | `gt_albedo` | `gt_normal` |
|---|---:|---:|---:|---:|---:|---:|
| **`line1_residual`（1-线段正交残差）** | **0.9736** | **0.9367** | **0.9669** | **0.9431** | 0.8906 | 0.8325 |
| **`part2_residual`（2-分区线段残差）** | **0.9508** | **0.9062** | **0.9521** | **0.9421** | 0.8621 | 0.8320 |
| **`spatial_tv`（块内空间全变分）** | **0.9571** | 0.8683 | **0.9432** | 0.9305 | 0.8895 | 0.8175 |
| `wgrid_decim_residual`（权重网格降采样残差） | 0.7923 | 0.4290 | 0.5429 | 0.6997 | 0.8165 | 0.7878 |
| `effective_rank`（归一化谱熵有效秩） | 0.1631 | 0.3480 | 0.0722 | 0.1176 | 0.1034 | 0.3033 |

联合线性模型（`[1, line1_residual, part2_residual, wgrid_decim_residual, spatial_grad_l2] -> astc_mse`）在全部 FNTC 特征网格上达到 **$R^2 = 0.925 \sim 0.969$**。

> **方法论警示（不得混淆相关性与因果性）**：  
> 1. 归一化 `effective_rank` 单独与绝对 ASTC MSE 几乎不相关（$\rho \approx 0.07\text{--}0.35$），因为近常数块只要叠加微弱量化噪声也会呈现接近满秩的归一化特征值比，而绝对误差极小。  
> 2. `line1_residual` 与 `spatial_tv` 高相关不直接证明“惩罚这些统计量即可提升最终材质画质”：高方差区域同时携带高频材质细节，若在训练期强行压低 `line1_residual` 或 `spatial_tv`，可能先抹除高频信息并增加预压缩重建误差（需在 M2 实验中以最终真实 ASTC 重建质量严格检验）。
