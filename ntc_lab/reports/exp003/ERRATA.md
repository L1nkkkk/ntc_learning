# EXP-003 单纹素追踪坐标约定勘误表（ERRATA）

> **声明**：本勘误文档为 EXP-004 Task 7 独立核查产物，独立存档于 `ntc_lab/reports/exp003/ERRATA.md`，**未修改、未覆盖**原始 `ntc_lab/reports/exp003/REPORT.md`、`exp003c_trace.json` 及任何已归档 EXP-003 代码与数据。

---

## 勘误摘要

| 编号 | 核查对象与位置 | 原文表述 | 核查结论与勘误说明 |
|---|---|---|---|
| **E3-1** | `ntc_lab/reports/exp003/REPORT.md:328`（§8.1 Step 2 表格） | `UV → 连续网格坐标（align_corners=False）` | **文本标签错误（无数值计算错误）**：EXP-003 全部训练代码、`exp003c_trace.json` 原始数值及交互式页面 JS 核均一致采用 **`align_corners=True`** 映射，不存在坐标扰动或采样实现错误；仅报告 §8.1 Step 2 误写为 `align_corners=False`。 |

---

## 1. 逐项源码与原始 Trace JSON 定量核查

核查样本：`exp003c_trace.json`（`stone_paving070`，`256×256×9`，采样像素 `(px=138, py=87)`）。

### 1.1 UV 与归一化坐标一致性
- 代码实现（`ntc_lab/src/ntc_lab/data/synthetic.py:pixel_grid`、`pbr_train.py:290-292`）：
  \[
  u = \frac{138 + 0.5}{256} = 0.541015625, \qquad v = \frac{87 + 0.5}{256} = 0.341796875,
  \]
  \[
  x = 2u - 1 = 0.08203125, \qquad y = 2v - 1 = -0.31640625.
  \]
- 与 `exp003c_trace.json:47-53` 记录值完全逐比特一致。

### 1.2 `FeatureGrid2D`、`pbr_train.py`、`exp003c_trace.json` 与 JS 核的连续网格坐标核对
1. **实际执行公式**（见 `ntc_lab/src/ntc_lab/models/grid.py:65,73`、`pbr_train.py:301`、`docs/explainer/exp003_lab.js:144-145`、`knowledge/06_differentiable_grid_interpolation.md:7`）：
   - 当 `use_grid_sample=true`（`exp003_pbr.yaml:41`）时，调用 `torch.nn.functional.grid_sample(..., mode="bilinear", padding_mode="border", align_corners=True)`；
   - 手动跟踪与 JS 核均执行：
     \[
     g_{\text{true}} = \frac{xy + 1}{2}(G_\ell - 1) = (u, v)\cdot (G_\ell - 1),
     \]
     其中 \(G_\ell \in \{16, 32, 64\}\)（该公式严格对应 **`align_corners=True`**，角点中心位于 `0` 与 `G_\ell - 1`）。
2. **若误用 `align_corners=False`**（即纹素中心公式 \(g_{\text{false}} = u \cdot G_\ell - 0.5\)），数值会显著偏离：

| 层级 | 网格分辨率 \(G_\ell\) | `exp003c_trace.json` 归档值 | `align_corners=True` 理论值 \(u(G_\ell - 1)\) | `align_corners=False` 理论值 \(u G_\ell - 0.5\) | 与 `F.grid_sample(align_corners=True)` 实测最大插值差 |
|---|---|---|---|---|---|
| Level 0 | `16` | `(8.115234375, 5.126953125)` | **`(8.115234375, 5.126953125)`** | `(8.15625, 4.96875)` | **`0.0`（逐浮点相等）** |
| Level 1 | `32` | `(16.771484375, 10.595703125)` | **`(16.771484375, 10.595703125)`** | `(16.8125, 10.4375)` | **`0.0`（逐浮点相等）** |
| Level 2 | `64` | `(34.083984375, 21.533203125)` | **`(34.083984375, 21.533203125)`** | `(34.125, 21.375)` | **`0.0`（逐浮点相等）** |

- 在 `align_corners=False` 下，`F.grid_sample` 会输出完全不同的四邻域权重与插值向量（例如 Level 2 输出变为 `[0.639840, -0.029298]`，而 trace 真实记录及 `F.grid_sample(align_corners=True)` 输出均为 `[0.609013, 0.465386]`）。
- **结论**：训练代码、单步跟踪脚本、`exp003c_trace.json` 与交互式教学页面 JS 数学核**四者完全一致且无任何坐标扰动或实现缺陷**；唯一错误是 `REPORT.md:328` 表格文字将 `align_corners=True` 误写成了 `align_corners=False`。

### 1.3 补充核查：`exp003_lab.js` 可视化标注与 `FNTC` 的区别
- `docs/explainer/exp003_lab.js:780-781` 在 Canvas 上将网格第 `k` 个节点中心画在 `(k + 0.5) / res * width`，故连续坐标 `gx` 对应像素位置 `(gx + 0.5) / res * width`（使 `gx = 0` 恰好落在最左格点方块中心、`gx = res - 1` 落在最右格点方块中心），与数学索引 `(gx, gy)` 视觉自洽，无偏移错误。
- **与 EXP-004 (FNTC) 的关键区别**：EXP-003 教学模型采用有界 `align_corners=True`（`padding_mode="border"`）；而原生 FNTC（`Core/Feature_Grid/sampling.py:18-46`）为配合硬件 Texture Wrap 平铺寻址，明确采用纹素中心循环填充的 **`align_corners=False`** 公式 `pos = remainder(uv, 1.0) * res - 0.5`（对应相邻纹素跨越右/下边界时环绕到 `0` 号纹素）。EXP-004 已在 `models/fntc.py` 中严格按此差异实现并通过双路单元测试校验。
