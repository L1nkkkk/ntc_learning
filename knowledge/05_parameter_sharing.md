# 05 · 参数共享 (Parameter Sharing: 2×2 Factorial Design)

## 1. 数学定义

将多通道神经表达的存储预算 \(B\)（标量数）分解为**空间特征网格参数 \(\theta_{\mathrm{grid}}\)** 与**非线性解码器参数 \(\theta_{\mathrm{mlp}}\)**，并构造严格的 \(2 \times 2\) 因子实验矩阵：

| 模型 | Feature Grid 参数 | 解码器 MLP 参数 | 参数总量约束 |
|---|---|---|---|
| **Model A** (`equal` / `prop`) | 独立 \(\{\theta_{\mathrm{grid}}^{(m)}\}_{m=1}^M\) | 独立 \(\{\theta_{\mathrm{mlp}}^{(m)}\}_{m=1}^M\) | \(\sum_m(|\theta_{\mathrm{grid}}^{(m)}|+|\theta_{\mathrm{mlp}}^{(m)}|) \le B\) |
| **Model B** (`shared grid`) | **共享** \(\theta_{\mathrm{grid}}\) | 独立 \(\{\theta_{\mathrm{mlp}}^{(m)}\}_{m=1}^M\) | \(|\theta_{\mathrm{grid}}| + \sum_m|\theta_{\mathrm{mlp}}^{(m)}| \le B\) |
| **Model C** (`shared MLP`) | 独立 \(\{\theta_{\mathrm{grid}}^{(m)}\}_{m=1}^M\) | **共享**条件 \(\theta_{\mathrm{mlp}}(\cdot, \mathbf{e}_m)\) | \(\sum_m|\theta_{\mathrm{grid}}^{(m)}| + M^2_{\mathrm{buf}} + |\theta_{\mathrm{mlp}}| \le B\) |
| **Model D** (`joint NTC`) | **共享** \(\theta_{\mathrm{grid}}\) | **共享**多输出 \(\theta_{\mathrm{mlp}}\) | \(|\theta_{\mathrm{grid}}| + |\theta_{\mathrm{mlp}}| \le B\) |

由此可严格分离两个正交共享因子的净贡献：
- **空间网格共享主效应**：\(\Delta_{\mathrm{grid}} = \mathrm{PSNR}(B) - \mathrm{PSNR}(A_{\mathrm{prop}})\) 及 \(\mathrm{PSNR}(D) - \mathrm{PSNR}(C)\)；
- **解码器共享主效应**：\(\Delta_{\mathrm{mlp}} = \mathrm{PSNR}(C) - \mathrm{PSNR}(A_{\mathrm{prop}})\) 及 \(\mathrm{PSNR}(D) - \mathrm{PSNR}(B)\)。

## 2. 直观含义

当存在 \(M=5\sim 6\) 张贴图时，如果像 `Model A` 那样为每张图独立分配 \(B/M\) 或按通道比例配额预算，**每个单图网格分辨率或特征通道数被迫大幅缩水**；而且 \(M\) 个独立 MLP 各自占用一笔偏置和隐藏层权重。
- **共享 Feature Grid**（`Model B/D`）将全部空间参数汇聚到一张更高分辨率、更高维度的网格上，所有贴图共用同一套空间边界定位特征（“这里是一条垂直砖缝”只需在网格中存储一次，不必在 Albedo、Normal、Roughness、AO、Height 里各自重复存 5 遍）。
- **共享 MLP**（`Model C/D`）在相同解码器预算下获得更宽的隐藏层、并减少冗余权重；但当它没有共享特征网格（`Model C`）时，仅凭输入末尾的 one-hot 贴图标识 \(\mathbf{e}_m\) 去硬切分同一网络表征，可能产生严重的网络容量竞争。

## 3. 在 NTC 中对应的具体环节

- **SIGGRAPH 2023 NTC (§4.1–§4.3)**：完全采用 **Model D 范式**——每个 Mip 组共享一组高低分辨率 Feature Grid，整套材质（全部 16 通道以内）共享唯一一个 2 隐藏层 MLP 解码器，并在同一套材质的所有纹理通道上端到端联合优化。
- **EXP-003 实验对照**：通过固定与实际模型一致的总 fp32 标量预算 \(B\)，首次在可控受控条件下回答“NTC 的联合优势究竟来自共享 Grid 还是共享 MLP”。

## 4. 与其他知识节点的关联

- 共享空间参数的载体详见 [04 · 潜在空间](04_latent_space.md)；
- 共享参数同时承受来自多张贴图的梯度叠加，导致了 [08 · 多目标损失与梯度竞争](08_multi_objective_loss_and_gradient_competition.md) 中的梯度冲突与协同。

## 5. 对应源码位置

- `ntc_lab/src/ntc_lab/models/pbr_models.py`：`PBRModelA`、`PBRModelB`、`PBRModelC`（含显式注册的 `cond_bank` 缓冲区计入存储）、`PBRModelD` 与 `_allocate_sub_budgets()`。

## 6. 对应实验与交互入口

- **实验**：`EXP-003-A`（`rd_summary.csv`, `factorial_gains.csv`）与 `fig06_factorial_decomposition.png`。
- **交互教学页面**：`ntc_explainer.html` 中的 **Model A (独立) vs Model D (联合)** 同预算实时对比面板。
