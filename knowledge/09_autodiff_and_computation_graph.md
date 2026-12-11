# 09 · 自动微分与计算图 (Autodiff & Computation Graph in EXP-003-C)

## 1. 数学定义

在单样本 \((x, y) \in [-1, 1]^2\) 上，Joint NTC（`Model D`）构成一条无环有向计算图（DAG）：

\[
\mathbf{x} \xrightarrow{\mathbf{g}(\mathbf{x}),\, w_{ab}} \mathbf{z} = \bigoplus_\ell \sum_{a,b\in\{0,1\}} w_{ab}^{(\ell)} \mathbf{G}_{i_0+b, j_0+a}^{(\ell)} \xrightarrow{\mathbf{W}^{(1)},\mathbf{b}^{(1)},\mathrm{ReLU}} \mathbf{h}^{(1)} \xrightarrow{\dots} \hat{\mathbf{y}} \xrightarrow{\frac{1}{C}\|\hat{\mathbf{y}}-\mathbf{y}\|_2^2} \mathcal{L}
\]

逆向自动微分（Reverse-Mode AD / 链式法则）按拓扑逆序传播伴随变量（梯度）：
1. **输出端误差灵敏度**：\(\bar{\mathbf{y}} = \frac{\partial \mathcal{L}}{\partial \hat{\mathbf{y}}} = \frac{2}{C}(\hat{\mathbf{y}} - \mathbf{y}) \in \mathbb{R}^C\)；
2. **逐层 MLP 反向传播**：对线性层 \(\mathbf{u} = \mathbf{W}\mathbf{a} + \mathbf{b}\)，有
   \[
   \bar{\mathbf{W}} = \bar{\mathbf{u}}\,\mathbf{a}^\top,\qquad \bar{\mathbf{b}} = \bar{\mathbf{u}},\qquad \bar{\mathbf{a}} = \mathbf{W}^\top \bar{\mathbf{u}}
   \]
   对 ReLU 门控 \(\mathbf{r} = \max(0, \mathbf{u})\)，\(\bar{\mathbf{u}} = \bar{\mathbf{r}} \odot \mathbb{I}[\mathbf{u} > 0]\)（死神经元截断梯度）；
3. **跨界面聚合**：\(\bar{\mathbf{z}} = \sum_{m=1}^M \frac{\partial \mathcal{L}_m}{\partial \mathbf{z}} \in \mathbb{R}^d\)，全部贴图的更新信号在此向量上发生线性叠加；
4. **网格分散回写（Scatter-Add）**：对每层仅 4 个活跃角点 \(\mathbf{G}_{i_0+b, j_0+a}^{(\ell)} \mathrel{\leftarrow} \text{Adam}\big(\mathbf{G}^{(\ell)}, w_{ab}^{(\ell)} \bar{\mathbf{z}}^{(\ell)}\big)\)。

## 2. 直观含义

正向计算回答“如何由空间坐标与存储参数推导出 PBR 材质向量”；反向传播则精确量化“为了把这 1 个像素的材质误差压低一点，**MLP 矩阵里的每一个突触权重**以及**网格中紧邻该 UV 的那 4 个角点特征**分别应该朝哪个方向挪动多少”。在 `EXP-003-C` 中，我们可以肉眼看清 Albedo、Normal、Roughness 各自产生的误差信号是如何沿着最后一层权重 \(\mathbf{W}^{(3)}\) 汇合进同一个潜向量梯度 \(\bar{\mathbf{z}}\)，并在同一轮 Adam 更新后协同拉近所有输出通道的预测值。

## 3. 在 NTC 中对应的具体环节

- **RTXNTC SDK v0.10.1 (`Optimizer.cu`, `RegressionKernels.h`)**：由于训练时采用大批次像素并行采样，多个像素在反传散射阶段可能同时落在同一个 Feature Grid 格点上，因此 SDK 在反向 kernel 中使用 CUDA `atomicAdd` 累计多像素梯度后由 Adam 更新器统一更新权重与网格。
- **EXP-003-C 教学追踪器**：以单像素样本完整冻结并记录 11 个阶段状态（从原始纹理像素、UV 转换、4 邻域特征、插值权重、潜向量、逐层张量、预测值、逐通道损失、MLP 梯度、网格角点梯度，直至一次 Adam 更新前后的参数变化与损失下降）。

## 4. 与其他知识节点的关联

- 综合串联了前置全部知识节点：[01 · 多通道表达](01_multi_channel_representation.md) → [06 · 可微网格插值](06_differentiable_grid_interpolation.md) → [04 · 潜在空间](04_latent_space.md) → [07 · 多输出 MLP](07_multi_output_mlp.md) → [08 · 多目标损失与梯度竞争](08_multi_objective_loss_and_gradient_competition.md)。

## 5. 对应源码位置

- `ntc_lab/src/ntc_lab/pbr_train.py`：`trace_single_iteration_model_d()`（完整实现 11 步前向/反向/Adam 更新审计）。
- `ntc_lab/tests/test_exp003.py`：`test_single_iteration_trace_math()`（校验双线性权重和为 1、手工插值一致及单步更新使该像素损失严格下降）。

## 6. 对应实验与交互入口

- **实验**：`EXP-003-C`（`exp003c_trace.json` 与 `fig11_exp003c_single_step_trace.png`）。
- **交互教学页面**：`ntc_explainer.html` 完整主链条 **PBR → UV → Grid → Bilinear → Latent → MLP → Recon → Loss → Backprop**，可在任意 UV 坐标实时执行全部 11 步真值推导与反传计算。
