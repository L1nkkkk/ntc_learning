# 07 · 多输出 MLP (Multi-Output Nonlinear Decoder MLP)

## 1. 数学定义

在 `Model D` 中，多输出 ReLU MLP 将 \(d = L \cdot C_{\mathrm{grid}}\) 维潜向量 \(\mathbf{z}\) 经过 \(D\) 层隐藏变换映射为全部 \(C\) 个材质通道预测：

\[
\mathbf{h}^{(0)} = \mathbf{z} \in \mathbb{R}^d, \qquad \mathbf{h}^{(k)} = \mathrm{ReLU}\big(\mathbf{W}^{(k)}\mathbf{h}^{(k-1)} + \mathbf{b}^{(k)}\big) \in \mathbb{R}^{W_{\mathrm{mlp}}},\quad k=1,\dots,D
\]
\[
\hat{\mathbf{y}} = \mathbf{W}^{(D+1)}\mathbf{h}^{(D)} + \mathbf{b}^{(D+1)} \in \mathbb{R}^C
\]

本实验固定默认 `head_depth = 2`（即 2 个隐藏层、3 个 `nn.Linear` 层，与原版 NTC 一致）。在 `Model C` 中，输入拼入 one-hot 贴图条件向量 \(\mathbf{e}_m \in \{0,1\}^M\) 构成条件多输出网络，输出截断至当前贴图通道数。每一层的参数量为：

\[
|\theta_{\mathrm{mlp}}| = (d+1)W_{\mathrm{mlp}} + (D-1)(W_{\mathrm{mlp}}+1)W_{\mathrm{mlp}} + (W_{\mathrm{mlp}}+1)C
\]

## 2. 直观含义

- **非线性条件合成器**：即便仅使用标准 ReLU（分片仿射超平面折叠，注意不含显式层间乘法，参见 `ERRATA.md §E-4`），两层隐藏层即可将低维潜在坐标空间分割为大量多面体线性区域（折纸划分），在不同区域对同一组特征 \(\mathbf{z}\) 施加截然不同的局部仿射组合——这相当于让网络自己学会“如果是红砖区域就输出红棕 + 低粗糙度 + 凹槽法线；如果是灰浆缝就输出浅灰 + 高粗糙度 + 陡峭边沿法线”。
- **输出层跨通道共享成本**：在 `Model D` 尾部，新增第 \(C+1\) 个输出通道只需在最后一层矩阵 \(\mathbf{W}^{(D+1)}\) 多增加一行 \(W_{\mathrm{mlp}}+1\) 个参数，其边际成本与总特征网格相比几乎可以忽略不计（< 1%）。

## 3. 在 NTC 中对应的具体环节

- **SIGGRAPH 2023 NTC (§4.2, Fig. 4)**：3 层隐藏/输出 MLP，宽度通常为 `64`（RTXNTC 仅支持 `64` 通道隐藏宽度配合 Cooperative Vector/Matrix `16x16` 矩阵分块乘加指令），前两层使用 **HGELU**（近似 GELU + clamp）或 **ReLU**，输出为全部 16 个打包纹理通道。
- **RTXNTC SDK v0.10.1 (`MlpDesc.h`, `InferenceConstants.h`, `tin_activation.h`)**：固定结构为 `Input -> Hidden0(64) -> Hidden1(64) -> Output(16)`，权重在训练后量化为 INT8（配合 scale/bias）并在片上寄存器/共享内存中直接执行推理。
- **EXP-003 教学简化模型**：使用全精度 fp32 `nn.Linear + ReLU` (`depth=2`)，`solve_width()` 自动依据剩余标量预算精确求解最宽隐藏维度 \(W_{\mathrm{mlp}}\)。

## 4. 与其他知识节点的关联

- 输入源自 [04 · 潜在空间](04_latent_space.md) 与 [06 · Feature Grid 的可微插值](06_differentiable_grid_interpolation.md)；
- 与独立解码器的参数权衡见 [05 · 参数共享](05_parameter_sharing.md)；
- 末层和隐藏层的共享权重 \(\mathbf{W}^{(k)}\) 直接承载了 [08 · 多目标损失与梯度竞争](08_multi_objective_loss_and_gradient_competition.md) 的联合反向梯度。

## 5. 对应源码位置

- `ntc_lab/src/ntc_lab/models/base.py`：`MLP` 类（`in_dim -> [width]*depth -> out_dim`）。
- `ntc_lab/src/ntc_lab/models/pbr_models.py`：`PBRModelA` / `B` / `C` / `D` 解码器构建与 `solve_width()` 预算对齐。

## 6. 对应实验与交互入口

- **实验**：`EXP-003-A` 中对比 `Model B`（独立 MLP）vs `Model D`（共享 MLP），剥离共享 MLP 本身的增益/损失。
- **交互教学页面**：`ntc_explainer.html` Step 6 **MLP Layer-by-Layer Tensor Expansion**，可展开每一层 `Linear` 与 `ReLU` 的张量维度 `[1, d] -> [1, W] -> [1, W] -> [1, C]`、ReLU 激活掩码与权重更新幅值。
