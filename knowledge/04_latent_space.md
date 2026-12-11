# 04 · 潜在空间 (Latent Representation Space)

## 1. 数学定义

对于给定空间坐标 \((x, y) \in [-1, 1]^2\)，特征网格采样构造一个中间潜向量映射 \(\mathcal{E}_\theta: [-1, 1]^2 \to \mathbb{R}^d\)，将其映射为多分辨率拼接的潜在表示：

\[
\mathbf{z}(x, y) = \bigoplus_{\ell=0}^{L-1} \mathrm{Bilinear}\big(\mathbf{G}^{(\ell)}, \mathbf{g}^{(\ell)}(x, y)\big) \in \mathbb{R}^{d}, \qquad d = L \cdot C_{\mathrm{grid}}
\]

随后解码器 \(\mathcal{D}_\phi: \mathbb{R}^d \to \mathbb{R}^C\) 将该 \(d\) 维潜向量映射至 \(C\) 个材质通道预测 \(\hat{\mathbf{y}} = \mathcal{D}_\phi(\mathbf{z})\)。这里 \(\mathbf{z}\) 是所有被联合表达的材质属性之间的**信息瓶颈（Information Bottleneck）**——在 `Model D` 中，像素 \((x, y)\) 的 Albedo、Normal、Roughness、AO、Height 必须全部由同一个 \(d\) 维向量 \(\mathbf{z}(x, y)\) 联合编码。

## 2. 直观含义

- 潜在向量 \(\mathbf{z}\) 的每一个分量**没有预先指定的物理含义**（第 0 维既不是 Red 也不是 Roughness），它是在端到端反传优化中自发形成的“材质局部状态密码”。
- 当材质局部呈高度有序纹理（如砖块 vs 灰浆、铁锈 vs 漆面）时，潜在空间只需用少数维度编码“当前处于哪种材质子类型 + 局部微扰相位”，其余信息由共享 MLP 解码为对应的 RGB、法线斜率与粗糙度。
- 反之，若各个通道空间完全独立（如 `ctrl_indep_matched`），潜在空间必须同时塞入互相无关的独立变化自由度，从而迫使各属性竞争有限的潜在维度 \(d\)。

## 3. 在 NTC 中对应的具体环节

- **SIGGRAPH 2023 NTC (§4.1)**：采用两个不同空间分辨率的潜在特征网格（高分 Grid \(G_{\mathrm{high}}\) 存局部高频，低分 Grid \(G_{\mathrm{low}}\) 经邻域多点采样拼出扩展潜向量输入 MLP）。
- **RTXNTC SDK v0.10.1 (`FeatureGridDevice.h`, `InferenceConstants.h`)**：潜向量从高/低两级量化整数网格采样并与位置编码（三角波 sin/cos）拼接后，打包进 `NTC_MLP_INPUT_CHANNELS`（16 的倍数，16–64 维），写入 `mlpInput` 送入 Cooperative Vector/Matrix MLP。
- **EXP-003 教学简化模型 (`Model D`)**：以 1–3 层双线性 `FeatureGrid2D` 产生拼接潜向量 \(\mathbf{z} \in \mathbb{R}^{L \cdot C_{\mathrm{grid}}}\)，暂不引入高低分异步采样与 QAT 量化，以纯粹隔离联合潜在空间本身的效果。

## 4. 与其他知识节点的关联

- 潜向量 \(\mathbf{z}\) 的几何构造由 [06 · Feature Grid 的可微插值](06_differentiable_grid_interpolation.md) 完成；
- 潜空间的利用率直接决定 [05 · 参数共享](05_parameter_sharing.md) 能否节省存储，并受到 [08 · 多目标损失与梯度竞争](08_multi_objective_loss_and_gradient_competition.md) 中各贴图对 \(\partial \mathcal{L}_m / \partial \mathbf{z}\) 梯度方向一致性的直接制约。

## 5. 对应源码位置

- `ntc_lab/src/ntc_lab/models/pbr_models.py`：`PBRModelB` 与 `PBRModelD` 中的共享 `self.grid(coords)` 输出潜向量 `z`。
- `ntc_lab/src/ntc_lab/pbr_train.py`：`trace_single_iteration_model_d()` 记录的 `step_5_interpolated_latent` 与 `step_9_grad_latent_by_map`。

## 6. 对应实验与交互入口

- **实验对比**：`EXP-003-A` 中 `Model B/D`（共享潜在空间）vs `Model A/C`（独立网格）。
- **交互教学页面**：`ntc_explainer.html` Step 5 **Latent Vector (`z`)**，可实时查看任意 UV 处各层插值拼接出的完整潜在向量数值条及每张贴图传回 \(\mathbf{z}\) 的分项梯度。
