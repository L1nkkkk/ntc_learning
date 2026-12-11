# FNTC 技术资料核查、源码差异对照与 EXP-004 复现边界

> 本文档在深入核查以下一手源码与工程文档的基础上整理，明确区分**博客正文（理论/方案叙述）**、**博客示例 Shader（HLSL 伪代码/参考实现）**、**官方训练仓库 `third_party/NeuralTextureTraining`（`FNTC` 分支）源码**以及 **EXP-004 `ntc_lab` 复现模型**四者之间的异同，所有源码位置均附精确文件路径与行号。

---

## 0. 核查版本记录

| 来源 | 地址 / 路径 | 版本 / 提交 / 发布时间 |
|---|---|---|
| **原作者技术博客** | `https://www.cnblogs.com/KillerAery/p/19284313` (*Fast Neural Texture Compression*, KillerAery) | 发布时间 `2025-11-28`（本地归档核查于 `2026-12`） |
| **官方训练仓库** | `third_party/NeuralTextureTraining/` (`https://github.com/JackFishxxx/NeuralTextureTraining/tree/FNTC`) | 分支 `FNTC`，commit **`4dda4c2`** (`[Fix] Align SR base compression with baseline material formats`) |
| **官方 ASTC 编码器** | `https://github.com/ARM-software/astc-encoder` (`astcenc`) | **`v5.3.0`**（Windows x64 AVX2 官方二进制：`tools/astcenc/astcenc-5.3.0-windows-x64/bin/astcenc-avx2.exe`，实测 `-version` 输出 `astcenc v5.3.0, 64-bit avx2+popcnt+f16c`） |
| **实验平台** | `ntc_lab`（EXP-004） | 复用 EXP-003 真实 CC0 1.0 PBR 材质（不修改 EXP-001/002/003 代码与归档） |

---

## 1. 四源逐项对比总表（博客正文 vs 博客 Shader vs FNTC 训练源码 vs EXP-004）

| 技术维度 | 博客正文（`p/19284313`） | 博客示例 Shader（L285–315） | 官方源码 `NeuralTextureTraining@4dda4c2` | EXP-004 `ntc_lab` 复现实现 |
|---|---|---|---|---|
| **Feature Grid 数量与分辨率** | 2 张 `R8G8B8A8` 特征纹理（8 维）：**Quality** 两张全分辨率；**Performance** 全分辨率 + 半分辨率（L199–223） | 2 张 `Texture2D` `FeatureTexture0/1`（共 8 维）硬件双线性/各向异性采样（L287–289） | `config_mobile.yaml:23-32`：2 张 `1024`×`1024` `astc6x6`（每张 `4` 特征）；`config_pc.yaml:23-32`：2 张 `1024` `BC1`（主网格附加 `feature_gradient_count: 4`） | **Task 1–4 忠实复现公开基线**：2 张 4 通道特征纹理；`Quality = (H,W)+(H,W)`、`Performance = (H,W)+(H/2,W/2)` |
| **采样与寻址** | 双线性 / 各向异性硬件采样，Wrap 平铺 | `Texture2DSample(FeatureTexture0/1, Sampler, UVs)` | `Core/Feature_Grid/sampling.py:18-46`：texel-center `uv = (x+0.5)/W`，`pos = uv*res - 0.5`，1-texel `circular` 环绕填充后双线性插值（Wrap repeat） | 与 `sampling.py` 完全一致的 **texel-center circular repeat bilinear**（`index_select` 确定性 CUDA 实现，单元测试与 `F.pad(circular)+grid_sample` 误差 `< 1e-6`） |
| **位置编码（PE）** | 砍掉三角波位置编码以减轻移动端 ALU 负载（L190–194） | 无位置编码 | `config_mobile.yaml:45` & `config_pc.yaml:45`：`n_frequencies: 0`（`TiledPositionalEncoding` 输出 `0` 维） | 不使用位置编码（`0` 维） |
| **解码器结构** | 单层矩阵乘法 **`8 → 9`** + Bias（L183–186） | `8 → 9` 矩阵向量乘 + Bias：`for i in 0..8: dot(...) + Network[BaseIndex+2]`（L291–304） | **`config_mobile.yaml:106-109` & `model.py:191-201`**：`n_hidden_layers: 0`（`CutlassMLP` 设 `activation: None`）；因 `tcnn` 忽略 `use_bias`，代码显式拼接 `mip_encoding(1) + constant_one(1)`，输入共 **`8+2=10` 维**（padded 至 16），另加 `decoder_output_bias`；**`config_pc.yaml:106-109`** 实际演化为 1 隐藏层 `32` 神经元 `LeakyReLU` + `SR base` + `Tile CNN` + 多阶段训练 | **Task 1/3/4 严格对齐单层轻量解码器**：`nn.Linear(8, C_out)`（`8 → 9` 或原生 `10` 通道材质 `8 → 10`，无隐藏层，带独立 `bias`）；**Task 2** 专项消融 `Affine / LeakyReLU / Hard-GELU / Hard-Swish / EXP-003 ReLU MLP` |
| **输出激活函数** | **Hard-Swish**：`x * clamp((x+3)/6, 0, 1)`，MAD 优化 `x * saturate(x/6 + 0.5)`（L234–243, L271–281） | **Leaky ReLU**（`Output[i] = x - 0.99f * min(x, 0.0f)`，即 `negative_slope=0.01`，L303–304）——**与正文矛盾！** | `config_mobile.yaml:14` & `model.py:218-243`：`output_activation: hard_swish`（仅支持 `hard_swish / hard_gelu / leaky_relu`；若启用残差 SR 则禁用输出激活） | 主线使用 **Hard-Swish**；并在 **Task 1 差异验证**与 **Task 2 消融**中显式对比 `Hard-Swish` vs `LeakyReLU(0.01)` vs `Hard-GELU` vs `Affine` |
| **特征值域与 8-bit 量化** | 8-bit `R8G8B8A8` 存储，围绕零点对称，正文提及未固定死端点公式（L199–205） | 读取 `[0,1]` 纹素后 **`- 0.5f`** → 值域 **`[-0.5, +0.5]`**（步长 `1/255`，0 不在量化格点上，L288–289） | **`feature_grid.py:89-124`**：`qbits=8 (N=256)` 时 `quant_min = -(N-1)/(2N) = -255/512 = -0.498046875`，`quant_max = +0.5`，步长 `1/256`；导出 `u = (x - quant_min)*256/255` 映射为 `0..255` 整格点；还原 `round(u*255)/256 + quant_min`（实际格点对称落于 `[-255/512, +255/512]`） | 默认采用源码精确双射公式（`[-255/512, +0.5]`, `step=1/256`），并在 **Task 1 差异验证**中对比博客 Shader `u - 0.5`（偏差约 `1/512 ≈ 0.00195`） |
| **QAT 与边界约束** | 噪声模拟量化 + 边界约束（L163–164） | 无（仅推理端） | `model.py:273-279, 470-491` & `feature_grid.py:188-199`：均匀加性噪声 `(rand-0.5)*(1/256)*mult`，余弦退火 `1.0 → 0.25`（前 10% warmup），STE 量化；每步 `clamp_[quant_min, quant_max]`；每 16 步对边缘/四角做 wrap 平均约束 | 完整复现：余弦退火加性均匀噪声（`1.0 → 0.25`, `warmup=10%`）+ STE 量化 + 每步参数裁剪 + 每 16 步 wrap 边界平均；**Task 3** 另加“无 QAT 训练”对照以剥离 QAT 对 RGBA8/ASTC 失真的贡献 |
| **输出通道与颜色/法线约定** | `9` 通道：`Albedo(3) + Normal XYZ(3) + Roughness(1) + AO(1) + Metallic(1)`（L186, L308–313） | 同上 `9` 通道，直接 `*2-1` 转法线，未写 `[0,1]` 裁剪与单位化（L308–313） | `dataset.py:162-209, 338-340`：规范布局 `11` ch（`xyz` 法线）或 `10` ch（`xy` 法线）：`diffuse(3)+normal(3/2)+R(1)+O(1)+M(1)+S(1)+D(1)`，缺失通道填 `0`；diffuse 用 **`pow(2.2)`** 转线性；`config_mobile.yaml` 用 `normal_encoding: xy` | **不人为补假通道**：复用 EXP-003 真实 9 通道材质（`albedo(3)+normalGL_xyz(3)+R+AO+H`，严格 9 ch）与完整 10 通道金属材质（`metal_plates013`，native 10 ch）；保持与 EXP-003 一致的 IEC sRGB 评测与 OpenGL NormalGL 约定 |
| **损失权重与超像素采样** | 联合 L2 重建损失 | — | `dataset.py:182-188` (`1.0 / 0.8 / 0.3`) vs `configs.py:309-316` (`1.0 / 0.5 / 0.5`)；`config_mobile.yaml:18-20` 开启 `subpixel_sampling` (`ratio=0.5, jitter=0.5`)，`dataset.py:151-157` 用 `[0,1]` 直通截断（`bounded.detach() + (v - v.detach())`） | 主对比沿用 `uniform_channel` L2（与 EXP-003 及 Task 2 公平可比）+ `subpixel_sampling` 选项；并在 **Task 1 差异验证**专门对照源码加权损失与无裁剪输出 |
| **Mipmap 处理方式** | Mip0 存储于 `RGBA8`/ASTC 特征纹理，硬件三线性/各向异性采样直接过滤特征（L207–213, L246–254） | 硬件采样自动算梯度与 trilinear mip | `config_mobile.yaml:17` & `config_pc.yaml:17` 均设 `mip0_only: true`（`n_levels=1` 折叠成单级网格），**训练与导出均不含多级网络 mipmap**；而 `dataset.py:137-139` 在高分辨率监督时明确注释 *"The four output values, rather than latent features, interpolate"*，`dataset.py:446-494` 对 GT 采用逐级 `bilinear antialias` + 法线单位归一化构建 mip 链 | **Task 4** 系统验证“先解码邻近纹素再过滤材质” vs “先过滤/Mip 降采样特征纹理再单次解码”在亚像素双线性、硬件三线性与 Mip 0–4（FP32 / RGBA8 / 真实 ASTC mip）上的定量差异与几何非线性误差 |
| **ASTC / 导出格式** | 导出特征纹理（ASTC4×4/6×6）+ `network_data.npz` | — | `compression.py:183-204` & `serialization.py:180-216`：导出 `feature_grid_i.astc`（16B 头 + ASTC 载荷，**`-cl` 线性 LDR 编码**，严禁 `-cs` sRGB）与 `network_data.npz`（含 `network` 权重、`decoder_output_bias`、`latent_color_space="linear_unorm"` 等） | **Task 3** 严格按 `FP32 → RGBA8 → ASTC 4×4 → ASTC 6×6 → ASTC 8×8` 使用真实 `astcenc-avx2.exe -cl/-dl` 落盘导出，再完全重新加载磁盘字节重建并统计精确字节分解 |

---

## 2. 经核查发现的关键源码细节与不一致记录

1. **博客正文（Hard-Swish）与博客 Shader 代码（Leaky ReLU + 变量命名错位）不一致**：
   - 博客在“激活函数”一节（L234–281）明确论证选用 `Hard-Swish` 并给出 `MAD` 优化指令 `x * saturate(x/6 + 0.5)`，这与官方 `config_mobile.yaml:14` 和 `model.py:218-243` 一致。
   - 但同一篇博客紧随其后的 HLSL 示例（L299–304）实际写出的是 `Output[i] = x - 0.99f * min(x, 0.0f)`（即斜率 `0.01` 的 `Leaky ReLU`），且在声明 `SampledFeatures0/1`（L288–289）后在循环体误写成了 `SampledFeatures1/2`（L299–300）。
   - 更微妙的是数学范围差异：`Hard-Swish(x)` 在 `x = -1.5` 处取得极小值 `-0.375`（负向轻微下冲），在 `x ≥ 3` 时恒等输出 `x`（可超过 `1.0`），因此**必须配合输出端 `[0, 1]` 截断**（`dataset.py:151` 训练期使用 STE `[0,1]` clamp、推理期 `reconstruction.py:34,43` 硬截断到 `[0,1]`），否则越界输出会扭曲材质物理范围与法线单位化结果。

2. **`NeuralTextureTraining` 中 `config_mobile.yaml` 与 `config_pc.yaml` 的分支演化差异**：
   - 博客中描述的轻量方案（`8→9` 单层解码器、无 PE、无超分、ASTC 特征纹理）主要对应仓库中的 **`config_mobile.yaml`**（`n_hidden_layers: 0`, `output_activation: hard_swish`, `feature_grid_configs: 2× astc6x6`, `super_resolution_enable: false`, `material_cnn_enable: false`）。
   - 而仓库默认配置 **`config_pc.yaml`** 已演进为面向 PC 的重型管线：1 隐藏层 `32` 神经元 `LeakyReLU` MLP + 显式输入恒定偏置通道（`+2` 维）+ `BC1` 特征网格 + `4` 邻域空间差分（`feature_gradient_count: 4`）+ `512²` 常规压缩残差超分基座（`super_resolution_enable: true`）+ 后处理 `MaterialCNN` + 四阶段多步训练。
   - 为严格忠实于 EXP-004 研究目标（“先复现公开基础 FNTC 方案、暂不引入原创或额外高阶改进”），本轮复现以 **公开基础 FNTC（对应博客主方案 + `config_mobile.yaml` 单层核心）** 为核心，所有与 `config_pc.yaml` 或 `model.py` 细节（如 `+2` 偏置输入 vs PyTorch 显式 `bias`、QAT `[-255/512, 0.5]` vs Shader `-0.5`）的差异均在文档与 Task 1 中独立隔离验证。

3. **8-bit 特征值域映射的 `1/512` 细微偏差（`feature_grid.py` vs Shader `u - 0.5`）**：
   - `Core/Feature_Grid/feature_grid.py:89-124` 对 `qbits=8`（`N=256`）定义：
     $$\text{quant\_min} = -\frac{255}{512} = -0.498046875, \quad \text{quant\_max} = +0.5, \quad \Delta = \frac{1}{256}.$$
     `feature_to_unorm(x)` 计算 `clamp((x - quant_min) * 256 / 255, 0, 1)`，将第 $k \in \{0,\dots,255\}$ 个训练格点 $x_k = \text{quant\_min} + k/256$ **无损双射**为 $u_k = k/255$（即 uint8 值 $k$）。
   - 若解码侧按源码 `unorm_to_feature(u) = round(u*255)/256 + quant_min` 还原，则零点落在 $k=127.5$ 两侧对称值 $\pm 1/512$ 上；而博客 Shader 直接写 `Sampled - 0.5f` 等价于 $u_k - 0.5 = k/255 - 0.5$，在 $k=0$ 处为 $-0.5$、$k=255$ 处为 $+0.5$，两者存在最大 $1/512 \approx 0.001953$ 的偏置缩放差（约 $0.39\%$ 满量程）。

4. **ASTC 编码线性数值刚性约束（`Common/Block_Compression/astc.py:67-90`）**：
   - 潜在特征张量不是人类感知图像，亦非 sRGB 色彩或切线法线，源码严格调用 `astcenc -cl <src.png> <dst.astc> <block> -<quality>`（`-cl` 表示 Linear LDR 无权重均匀四通道误差度量）。
   - 若误用 `-cs`（sRGB 编码，暗部与亮部非线性加权 + 解码期施加 sRGB→Linear 幂律）或法线编码参数，将破坏解码器期望的线性潜在空间分布。Task 3 将在单元/消融检验中实证该失真量级。

---

## 3. EXP-004 复现口径与科学约束声明

1. **数据集严谨性**：优先使用 EXP-003 中具备**原生完整 9 通道**（`albedo(3) + normalGL_xyz(3) + roughness(1) + ao(1) + height(1)`）的真实 CC0 材质：`ground_068`、`stone_paving070`、`brick_092`、`fabric_084`、`composite_rusty_metal`（共 5 组，原始分辨率均 $\ge 1024^2$）；另纳入含真实金属度通道的 `metal_plates013`（原生 `10` 通道，`8 → 10` 解码器）。**绝不为 8 通道材质（`wood_098`、`leather_037`）人为补充零通道或假属性通道来凑 `8 → 9`**。
2. **闭环真资产验证**：Task 3 中 Stage 1–5 的每一阶段必须把特征纹理（`.npy` / `.png` / `.astc`）与解码器（`.npz`）真正序列化写入磁盘，再由独立加载函数从磁盘文件读回并调用 `astcenc-avx2.exe -dl` 真实解码重建，**严禁在内存里直接拿训练态参数替代导出解码结果**。
3. **不引入原创 ASTC 感知训练**：本阶段（EXP-004）仅使用标准训练 / 8-bit QAT 训练得到的模型，直接评估其经历 `RGBA8` 与 `ASTC 4×4 / 6×6 / 8×8` 二次块压缩后的表现，从而精确分离“RGBA8 标量量化损失”与“ASTC 空间块压缩损失”，为后续研究确立诚实基线。
4. **理论运算量 vs 真实 GPU 耗时**：Task 2 同时报告精确单纹素 MACs / FLOPs 与实测 CUDA 训练/推理耗时（`torch.cuda.synchronize()`），并实证说明在极小 `8→9` 解码器上，GPU 耗时由特征采样带宽、内存事务与内核启动开销主导，**绝不能将 FLOPs 比例直接等同于真实 GPU 延迟**。
