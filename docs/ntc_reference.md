# 原版 NTC 论文与 NVIDIA RTXNTC SDK 技术对应参考

> 本文档整理自以下一手资料，并严格区分**原版论文算法（SIGGRAPH 2023）**、**NVIDIA RTXNTC SDK v0.10.1 Beta 工程实现**与**EXP-003 教学简化模型（`ntc_lab`）**三者之间的边界：
>
> 1. **原版论文**：Karthik Vaidyanathan, Marco Salvi, Bartlomiej Wronski, Tomas Akenine-Möller, Pontus Ebelin, Aaron Lefohn. *Random-Access Neural Compression of Material Textures*. ACM Transactions on Graphics (SIGGRAPH 2023) / arXiv:2305.17105v1 (`2023-05`)。
> 2. **NVIDIA RTXNTC SDK**：`third_party/RTXNTC/`（`RTX Neural Texture Compression (NTC) SDK v0.10.1 BETA`，核心库 `libraries/RTXNTC-Library/`，submodule commit `a8dca629c51708273560c08e9df771a49011`，API 接口版本 `InterfaceVersion = 0x25'12'15'00`）。
> 3. **NVIDIA 官方 NTC 文档**：`third_party/RTXNTC/README.md`、`docs/SettingsAndQuality.md`、`docs/TextureSetFile.md`、`docs/integration/Compression.md`、`docs/integration/InferenceOnSample.md`。
> 4. **教学参考实现（FNTC，仅作对照背景）**：`third_party/NeuralTextureTraining/`。

---

## 1. 原始材质纹理如何组织为多通道数据

### 1.1 论文定义（Section 4, Fig. 2）
- 论文将同一材质的多个 PBR 贴图（如 Diffuse/Albedo、Normal、ARM [AO/Roughness/Metalness]、Displacement 等）在统一 UV 空间与空间分辨率下打包为一个**三阶张量** \(T \in \mathbb{R}^{w \times h \times c}\)（论文 §4 第 1 段），且所有 mip 层级 \((w_j, h_j)\) 沿通道维拼接成 \(T_j \in \mathbb{R}^{w_j \times h_j \times c}\)（论文 Appendix I Eq. (1)）。
- 算法本身**不对通道语义作先验假设**（论文 §4 第 1 段）：任意通道顺序（例如法线放第 0–2 通道或第 3–5 通道）都不改变压缩算法结构，唯一的硬性几何约束是**同一 TextureSet 内各贴图必须具有相同的宽与高**（论文 §4 第 1 段、§7.2 "Uniform Resolution"）。
- 传统块压缩受限于单张纹理最多 4 个通道（论文 §1），现代渲染器通常超过 4 个通道；NTC 将多张贴图合并后联合编码，允许通道数在 3–12（论文 §6.1）乃至最多 16 通道（SDK）。

### 1.2 RTXNTC SDK v0.10.1 工程组织
- **通道上限与对齐**（`libraries/RTXNTC-Library/include/libntc/shaders/InferenceConstants.h:22-24`、`src/TextureSet.cpp:85-86`）：
  - `NTC_MAX_CHANNELS = 16`、`NTC_MAX_MIPS = 16`、`NTC_MAX_NEURAL_MIPS = 8`。
  - `TextureSet::Initialize` 将通道数向上舍入到偶数：`m_desc.channels = (m_desc.channels + 1) & ~1`（`TextureSet.cpp:86`），以便后续使用 `half2` 进行双通道向量化读写。
- **物理存储布局（Pitch-Linear + 通道对交错）**（`src/RegressionKernels.h:35-44`、`src/TextureSet.cpp:88-104`）：
  - 参考图像按 mip 连续存放在 `m_textureData`（`half` 类型）。
  - 单像素按“一对通道 (`half2`) 交错、行内按通道对展开”寻址：
    - `GetPixelBaseAddress(x, y, W, C) = y * W * C + x * 2`
    - `GetChannelAddress(base, ch, W) = base + (ch & ~1) * W + (ch & 1)`
    - 即同一步长下 `ch` 与 `ch ^ 1` 紧邻存放，使得 `*(const half2*)` 能一次加载两个通道。
- **纹理元数据与通道映射**（`docs/integration/Compression.md:53-91`、`docs/TextureSetFile.md:80-100`）：
  - 每个语义贴图注册为一个 `ITextureMetadata`（JSON schema 中 `textures[]`），记录 `firstChannel`、`numChannels`（1–4）、`rgbColorSpace` / `alphaColorSpace`（`Linear` / `sRGB` / `HLG`）和目标转码 `bcFormat`。
  - 默认 `ntc-cli` 在 `WriteChannels` 时将 `UNORM8` 的 sRGB 漫反射贴图以 `dstRgbColorSpace = sRGB` 写入内部参考存储，而 HDR `FLOAT32` 转换为 `HLG`（`tools/cli/NtcCommandLine.cpp:1203-1208`、`docs/SettingsAndQuality.md:20-26`）。

---

## 2. 不同材质通道如何共享潜在特征

### 2.1 论文原理（Section 3, Fig. 3, Section 4）
- **跨通道相关性动机**（论文 §3, Fig. 3）：在 20 组真实材质统计上，多通道拼接张量按通道展开做 SVD 后奇异值迅速衰减，表明 Albedo、Normal、Roughness、Height 等之间存在强烈的空间结构耦合（既有真实物理相关性如反照率与镜面反射率负相关、高度/法线几何梯度关联，也有美术制作时的分层遮罩复用 [51]）。
- **解耦空间拓扑与输出语义**（论文 §4, Fig. 4）：NTC 不为每个贴图单独建特征网格，而是让**所有通道共享同一套空间多分辨率潜在特征金字塔** \(\{F^j = (G^j_0, G^j_1)\}\)。一个低维潜在向量 \(z(u,v)\) 同时编码“该处是什么局部材质微结构”，随后由**一个跨全 mip 与全通道共享的非线性 MLP 解码器**将同一 \(z(u,v)\) 映射到全部 \(c\) 个物理通道。
- **与“独立单图神经网络”的核心差异**（论文 §7.1 Table 5）：在固定压缩包大小（固定潜在特征规模）下，将 Paving Stones 从 1 通道增加到 9 通道（BPPC 从 2.19 降到 0.244），平均 PSNR 在 3 通道以上稳定在 ~28.2–29.6 dB，并未因通道数线性增加而崩塌——这直接依赖通道间的共同空间结构与网络权重摊销（但代价是反序列化/着色必须一次解码全部通道，见 §7.1 "Decompression of All Channels"；若某些通道完全无关或未对齐，则会出现特征串扰/细节泄漏，见 §7.2 & Fig. 12c-d、`docs/SettingsAndQuality.md:5-6`）。

### 2.2 SDK 中的通道共享与逐通道归一化
- **共享同一 `FeatureGrid` 与单一 `MLP`**（`src/RegressionKernels.h:189-203`、`src/TextureSet.cpp:1260-1299`）：一次采样 `highResFeatureGrid.Sample` + `lowResFeatureGrid.Sample` + 位置编码，经唯一一个 4 层 MLP 前向即可在输出向量的 `0..numChannels-1` 给出所有通道。
- **逐通道仿射归一化参数**（`src/TextureSet.cpp:1992-2046`、`src/RegressionKernels.h:225-228`）：
  - SDK 在训练前扫描 mip 0 统计每个通道 `ch` 的 \([\min_{ch}, \max_{ch}]\)，设定：
    - `optimalToLinearScale = max - min`，`optimalToLinearBias = min`（常数通道令 `scale = 0, bias = min`，Alpha Mask 通道恒等 `[0, 1]`）。
  - MLP 内部在 `[0, 1]` 的归一化空间输出，**在计算 L2 损失之前**先通过 `outputs = outputs * optimalToLinearScale + optimalToLinearBias` 还原回 Reference 物理空间再与真值作差；训练完成后，`FinalizeCompression` 将该缩放偏置折算进最后一层 INT8 权重的 per-channel `scale`/`bias`（`src/TextureSet.cpp` & `src/WeightLayout.cpp`）。
  - **关键区别**：这与“对各通道独立做 min-max 后再求等权 MSE”完全不同——SDK 只让 MLP 内部激活范围规整化，损失函数依然保持各通道原始动态范围与物理权重。

---

## 3. Feature Grid 如何初始化、采样与参与训练

### 3.1 结构设计与论文 vs SDK 关键差异

| 维度 | 原版论文（SIGGRAPH 2023 §4.1–4.3, Table 1） | NVIDIA RTXNTC SDK v0.10.1（源码实证） |
|---|---|---|
| **金字塔层数与命名** | 多层 `Feature level F^j`，每层含高分辨率网格 \(G_0^j\) 与低分辨率网格 \(G_1^j\)（如 1024² 图对应 `256²/128²`, `64²/32²`, `16²/8²`, `4²/2²`；论文 §4.1 Table 1）。 | `NTC_MAX_NEURAL_MIPS = 8` 级（`InferenceConstants.h:24`），每级存储于 `LatentImage` 数组中；`ColorMipDesc::neuralLod` 映射 2–4 个颜色 mip 共享一对高/低分辨率 latent（`FeatureGridMath.cpp:47-59`）。 |
| **高分辨率网格 \(G_0\) 采样方式** | **学习型插值（4 邻域拼接）**：直接读取周围 **4 个整数格点特征向量**并拼接成 \(4C_0\) 维输入给 MLP，依靠位置编码相位由 MLP 学习非线性融合（论文 §4.3.1, Fig. 4c）。 | **标准双线性插值**：`highResFeatureGrid` 与 `lowResFeatureGrid` **均使用标准双线性过滤** `SetupBilinearFilter`（环绕寻址 `u*W - 0.5`）并按 `2*d - 1` 从 `[0,1]` 映射到 `[-1,1]`（`FeatureGridDevice.h:33-97`，着色器侧为硬件双线性 `NtcSampleLatentGrid` `Inference.hlsli:62-87`）。**这是一个重要演进**：SDK 放弃了高代价的 `4C_0` 输入拼接，将最大特征输入维从论文的 ~80 降为 `16 + 16 + 14 -> 48`。 |
| **特征量化比特与布局** | 允许非对称低比特组合，例如 \(G_0\) 用 **2-bit** 或 **4-bit** 标量量化，\(G_1\) 用 **4-bit**（论文 §4.2, Table 2: `8×2b + 12×4b` 等）。对称对齐 0 点：区间 \([-\frac{N_k-1}{2}Q_k, \frac{N_k}{2}Q_k]\)（`Q_k = 1/N_k`）。 | 固定每通道 **4-bit UNORM**，4 个特征打包为一个 `BGRA4` 像素（`BytesPerLatentPixel = 2`，`NTC_FEATURES_PER_LAYER = 4`，`InferenceConstants.h:26`、`FeatureGridMath.h:24-25`）；支持 `numFeatures ∈ {4, 8, 12, 16}`，`gridScale ∈ [1..6]`（`PublicFunctions.cpp:385-395`）。 |
| **预设 BPP 档位** | 按 BPPC（每像素每通道比特）分 `0.2 / 0.5 / 1.0 / 2.25 BPPC`（Table 2）。 | `g_KnownLatentShapes` 按整组材质总 BPP 预设 9 档：`1.11` (`scale=6, F=8`) 到 `20.0 BPP` (`scale=2, F=16`)（`PublicFunctions.cpp:385-395`）。 |

### 3.2 初始化与量化感知训练（QAT）
- **初始化**：
  - SDK (`src/FeatureGridHost.cpp:92-102`)：`baseLatents` 初始化为均值 `0.5`、标准差 `0.25` 的正态分布，截断到 `[0.0, 1.0]`（FP16），随后拷贝到 `quantizedLatents`，梯度与一二阶矩清零。
  - （注：论文 §4.2 指出采用零点对齐的均匀对称/偏置量化区间 \([-\frac{N_k-1}{2}Q_k, \frac{N_k}{2}Q_k]\)，而 SDK v0.10.1 直接以 `[0, 1]` 无符号 4-bit `BGRA4` 存储并在采样前经 `2*d - 1` 线性映射至 `[-1, 1]`，见 `FeatureGridDevice.h:88-89`）。
- **模拟量化与冻结微调**：
  - 论文 §4.2：在前 95% 步数中给网格特征加均匀噪声 \(U(-Q_k/2, Q_k/2)\) 模拟量化误差，在**反向更新参数后**立即将 `baseWeights` 截断回量化区间（后截断优于前向截断）；最后 **5%** 步数彻底冻结离散化后的量化特征，只微调 MLP 权重以适应离散网格。
  - SDK 精确实现（`src/Optimizer.cu:93-103, 169`、`src/TextureSet.cpp:1365-1491`）：
    - 训练 `0%–95%` 步：对被访问格点执行 Adam 更新，截断 `newWeight` 到 `[0, 1]`，再叠加噪声 `(rng.NextFloat() - 0.5f) * (1.0f / 15.0f)` 截断到 `[0, 1]` 写入 `quantizedLatents`。
    - 到达 `95%` 步（`freezeLatentsStep`）：调用 `FreezeQuantization` 将 latent 四舍五入到 16 级（`round(w * 15) / 15`）并停止更新特征网格，余下 5% 步专心微调 MLP。
- **稀疏掩码梯度更新**（`src/FeatureGridDevice.h:100-162`、`src/Optimizer.cu:164-166`）：
  - `SampleBackward` 将乘以了 `2.0f`（对应前向 `2*d - 1` 的导数）和双线性权重 `weights[0..3]` 的梯度通过 `atomicAdd` 累加到四个邻域格点，同时在 `gradientMask` 位图中标记对应 bit，使 `LatentAdamKernel` 只对本 batch 实际访问过的特征格点执行 Adam 更新（避免大量零梯度覆盖动量项）。

---

## 4. MLP 输入与输出的具体维度、激活函数与初始化

### 4.1 输入/输出维度对照

- **原版论文（§4.3.2, §4.4）**：
  - 输入维度：\(d_{\text{in}} = 4C_0 + C_1 + 12 + 1\)
    - \(4C_0\)：高分辨率网格 \(G_0\) 周围 4 个格点拼接；
    - \(C_1\)：低分辨率网格 \(G_1\) 双线性插值特征；
    - \(12\)：8×8 周期瓦片上的三角波位置编码（水平 6 维 + 垂直 6 维，每轴 3 个倍频/相位偏移，最后一个为常数，见 §4.3.2 & Fig. 5）；
    - \(1\)：归一化目标 mip LOD。
  - 隐藏层：**2 层隐藏层**，每层 **64 通道**（§4.4）。
  - 输出层：\(c\) 个材质通道（线性输出，无输出激活函数）。

- **RTXNTC SDK v0.10.1（`InferenceConstants.h:28-40`, `MlpDesc.h:20-99`, `RegressionKernels.h:59-85`）**：
  - 输入维度固定为 **`NTC_MLP_INPUT_CHANNELS = 48`**（按 16 对齐以适配 Tensor Core / CoopVec）：
    - `[0..15]`：`highResFeatureGrid` 双线性采样输出（最多 16 维，不足补 0）；
    - `[16..31]`：`lowResFeatureGrid` 双线性采样输出（最多 16 维，不足补 0）；
    - `[32..43]`：`NTC_MLP_POS_ENC_WAVES = 3` 组三角波位置编码（\(3 \times 4 = 12\) 维）：对缩放后坐标 `xf = x * positionScale, yf = y * positionScale`，每级波输出 `(frac(xf)*2-1, frac(yf)*2-1, frac(xf+0.25)*2-1, frac(yf+0.25)*2-1)`，每步 `xf *= 2, yf *= 2`（`EncodeSamplePosition` `RegressionKernels.h:59-81`）；
    - `[44..45]`：`positionLod` 写入 `half2` 重复两次（补齐对齐，合计附加输入 `NTC_MLP_SUPPLEMENTAL_INPUTS = 14`）；
    - `[46..47]`：固定补 `0`（对齐到 48）。
  - 网络拓扑（`NTC_MLP_LAYERS = 4`，`InferenceConstants.h:28-40`、`MlpDesc.h:25-39`）：
    - **4 个线性层（3 层隐藏层）**：`48 → 64 → 48 → 32 → 16`（隐藏层宽度逐层缩窄：`64, 48, 32`；总权重数 `48*64 + 64*48 + 48*32 + 32*16 = 3072 + 3072 + 1536 + 512 = 8192`；总输出激活数 `64 + 48 + 32 + 16 = 160`）。
  - 输出维度固定为 **`NTC_MLP_OUTPUT_CHANNELS = 16`**，仅第 `0..numChannels-1` 参与损失与渲染读取。

### 4.2 激活函数与权重初始化
- **激活函数**：
  - 论文 §4.4 提出 `hardGELU(x)`：分段二次近似，\(x < -1.5\) 时为 \(0\)，\(x > 1.5\) 时为 \(x\)，中间为 \(\frac{x}{3}(x + 1.5)\)。
  - SDK (`tin_activation.h:84-123`) 使用带上限截断的 **`ActHGELUClamp`**（适配 Int8/FP8 激活量化）：
    \[
    y = \min(x, \text{pos\_lim}) \cdot \operatorname{clamp}\!\left(\frac{x}{3} + 0.5,\, 0,\, 1\right)
    \]
    其中 `minval = -3/16 = -0.1875`，`maxval = 3.0`，`bins = 256`，量化步长 `step = 51 / (16 * 255) = 0.0125`，`bias = -113`；前 96% 阶段先按 FP8-E4M3 对激活做近似舍入，98% 以后（Int8 微调）按该 256 级 Int8 网格舍入。
- **MLP 权重初始化**（`src/TextureSet.cpp:1229-1241`）：
  - Kaiming/He 正态分布：对第 \(i\) 层（输入维 `inputs`），\(W_i \sim \mathcal{N}(0, \sqrt{2/\text{inputs}})\)（截断在 `[-1000, 1000]`，FP16 存储），偏置清零。
- **MLP 权重量化调度**（`src/TextureSet.cpp:1367-1421`）：
  - `0%–96%`：FP16 权重训练（`freezeLatents` 发生在 `95%`）。
  - `(96%, 98%]`：开启 **FP8-E4M3** 权重 QAT（但最后输出层仍保持 **Int8**，见 `RegressionKernels.h:166`）。
  - `> 98%`：回滚到 `96%` 保存的未量化预训练副本并开启 **Int8** 权重 QAT（`QuantizeColumnInt8`），同时重启一个余弦网络学习率周期（`TextureSet.cpp:1380-1383`）。最终 `.ntc` 容器同时保存 `GenericFP8` 与 `GenericInt8` 两套量化权重，推理时按硬件支持选择 CoopVec FP8 或 Int8/DP4a。

---

## 5. 各个材质通道的损失如何计算

1. **论文实验探索与最终选择（§4.5 & Fig. 6）**：
   - 论文测试了 L1、L2、SSIM、感知 VGG 损失及组合损失，发现加 SSIM 虽能保边缘细节但会在低比特下引发色偏（Fig. 6），最终统一采用**各通道等权 L2（均方误差）**作为最快、最稳健的基础目标函数，并说明可通过各通道损失权重平衡法线高频与反照率色彩（Appendix D 对 Fig. 12b 的分析）。
2. **SDK 源码完整损失公式**（`src/RegressionKernels.h:210-254`、`include/libntc/ntc.h:214-216`）：
   - 设批次有效像素数为 `pixelsPerBatch`（默认 `kPixelsPerBatch = 64`，即 65536 像素或全图更小时取全图，`TextureSet.cpp:1351-1352`），动态 FP16 梯度防下溢缩放因子为 `lossScale`（初始 `256.f`，`TextureSet.cpp:1304`）。
   - 对采样的 mip 像素 \((x, y)\) 与通道 \(c \in [0, 15]\)：
     1. **输出反归一化**：\(\hat{y}_c = \text{out}_c \cdot s_c + b_c\)（其中 \(s_c = \text{optimalToLinearScale}_c,\, b_c = \text{optimalToLinearBias}_c\)）。
     2. **Alpha Mask 边界扩展**（`ExpandMaskChannel`, `RegressionKernels.h:48-56`）：若存在 mask 通道，真值 `0.0 -> -0.125`、`1.0 -> 1.125`，确保有损压缩与 `[0,1]` 截断后二值硬边缘精准保持 0/1；当开启 `discardMaskedOutPixels` 且像素 mask 为 0 时，将其余所有非 mask 通道的误差强制置零（`difference = 0`）。
     3. **有效通道掩码与加权 L2 梯度**：
        \[
        d_c = (\hat{y}_c - y_c) \cdot \mathbb{I}[\text{valid}(c)], \qquad
        g_c = \frac{2 d_c \cdot \text{lossScale}}{\text{pixelsPerBatch}} \cdot \text{lossFunctionScales}[c]
        \]
        其中 `lossFunctionScales[c]` 默认全为 `1.0`（可由用户显式调大或调小以解决通道竞争）。
3. **Mip 层级采样加权**（`src/TextureSet.cpp:1280-1293`、`src/RegressionKernels.h:109-133`）：
   - 按各 mip 面积构造离散概率密度 \(\text{pdf}_m = \max(W_m H_m,\, 512)\) 并归一化为 CDF（即保底每个最小 mip 至少有相当于 512 像素的面积权重，避免小 mip 完全抽不到；对比论文 §5.1 是 95% 按 \(4^{-m}\) 指数分布抽样 + 5% 均匀分布覆盖全链）。

---

## 6. 特征网格与网络参数如何联合优化

1. **单核融合前向-反向传播（Fused CUDA Regression Kernel）**（论文 §5.1, Fig. 11；SDK `src/RegressionKernels.h:92-296`）：
   - 论文对比 PyTorch 慢约 10 倍且 4k@1.0 BPPC 需近 18 GB 显存，而自定义融合核将 MLP 激活驻留在寄存器（<2 GB 显存），单 4k×4k×9 材质 1–15 分钟完成压缩。
   - **完整梯度链**（`RegressionKernels.h:189-295`）：
     1. 随机采样 mip 及 32×1 线程束扫描像素 `(x, y)`，生成 UV `(x+0.5)/W, (y+0.5)/H`；
     2. `highResFeatureGrid.Sample` 与 `lowResFeatureGrid.Sample` 将两个双线性特征向量写入 `networkInputsArray`；
     3. `EncodeSamplePosition` 写入三角波编码与 `positionLod`；
     4. `mlp.forward` 计算 4 层线性变换 + `ActHGELUClamp`；
     5. 反归一化并计算各通道加权 L2 梯度 `lossGradientsVector`；
     6. `mlp.backward` 反向算出 MLP 权重/偏置梯度（`STABLE_GRADIENTS=false` 时原子累加到全局缓冲，`true` 时写每块局部缓冲再归约）并**回传输入层梯度 `backwardOutputsArray`**；
     7. `highResFeatureGrid.SampleBackward` 与 `lowResFeatureGrid.SampleBackward` 取 `backwardOutputsArray` 前 32 维乘以 `2.0` 与双线性角点权重，经 `atomicAdd` 写回网格梯度并置位 `gradientMask`。
2. **双学习率联合 Adam 与余弦退火**（`include/libntc/ntc.h:203-206`、`src/TextureSet.cpp:1357-1384`、`src/Optimizer.cu`）：
   - 默认参数：`trainingSteps = 100000`（论文正文默认 250k 步）、`networkLearningRate = 0.005`、`gridLearningRate = 0.1`（网格学习率是 MLP 学习率的 **20×**，相比论文 §5.1 的 `0.01` vs `0.005` = 2× 大幅提高，加速高维潜在空间快速对齐局部细节），二者均按余弦退火至 `0`。
   - 理由：Feature Grid 属于**空间局部参数**，每个格点仅在被其 4 邻域采样到的少数像素上接收梯度且每次被不同的稀疏 batch 更新；而 MLP 属于**全局共享参数**，每步接收整个 batch 所有像素的平均梯度，因此 Grid 需要显著更高的步长才能与 MLP 同步收敛。

---

## 7. 原版论文、RTXNTC SDK 与 EXP-003 教学简化模型对比总表

| 技术维度 | 原版论文（SIGGRAPH 2023） | NVIDIA RTXNTC SDK v0.10.1 (`a8dca62`) | EXP-003 教学简化模型（`ntc_lab`） |
|---|---|---|---|
| **多通道组织** | \(w \times h \times c\) 统一张量 + 完整 mip 链 | 偶数对齐最多 16 ch + mip 链；sRGB/Linear/HLG 元数据 + `optimalToLinearScale/Bias` | 单尺度 `H×W×C` 统一张量（256² 与 512²）；`Albedo(sRGB)` + `NormalGL([-1,1]→[0,1])` + Linear 标量通道，**不做逐通道独立 min-max 拉伸** |
| **Feature Grid 结构** | 金字塔多级 `(G_0^j, G_1^j)`；`G_0` 取 4 邻域拼接 (`4C_0`)，`G_1` 双线性 | 多级 `(highRes, lowRes)`；**高低层均为标准双线性插值**，映射 `[0,1]→[-1,1]` | 教学可控对比架构：**Model A–D** 采用单/多分辨率可学习 `FeatureGrid2D`（精确确定性双线性采样），暂不引入高低分辨率双网格 `G_0+G_1` 与完整 mip 链（按要求留待 EXP-004） |
| **位置编码** | 8×8 瓦片 12 维三角波 + 1 维 LOD | 3 倍频三角波 12 维 + 2 维 `positionLod` + 补零 | **主模型 A/B/C/D 不加额外位置编码**（聚焦隔离“共享 Grid vs 共享 MLP”的联合表达净效应；Model C 使用显式条件通道/贴图嵌入） |
| **MLP 解码器** | 2 隐藏层 (`64→64`), `hardGELU` | 4 线性层 (`48→64→48→32→16`), `ActHGELUClamp` | ReLU MLP（A: 每贴图独立小 MLP；B: 共享 Grid + 独立 MLP；C: 独立 Grid + 共享条件 MLP；D: 共享 Grid + 共享多输出 MLP） |
| **量化与容器** | 2/4-bit 潜在特征 + STE 噪声 + 5% 冻结 | 4-bit `BGRA4` latent + 95% 冻结 + 96% FP8 / 98% Int8 QAT + `.ntc` / GDeflate | **全浮点 `fp32` 权重与特征**（显式隔离低比特 QAT，避免与联合表达效益混淆）；按统一字节公式 `bpp = 8·TotalBytes/(H·W)` 同时记录理论字节与 `.npz` 实际字节 |
| **优化与硬件** | 定制融合 CUDA 核，250k 步 | 融合 CUDA + Tensor Core/CoopVec，100k 步，`grid_lr=0.1, net_lr=0.005` | PyTorch 确定性 CUDA 训练（`FeatureGrid2D` + Adam + Cosine LR），分阶段导出完整数值梯度/前向反向数据流与多 checkpoint 可视化数据 |
