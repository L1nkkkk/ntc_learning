# EXP-005 相关工作深度核查与技术定位（Task 0）

> 核查日期：2026-12-10
> 目的：在进入 EXP-005 算法研究前，核验所有核心论文、开源实现、专利披露与编码器源码的真实性、发表时间、代码版本与技术边界，**严格区分已有工作、可复现基线与潜在研究空白**。绝不因“已有论文用 BC6/BC7、本项目用 ASTC”而草率宣称算法创新。

---

## 1. 一手文献与开源代码核验总表

| 编号 | 文献 / 项目 | 作者 / 机构 | 正式发表 / 公开时间 | 代码 / 版本状态 | 核心技术范畴 |
|---|---|---|---|---|---|
| **W1** | *Random-Access Neural Compression of Material Textures* (**NTC / RTXNTC**) | Vaidyanathan, Salvi, Wronski, Akenine-Möller, Ebelin, Lefohn (NVIDIA) | *ACM TOG (SIGGRAPH 2023)*, Vol. 42, No. 4; `arXiv:2305.17105` | `RTXNTC SDK v0.10.1 Beta` (`a8dca629`) | 多分辨率 2b/4b（SDK 4b `BGRA4`）潜在网格 + PE + 3 隐藏层 MLP (`48→64→48→32→16`)，软件/CoopVec 解码 |
| **W2** | *Fast Neural Texture Compression* (**FNTC**) | KillerAery (`JackFishxxx`) | 技术博客 `2025-11-28` (`cnblogs p/19284313`) | `NeuralTextureTraining` 分支 `FNTC` @ `4dda4c2` | `config_mobile.yaml`: 两张 RGBA8 特征纹理 (`Quality`: `H+H`, `Perf`: `H+H/2`) + 无 PE + 单层 `8→C` `Hard-Swish` + 8-bit QAT；**训练后离线调用 `astcenc -cl`**（注：`config_pc.yaml` 为 1 隐藏层 `32`ch + BC1 + SR + TileCNN） |
| **W3** | *Real-Time Neural Materials using Block-Compressed Features* (**BCf / BCF6**) | Weinreich, De Oliveira, Houdard, Nader (Ubisoft) | *Computer Graphics Forum (Eurographics 2024)*, Vol. 43, No. 2; `arXiv:2311.16121` | 论文正文 + 补充算法描述（无完整官方训练库） | 训练期在 PyTorch 中模拟固定分区的双线段 BC6 解码（`BC6*`：预训练后固定 BC6 分区配置再端到端微调 endpoints/weights）+ `12→16→C` 小型 MLP，硬件三线性采样后解码 |
| **W4** | *Neural Texture Block Compression* (**NTBC**) | Fujieda, Harada (AMD) | *EG Workshop on Material Appearance Modeling (2024)*; `arXiv:2407.09543` (2024-07 / 2024-10) | 无运行时神经解码器 | 加载期解码转码路线：通过 MLP + QAT 网格直接合成 BC1/BC4 端点与索引（对 `argmax` 用 STE），渲染期零神经网络开销 |
| **W5** | *Differentiable Block Compression for Neural Texture* (**DBC**) | Zhuang, Liu, Liu (USTC / Tencent TiMi J1) | *Eurographics Symposium on Rendering (EGSR 2025)*, DOI `10.2312/sr.20251199` | `github.com/Ubpa/DBC`（面向 BC6 / BC7 + NVTT 导出） | 在训练前向引入可微 BC6/BC7 编码（PCA 主方向线拟合 + STE 量化）+ Gumbel-Max 配置选择 + Mixture of Partitions (`MoP`, `Top-Ns` + `Gumbel-Top-Nr`)，直接优化下游 `M(DBC(T), θ)`。**§6.2 明确声明尚未支持 ASTC** |
| **W6** | *Hardware Accelerated Neural Block Texture Compression with Cooperative Vectors* (**BCF1**) | Belcour, Benyoub (Intel) | *Computer Graphics Forum (HPG 2025)*, Vol. 44, Issue 8; `arXiv:2506.06040` | D3D12 + Vulkan CoopVec 原型描述 | 用 4 张 BC1（含半纹素偏移 `VarA/VarB`）替代 BC6，训练全程在 PyTorch 中模拟 quantized BC1 解码（`5:6:5` 端点 + `2-bit` 索引 Sigmoid+STE QAT，三线性 L1 损失）+ 1 隐藏层 MLP (`16/32/64`) + `8×4` tile 分类加速 |
| **W7** | *Compressing the Compression: Byte-Compressible Feature Grids for Neural Texture Compression* | Ye, Tong, Zhang, Guo | `arXiv:2612.12666` (**2026-12-08**，已核实真实存在) | 预印本（NV-NTC 流式转码 BC7 路线） | 面向加载期转码 BC7 + Oodle Kraken 磁盘包体压缩：4 级特征金字塔 + 参考梯度加权各向异性 TV 正则（`ρ_x=1.5, ρ_y=0.8`）+ 离线保存 BC7 结构元数据复用 |
| **W8** | *Compact Representations for Neural Material Networks* | Lefohn, Weidlich, Bitterli 等 (NVIDIA Corp) | **US20260065056A1**（2025-11-12 申请，**2026-03-05** 公开；续案源自 2023/2025 系列申请） | 美国专利公开文本（经 USPTO 全文核验） | 混合精度神经材质网络训练：FP16/FP32 与低比特浮点/8-bit 权重 QAT（高精梯度回传更新）+ 紧凑量化潜在纹理编码/压缩/解压推理流程 |
| **W9** | *NNTC: Non-Neural Texture Compression* | Richard Geldreich Jr. | `github.com/richgel999/nntc`（Prior Art Disclosure `2026-09-12` / `2026-09-18` 修订，`v1.3.4`） | 完整开源 CUDA/CPU + D3D11/Vulkan 查看器 | **双线性积仿射解码器** `out = W[c; s; s⊗c] + b`（`L0` 全分辨 BC4/BC5 + `L1` 四分之一分辨 UNORM8）+ 交替精确最小二乘/模板求解 + **按解码器输出误差执行的 Analysis-by-Synthesis BC4/BC5 块搜索**（`--bc-refine`, `--bc-outer`），并在 9-point 亚像素站点与 Mip 链拟合 |
| **W10** | *Neural Texture Compression using Hypernetworks* | (arXiv `2606.26913`) | `2026-06-25` | 论文方法描述 | DiT 超网络直接预测 BCF1 潜纹理与 MLP 权重，或输出全材质共享 MLP 以避免 workgroup 分支发散 |
| **W11** | *Thread-Efficient Decoding for Neural Texture Compression* | Harada, Matai, Ikeda, Lipski (AMD) | `arXiv:2608.27888` (`2026-08-28`) | 论文方法描述 | CLIP 语义聚类共享解码 MLP + 渐进冻结，降低 GPU 线程发散（RX 9070 XT 最高 `8.48×` 加速） |
| **W12** | *ARM astc-encoder (`astcenc`)* & *An Analytical Survey of ASTC Encoding Techniques* | ARM Ltd. (`v5.3.0`); Jeong & Nah | `astcenc v5.3.0`; *IEEE CG&A 2026* (`DOI: 10.1109/MCG.2026.3732851`) | `tools/astcenc/.../astcenc-avx2.exe` + 官方开源 C++ | 完整 ASTC 128-bit 编码器实现：`-cw r g b a` 通道误差权重、1024 分区哈希、BISE、16 CEM、Dual-Plane、`decimation_mode` 权重网格与早停阈值 |
| **W13** | 衍生 ASTC 工程：`XUASTC LDR` / `astcenc_slang` / `anbc` | Geldreich (`BinomialLLC`); `leegao`; `AmelieHeinrich` | `2025–2026` 开源实现 | GitHub 仓库已核查 | `XUASTC` 在 ASTC 逻辑参数层做 Weight Grid DCT + RDO 二次压缩；`astcenc_slang` 为 1–2 分区像素 MSE 坐标下降原型；`anbc` 仅支持单分区 ASTC `4×4` |

*(注：在 `patents.google.com` 返回 HTTP 503 的情况下，已通过 USPTO 与专利全文镜像站核实 `US20260065056A1` 的申请日、公开日、发明人、权利要求与详细说明。)*

---

## 2. 六个核心审查问题的逐一作答

### Q1. 哪些研究已经实现块压缩感知联合训练？
- **BCf / BC6* (2024)**：在网络训练内部实现了可微 BC6 固定分区双线段解压，对端点与权重联合梯度优化。
- **DBC (EGSR 2025)**：最完整的 BC6/BC7 端到端感知训练框架，将 PCA 端点拟合法、STE 量化、Gumbel-Max 配置选择和 MoP 分区混合嵌入前向传播 `M(DBC(T), θ)`。
- **BCF1 (HPG 2025)** & **Hypernetwork NTC (2026)**：从训练第 0 步起即以 Sigmoid+STE 参数化 BC1 端点（`5:6:5`）与 2-bit 权重，在三线性滤波采样下联合优化 BC1 参数与 MLP。
- **NTBC (2024)**：以 QAT 网格直接预测 BC1/BC4 块码字，通过 STE 绕过不可微索引选择。
- **NNTC (2026)**：虽不使用梯度下降神经网络，但通过外层重打包与块内二次型精修（`--bc-refine`, `--bc-outer`），在真实 BC4/BC5 编码约束下交替优化 `L0/L1` 与仿射解码器。
- **FNTC (2025)**：**未实现** ASTC 感知训练；仅用 8-bit 均匀标量 QAT 训练特征图，训练完成后才以默认 `-cl` 离线调用 `astcenc`。

### Q2. 哪些研究优化的是块压缩参数本身？
- **BCF1 (2025)** 直接优化连续化的 BC1 端点 `(e0, e1)` 与每纹素 2-bit 权重 `α`。
- **NTBC (2024)** 直接预测并优化最终输出的 BC1/BC4 端点与索引比特流。
- **NNTC (2026)** 直接对 BC4/BC5 的 8-bit 端点 `(r0, r1)` 做 `±1` 邻域枚举与最小二乘更新，并对 16 个 3-bit selector 做精确 Gauss-Seidel 搜索。
- **DBC (2025)** 优化的仍是连续特征网格 `T` 与代理编码配置，最终交付的 BC6/BC7 资产由外部编码器 **NVTT** 根据适配后的 `T` 重新编码生成。
- **XUASTC LDR / astcenc**：在图像/频域误差下优化 ASTC 块的 CEM、分区、权重网格与端点，不感知任何下游神经解码器。

### Q3. 哪些研究直接优化下游任务失真？
- **BCf (2024)、DBC (2025)、BCF1 (2025)** 全部以**最终材质输出或渲染重光照损失**作为反传目标，而非潜在空间 `||T - C(T)||²`。
- **NNTC (2026)** **显式且精确地**以解码器重建材质输出误差为目标执行 BC4/BC5 块搜索（`src/refine_bc.cu`）：固定 `L1` 与解码器 `(W, b)` 时，材质重建目标在 `L0` 的每个 `4×4` 块上是一个考虑跨块双线性 9-point 模板耦合的精确二次型，块选择器的每一步只接受严格降低最终材质误差 `E` 的候选更改（文中明确指出该搜索常使潜在特征自身 PSNR **下降** `1.8–6.5 dB`，而材质输出 PSNR **上升** `+0.11` 至 `+2.97 dB`——这是“下游失真与潜在特征 MSE 不一致”的最强已有实证）。

### Q4. 是否已有针对 ASTC 的完整可微编码方案？
- **目前尚无公开且经验证的端到端完整可微 ASTC 编码方案。**
  - **DBC (§6.2 Future Work)** 明确指出其框架未扩展到 ASTC，并给出了结构性原因：ASTC 在单块尺寸下就有多达 `3,072` 个程序生成分区（BC7 仅 64 个）、14 种 2D 块尺寸（`4×4` 至 `12×12`）、与分辨率解耦的**降采样双线性权重网格（Weight Grid）**、BISE 非 2 的幂量化（trits/quints）以及 16 种差异化颜色端点模式（CEM）与双平面（Dual-Plane）开关。
  - `leegao/astcenc_slang`（2025-11）仅实现了单/双分区的像素级 MSE 坐标下降原型，未覆盖完整 ASTC 模式空间，也未耦合神经解码器。
  - `AmelieHeinrich/anbc` 仅支持单分区 `ASTC 4×4`（比 `astcenc` 低约 `5.9 dB`），不支持多分区与稀疏权重网格（`6×6` / `8×8`）。

### Q5. 是否已有利用解码器 Jacobian 指导块压缩的研究？
- **在纹理块压缩（BCn / ASTC）文献中，尚未发现明确显式构造神经解码器 Jacobian 矩阵 `J_D(z)` 及其诱导度量 `M(z) = J_D(z)ᵀ Λ J_D(z)` 来指导 ASTC 块编码的研究。**
- 但必须审慎辨析两条邻近技术脉络的本质边界，避免过度宣称：
  1. **神经网络训练中的链式反传等价性**：DBC 与 BCF1 在端到端训练中将 `∂L_mat / ∂C(T)` 通过 `J_Dᵀ` 反传给潜在空间，这等价于在**训练阶段**按当前解码器 Jacobian 调整特征分布；但它们并未在**离线块编码度量**（如 ASTC 编码器搜索阶段或合法块候选重选）中显式构建局部二次型度量化搜索。
  2. **NNTC 的仿射精确二次型**：NNTC 在 `L0` BC4/BC5 精修中直接代入解码器输出计算二次型误差——在固定 `L1` 的前提下，其展开出的高斯-牛顿海森矩阵正是解码器对 `L0` 的局部敏感度二次型 `J_{L0}ᵀ J_{L0}`（只不过因为 `W[c; s; s⊗c]+b` 对 `s` 为严格仿射线性，所以无需一阶近似即可精确展开，且仅作用于独立的单通道 BC4/BC5）。

### Q6. 是否已有面向移动 GPU 极轻量神经解码器的相关验证？
- **FNTC (`config_mobile.yaml`, 2025)** 是目前最明确针对移动 GPU 极限算力约束的设计：仅用 `2` 张 `ASTC 6×6` 特征纹理与无隐藏层 `8→C` `Hard-Swish` 解码器（`81` 参数）。但其公开资料仅报告了少量案例的直观对比，缺少多材质/多码率统计、与充分覆盖 Direct ASTC Pareto 前沿的公平对比，以及面向 ASTC `6×6 / 8×8` 的误差传播诊断与编码感知优化。
- **NNTC (`v1.3.4`, 2026)** 验证了 Windows ARM (Snapdragon X Elite) 上的仿射双线性积解码，但使用的是桌面/PC 常见的 `BC4/BC5` 格式而非移动端主流的 `ASTC`。
- **BCf / DBC / BCF1 / RTXNTC** 主要在桌面 GPU（RTX 3080/4090/5090、Intel B580）上围绕 BC1/BC6/BC7 与 1–3 层隐藏层 MLP 展开，未验证极轻量无隐藏层解码器在移动端 `ASTC 6×6 / 8×8` 下的特殊失真机理。

---

## 3. 对 `astcenc v5.3.0` 通道权重与内部搜索管道的一手源码核查

在设计 EXP-005 任何改进前，已直接抓取并逐行核查 `ARM-software/astc-encoder` (`v5.3.0`) 官方源码，确认 `-cw <r> <g> <b> <a>` 的真实作用范围与**结构性盲区**：

1. **最大/最小权重比钳位（`Source/astcenc_entry.cpp:416-425`）**：
   `astcenc` 不允许任意通道权重完全归零，强制 `cw_i = max(cw_i, max(cw) / 1000.0f)`。若把归一化均值保持在 `1.0`（`sum(cw) = 4.0`），可与默认 `-cw 1 1 1 1` 保持相同数量级早停参考。
2. **实际受 `-cw` 加权的阶段**：
   - **候选分区误差打分**（`astcenc_averages_and_directions.cpp:805-827`）：对 1024 分区试探计算线段投影距离平方和时按 `cw` 加权。
   - **端点量化格式选择**（`astcenc_pick_best_endpoint_format.cpp:321-653`）：权衡 RGB 与 Alpha 量化比特分配时按 `cw` 加权。
   - **理想端点重算与权重量化迭代精修**（`astcenc_ideal_endpoints_and_weights.cpp:1217-1319`、`astcenc_compress_symbolic.cpp:151-153, 313-315`）：目标函数为 `dot(color_diff², blk.channel_weight)`。
3. **`-cw` 无法覆盖的四大结构局限**：
   - **全局静态且严格对角**：整张纹理共用一个 `4×1` 对角向量，无法表达 `J_D(z)ᵀ Λ J_D(z)` 的空间变化（Hard-Swish 分段激活、输出截断、法线单位化）与**同纹理内通道间非对角耦合**。
   - **跨纹理耦合盲区**：两张 FNTC 纹理（尤其是 Performance 下全分辨率 `Grid 0` 与半分辨率 `Grid 1`）在空间支持域上呈 `1 : 4` 像素对应，单独压缩每张 4 通道纹理必然丢失 `8×8` 度量矩阵中跨纹理 `4×4` 非对角块。
   - **主轴估计未加权**（`astcenc_averages_and_directions.cpp:400-455`）：`compute_avgs_and_dirs_4_comp` 在确定分区主方向 `pm.dir` 时**未使用** `blk.channel_weight`；且 `astcenc_find_best_partitioning.cpp:663` 中 `weight_imprecision_estim` 也未乘以 `channel_weight`。
   - **双平面早停未感知下游误差**（`astcenc_compress_symbolic.cpp:1318-1320`）：是否跳过 Dual-Plane 试探取决于未加权的通道相关系数 `lowest_correl`。

> 以上源码级事实直接决定了 Task 5 中 `M4-A`（全局 `-cw`）、`M4-B`（局部块级完整二次型度量）、`M4-C`（合法 ASTC 候选块/模式重选）与 `M4-D`（4×4 可逆基变换）各自的能力上限与实验假设。
