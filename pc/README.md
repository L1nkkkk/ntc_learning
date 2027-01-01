# PC 端神经纹理压缩研究

**研究问题**　在桌面 GPU 上，能否用一条 BC7 特征纹理和轻量解码器，在可接受的帧时间内保留双纹理 FNTC 的画质？

本线暂称 **LFNTC**（Lightweight Filterable Neural Texture Compression）。长期分支为 `pc`，从 [EXP-014 报告提交 5a26d67](https://github.com/L1nkkkk/ntc_learning/commit/5a26d67de6a0c6b51e5fa3cebb51100bf35e71a0) 分出。新实验按编号放在本目录，沿用 [NTC-Lab](../ntc_lab/README.md) 的环境、材质加载和评测代码。

## 从哪里开始

**如何评测**　先读[画质、压缩率与推理性能的评测手册](../docs/LFNTC_METRICS.md)，再把[实验模板](EVALUATION.md#实验模板)复制到新一轮的计划与报告中。

**研究交接**　[LFNTC 进展与待核问题](../docs/LFNTC_RESEARCH_HANDOFF.md) 汇总双链、单链与 BC7 量化训练的证据，附跨分支索引。

**最新结果**　[FBR-005 · 一次采样与渐进差分](fbr005/REPORT.md) 在 RTX 5060 Ti 上复核了 21 对模型。Pure 的 1440p 独立解码斜坡为 48.53 μs，Ramp05 为 78.54 μs。Ramp05 的浮点优势在 BC7 编码时大幅缩小。见[逐材质明细](fbr005/analysis/materials.csv)。

**多材质对照**　[EXP-028 · Sponza 多材质对照](exp028/REPORT.md) 在 21 套 1K 材质、AF1 下，FR3 相比完整 B0 节省约 19.9% 部署字节，近景高 0.20 dB，Q35 低 2.54 dB。1440p 留出路线的视口 GPU P50 相比直接 3×BC7 增加 2.99%，B0 增加 2.55%。

**运行时对照**　[EXP-027 · Windows 运行开销](exp027/REPORT.md) 在 RTX 5060 Ti 上，XR2 相对直接三张 BC7 节省 66.45% 部署字节，连续斜坡慢 70.51%。Sponza 漫游的视口 GPU P50 配对增加 2.51%，留出路线增加 2.91%，仅 4/8 轮落在 3% 内。后验 Chain R2 在连续斜坡比原 XR2 慢 6.17%，Q35 低 2.884 dB。[分析表](exp027/analysis/) · [Windows 执行单](exp027/AGENT_PROMPT.md) · [M4 执行单](https://github.com/L1nkkkk/ntc_learning/blob/mac/mac/lro_af/AGENT_PROMPT.md)

**单链基线**　[EXP-026 · 单链 LOD 与解码耗时](exp026/REPORT.md) 在 Sponza 上，Shift XR2 1024 相对 G2 的 Q35 提高 1.065 dB，漫游和留出路线的目标区分别提高 0.180、0.234 dB，视口 GPU 中位时间约少 0.5%。相对完整 B0，载荷少 19.87%，Q35 低 0.478 dB。952 档载荷少 30.59%，Q35 低 0.894 dB。[数据与曲线](exp026/analysis/) · [截图](exp026/data/screenshots/)

**TPS 计划**　[EXP-024 · 原尺寸联合训练模型的 Godot 评测](exp024/README.md) 复用 [TRAIN-001](../training/train001/README.md) 验收的模型，分开比较同网格与相近字节预算，并归档固定镜头的游戏截图。EXP-024 仍在等待全套模型。离线训练与快速投影由 [training 分支](https://github.com/L1nkkkk/ntc_learning/tree/training/training) 维护，原 EXP-023B 草案归入 [TRAIN-002](../training/train002/README.md)。

**Sponza 基线**　[EXP-025 · Sponza 画质实测](exp025/REPORT.md) 在 Godot 中对四张 1K 材质做 R2 联合训练。G2 比 B0 913 多用 0.244% 字节，五机位目标区平均高 1.640 dB，漫游高 2.521 dB。相对完整 B0 1024，G2 少用 19.87% 字节，静态平均低 0.812 dB，漫游低 1.116 dB。未测 GPU 时间。[原始截图](exp025/data/screenshots/) · [复算表](exp025/analysis/)

**投影对照**　[EXP-023A · 原尺寸 BC7 投影](exp023a/REPORT.md) 只改离线编码，四镜头目标区 PSNR 平均提升 4.017 dB（单链）和 9.883 dB（双链）。旧双链的特征截断损失很大。相同新方法下，单链的六材质载荷少 19.90%，目标区平均低 4.334 dB，整段视频平均低 0.292 JOD。256² 单链重新投影的非整数 LOD 比自身联合训练低 11.162 dB。本轮未重测 GPU 时间。[实验设计](exp023a/README.md) · [复算表和交互图代码](exp023a/analysis/)

**解码对照**　[EXP-022A · Godot 单链解码加速](exp022a/REPORT.md) 复用 021B 原尺寸模型，六材质载荷比双链少 19.90%。同轮 AF1 的 1440p 视口 GPU 额外耗时由原单链的 0.211 ms 降到 V6 的 0.043 ms。V2 只改组索引，额外耗时 0.044 ms，480 帧与原单链完全一致。V6 的独立交错 LOD 测试仍多用 0.120 ms。手动四点过滤的 V8 接近双链速度，金属高光有画质损失。

**关卡基线**　[EXP-021B · Godot TPS Demo 实测](exp021b/REPORT.md) 已完成。256² 联合训练时，G2 256 比 B0 226 多 0.62% 载荷，四镜头目标区 PSNR 平均高 3.353 dB，整段 JOD 高 0.565。原尺寸快速投影时，G2 相对 B0 减少 19.90% 的六材质载荷和 3.28% 的场景纹理内存计数，1440p 视口 GPU 时间多 0.196 ms。两档的编码流程和参考图不同。[021A 原版部署](exp021/AGENT_PROMPT.md)另覆盖两款游戏。

**前期对照**　[EXP-020A + EXP-017A/B 联合报告](exp020a/REPORT.md) 比较 33 个模型。相近纹理预算下，单链在四档的近景 PSNR 都更高。视频评分随材质分化，石板路四档均值都更高，砂砾地面和金属板都更低。重训 G2 256 相对全尺寸双链省 20.01% 的纹理，LOD 0 和 35 个连续内点分别低 0.041 和 0.865 dB。1440p 连续与交错 LOD 解码分别多用 0.0733 和 0.1222 ms。[原始画面对照与复算](exp020a/REPORT.md#复算与看图)

[EXP-015](exp015/REPORT.md) 发现，直接 BC7 回拟合后，G2 组内共享输出的理论下界占整数端点总 MSE 的 33.03%。[EXP-016](exp016/REPORT.md) 进一步确认，分组均值加秩 2 差分可让单链 G2 的 41 点平均 PSNR 在联合训练后提高 0.851 dB。与同轮共享 B0 相比，含参数的载荷少 19.44%，连续内点平均低 1.083 dB。

[EXP-019A](exp019a/REPORT.md) 复用同一批联合训练权重。在 RTX 5060 的 1440p 连续 LOD 测试中，预合并端点矩阵并用 `switch` 选择端点，保留秩 2 画质，原始解码耗时从 0.952 降至 0.160 ms。相对 B0 的配对中位差为 +0.0715 ms，进入 +0.10 ms 预算。LOD 0.5 与 1.5 每两列交错时仍多用 0.1508 ms。

[EXP-019B](exp019b/REPORT.md) 在相同的 Rank2 计算上按三组选择权重。与同轮重测的六端点版相比，连续 LOD 慢 0.00071 ms，0.5 / 1.5 交错时快 11.71%，固定 1.5 时慢 33.25%。三路版将 10 通道运行时参数降到 1,632 B。交错时相对 B0 仍多用 0.1217 ms，超出预算。

| 实验 | 要回答的问题 | 当前状态 |
|---|---|---|
| [EXP-015 · BC7 基线与误差分解](exp015/README.md) | 传统 BCn、双链 B0、单链 G2 各自花多少字节，画质损失来自哪里？ | [已完成 · 报告](exp015/REPORT.md) |
| [EXP-016 · 分组仿射、低秩差分与 Tiny MLP](exp016/README.md) | 同一组特征能否预测尺度差异，联合训练后比双链 B0 还差多少？ | [已完成 · 报告](exp016/REPORT.md) |
| [EXP-017 · 特征分辨率与网络容量](exp017/README.md) | 同等纹理预算下单链是否占优，缩小单链还可省多少？ | [017A/B 已完成 · 报告](exp020a/REPORT.md) |
| [EXP-018 · BC7 量化感知训练与选块](exp018/README.md) | 单条 BC7 链、原尺寸与 Rank2 不变，优化端点、索引和选块能追回多少画质？ | [已完成 · 报告](exp018/REPORT.md) |
| [EXP-019 · 桌面 GPU 着色器与性能分析](exp019/README.md) | 在哪些访问模式下受带宽、过滤或计算限制？ | 已完成寻址对照，硬件归因待验证 |
| [EXP-019A · Rank2 权重预合并与着色器寻址](exp019a/README.md) | 同一份 Rank2 权重能否保持画质并缩短 1440p 解码时间？ | [已完成 · 报告](exp019a/REPORT.md) |
| [EXP-019B · 按组选择 Rank2 权重](exp019b/README.md) | 原始 Rank2 只做三路组选择，能否保留速度并降低交错 LOD 的代价？ | [已完成 · 报告](exp019b/REPORT.md) |
| [EXP-020 · 多材质场景与动态稳定性](exp020/README.md) | 真实镜头、纹理驻留和各向异性过滤会怎样改变结论？ | [020A 已完成 · 报告](exp020a/REPORT.md)，引擎驻留待测 |
| [EXP-021 · 可玩场景与开源游戏](exp021/README.md) | 单链能否保住实际游戏镜头的画质，能释放多少纹理空间，整帧多花多少时间？ | [Godot B1～B4 已完成 · 报告](exp021b/REPORT.md) · [复算表](exp021b/analysis/) |
| [EXP-022A · Godot 单链解码加速](exp022a/README.md) | 保持现有纹理与权重，能否缩小单链与双链在实际镜头中的耗时差？ | [已完成 · 报告](exp022a/REPORT.md) · [复算表](exp022a/analysis/) |
| [EXP-023A · 原尺寸投影](exp023a/README.md) | 范围校准和双线性求解能否改善单链画质，双链接受相同优化后表现如何？ | [已完成 · 报告](exp023a/REPORT.md) · [复算表](exp023a/analysis/) |
| [EXP-024 · 原尺寸联合训练模型](exp024/README.md) | 复用 TRAIN-001 模型时，单链能保留多少游戏画质，GPU 与显存成本如何？ | [计划 · 等待训练基准](../training/train001/README.md) |
| [EXP-025 · Sponza 中庭画质对照](exp025/README.md) | 固定 4 张 1K 材质和 5 个机位，比较同网格和近等字节下的单链、双链、直接 BC7 与参考画面 | [已完成 · 报告](exp025/REPORT.md) · [截图](exp025/data/screenshots/) · [复算表](exp025/analysis/) |
| [EXP-026 · 单链 LOD 与推理](exp026/README.md) | 换物理层、移动低秩配对或改进 BC7 编码，能否降低跨组误差与 GPU 耗时？ | [已完成 · 报告](exp026/REPORT.md) · [截图](exp026/data/screenshots/) · [复算表](exp026/analysis/) |
| [EXP-027 · 运行时与过滤](exp027/README.md) | 对直接 BC7 和 B0，单链的解码及视口开销有多少，硬件 AF 是否能锁层？ | [已完成 · 报告](exp027/REPORT.md) |
| [EXP-028 · 多材质与 FR](exp028/README.md) | 提高替换覆盖率后，画质、部署字节和帧时间如何变化？ | [已完成 · 报告](exp028/REPORT.md) |

各目录的 README 记录实验设计。已完成的实验附执行说明、原始数据和复算代码，见 [EXP-015 执行与复算](exp015/EXPERIMENT_PLAN.md)。

## 已有证据与目标

[EXP-014](../ntc_lab/reports/exp014/REPORT.md) 在 RTX 5060 Ti 上测得，三个 256² 材质的 BC7 单链纹理净字节比 B0 少 20.01%。G2 的 41 个 LOD 平均 PSNR 低 1.32 dB，连续 UV 解码耗时中位差为 +9.61%。该轮 GPU 原生采样 BC7，但特征之前经过 ASTC 优化和再编码。4096² 测试使用合成纹理，只回答访问与耗时问题。

[EXP-018](exp018/REPORT.md) 保留原尺寸单条 BC7 Mip 链，相对 B0 的纹理净字节少 20.01%。选块并回拟合后，单链与双链的连续内点均值分别提高 0.954 和 1.520 dB。单链在 LOD 0 平均落后 0.268 dB，35 个内点平均落后 1.649 dB。[EXP-017B](exp020a/REPORT.md) 测了 29.56%、38.70% 和 54.98% 三档，仍需改善连续 LOD 画质。

下表保留早期相对完整双链 B0 的筛选目标。新实验按[统一评测约定](EVALUATION.md)列出当轮预算，分别与直接 3×BC7、完整 B0 及近等字节 B0 比较。

| 维度 | 暂定研究目标 |
|---|---|
| 纹理净载荷 | 比 B0 少 30%～50%，同时报告含参数的总 bpp |
| 画质 | LOD 0 和连续 LOD 内点平均 PSNR 分别损失小于 0.5 dB |
| GPU 时间 | 1440p 全屏解码相对 B0 额外耗时小于 0.1 ms，另测完整场景 |
| 部署 | 一条 BC7 特征链，解码参数小于 2 KiB，支持随机 UV 访问 |

## 协作与归档

- 提出新方向前，先查相关论文、公开实现和历史实验，记录可比条件、反例和下一轮能验证的假设。
- 计划中列出画质、压缩率、推理性能的对照和容差。报告逐项写出变化及适用条件。涉及 LOD 或过滤的改动，立项时一并安排斜视、运动和对应的 GPU 计时。
- 每轮的脚本、配置、着色器和测试放在 `pc/expNNN/`。PC 专用的共享实现可放在 `pc/common/`。既有实验和资料保留在原路径。
- 本地 Agent 按该轮执行单跑实验、校验并上传 `pc/expNNN/data/` 的原始记录。从 EXP-024 起，按该轮清单一并上传指定游戏截图及署名。数据集继续放在本地 `datasets/`，检查点、日志、缓存放在已被 Git 忽略的 `pc/runs/expNNN/`。
- 数据回传后，在同一目录提交复算脚本、`analysis/` 下的派生表图与 `REPORT.md`，并在上表更新状态及报告链接。

已有克隆可从仓库根目录切到 PC 分支。首次获取时使用下列命令。

```powershell
git fetch origin refs/heads/pc:refs/remotes/origin/pc
git switch -c pc origin/pc
```

本地已有 `pc` 分支时，使用 `git switch pc` 和 `git pull --ff-only origin pc`。
