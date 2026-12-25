# Mac 研究线 · Apple Silicon 上的神经纹理推理

**在同一台 MacBook M4 上，Shift XR2 单链从 BC7 换成 ASTC，能省多少字节，损失多少画质，整段解码需要多少 GPU 时间？**

[MAC-001 预检](mac001/README.md) · [本机执行单](mac001/AGENT_PROMPT.md) · [PC 线](https://github.com/L1nkkkk/ntc_learning/tree/pc/pc) · [训练线](https://github.com/L1nkkkk/ntc_learning/tree/training/training)

[LRO-AF · M4 过滤探针](lro_af/README.md) · [合并执行单](lro_af/AGENT_PROMPT.md)

## 快速开始

在有图形桌面的 M4 Mac 上安装 [Godot 4.7.2 标准版](https://godotengine.org/download/archive/4.7.2-stable/)，打开一次后退出。已有独立 `mac` 工作区可直接运行后三条命令。新机器只需 Git、Bash 和 Godot。

```bash
git clone --filter=blob:none --single-branch --branch mac --sparse https://github.com/L1nkkkk/ntc_learning.git ntc-mac
cd ntc-mac
git sparse-checkout set mac
bash mac/mac001/run.sh test
bash mac/mac001/run.sh run
bash mac/mac001/run.sh verify
```

无需初始化子模块、安装 CUDA 或下载 Sponza。已有独立预检包结果时，按[导入步骤](mac001/README.md#复用已有结果)复核即可。脚本不自动推送。

## 研究范围

本线从 [pc 的 35bf84c](https://github.com/L1nkkkk/ntc_learning/commit/35bf84c43e1f7e5fd29967cf7b349fffa491ab2d) 分出，独立使用 `mac` 分支、`mac/macNNN/` 目录和 `MAC-NNN` 编号。原有 `pc/` 与 `training/` 目录保留分支起点的历史快照。跨分支对照按提交号引用。

| 阶段 | 要回答的问题 | 状态 |
|---|---|---|
| [MAC-001](mac001/README.md) | Godot 的 Metal 后端能否上传完整 Mip 链并正确过滤各格式？ | 已提供脚本，待 M4 实测 |
| MAC-002 | 固定同一份浮点特征、头和尾图后，BC7 与不同 ASTC 块尺寸的字节和画质差多少？ | 计划，先看预检 |
| MAC-003 | 采样、完整 Shift XR2 解码和 Sponza 回放各自消耗多少 GPU 时间？ | 计划，先验收模型读回 |

MAC-001 使用合成块。它不产出神经纹理模型，也不计时。后续实验以实测通过的格式为准。M4 结果独立报告，不能直接外推到 iPhone、Android 或桌面 NVIDIA GPU。

## 三条线如何衔接

| 分支 | 负责内容 | 对照依据 |
|---|---|---|
| [training](https://github.com/L1nkkkk/ntc_learning/tree/training/training) | Windows 上的浮点训练、编码、离线质量与耗时 | [TRAIN-009](https://github.com/L1nkkkk/ntc_learning/blob/6fa0452220ec0e614a9c6162bde236601b31f5be/training/train009/REPORT.md) 的 3,000 步长训练是当前参考 |
| [pc](https://github.com/L1nkkkk/ntc_learning/tree/pc/pc) | Shift XR2 解码定义、桌面 Vulkan 和 BC7 基准 | [EXP-026 报告](../pc/exp026/REPORT.md) 与 [Shader](../pc/exp026/shader26.py) |
| [mac](https://github.com/L1nkkkk/ntc_learning/tree/mac/mac) | Metal 上的格式验证、部署读回、画面和 GPU 计时 | 在同一台 Mac 比较可用格式，保留独立数据和报告 |

正式交接时记录源材质、训练提交、配方、种子、浮点检查点和各部署文件的 SHA-256。比较格式时从同一份未压缩特征分别编码 BC7 与 ASTC，保持解码头、尾图、UV、LOD 和参考图一致。BC7 解码后再压 ASTC 会叠加一次有损压缩，不能用作主对照。若做格式专用回拟合，单列成本与收益。

先比较同字节的 BC7 与 ASTC 4×4，再看 5×5、6×6 的压缩收益。1K Shift XR2 沿用 820 B 的 FP16 头和 8,184 B 的尾图时，三档总载荷依次为 **1,407,132 B、909,084 B、635,292 B**。这些是按布局算出的文件字节，实际显存分配和耗时需另测。

每轮原始记录放在 `mac/macNNN/data/`，本地运行目录为 `mac/runs/`，大文件和跨机传递的模型放在 `mac/local/`。本机 agent 仅上传执行单列出的数据，后续复算、结论和报告单独提交。
