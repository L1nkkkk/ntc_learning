# 离线训练与编码研究

[仓库首页](../README.md) · [训练线最新版本](https://github.com/L1nkkkk/ntc_learning/tree/training/training) · [PC 线最新版本](https://github.com/L1nkkkk/ntc_learning/tree/pc/pc)

**研究问题**　在固定解码器结构、材质输入和部署预算下，编码器能达到什么画质？达到同一画质分别需要多少时间和训练显存？

本线使用 `training` 分支和 `TRAIN-NNN` 编号。起点是 [EXP-023A](../pc/exp023a/REPORT.md) 完成后的 `pc` 分支。当前先用桌面 BC7 验证，后续可在统一输入与评价流程下单列 ASTC。历史实验、原始记录与依赖保留原路径。

## 首轮共用模型

[TRAIN-001](train001/README.md) 训练并验收原尺寸 B0 和 G2，记录训练成本、质量与压缩块。随后 [EXP-024](../pc/exp024/README.md) 读取同一批模型，在 Godot 中测游戏画面、GPU 时间与显存。每个模型只训练一次，双方报告引用同一模型哈希。[首轮报告](train001/REPORT.md) 已完成。相近总字节的 1K 简单地板对照中，G2 近景领先、跨尺度平均落后，四组部署排名在 QAT 候选处首次反转。18 模型矩阵和场景回放仍在计划中。

[023A 的 256² 对照](../pc/exp023a/analysis/profiles.csv)中，G2 在 35 个非整数 LOD 上的均值从联合训练的 41.448 dB 降到重新投影后的 30.287 dB。保留两种编码流程的独立结果，先建立原尺寸联合训练对照，再测快速投影节省的时间及其质量代价。

## 研究安排

| 编号 | 问题 | 状态 |
|---|---|---|
| [TRAIN-001 · 原尺寸联合训练](train001/README.md) | 1K、2K、4K 的单链与双链能达到什么画质，分别需要多少时间和训练显存？ | [1K 预试已验收](train001/REPORT.md)，正式预算待定 |
| [TRAIN-002 · 快速特征投影](train002/README.md) | 固定解码头以后，损失来自特征边界、目标函数、收敛还是选块？ | 承接原 EXP-023B 草案 |
| [TRAIN-003 · 分块与流式训练](train003/README.md) | 能否在保持跨块过滤和共享参数一致的同时降低显存峰值？ | 可行性计划 |
| TRAIN-004 · 渐进式多分辨率训练 | 低分辨率初始化能节省多少大图训练时间？ | 候选 |
| TRAIN-005 · 交替优化 | 交替求解特征和解码器能否优于联合更新？ | 候选 |
| TRAIN-006 · BC7 量化感知训练 | 量化、端点与选块各影响多少部署质量？ | 候选 |
| TRAIN-007 · 跨材质预训练 | 对未见材质，预训练成本能否由后续编码节省摊销？ | 候选 |
| [TRAIN-008 · Shift XR2 训练加速](train008/README.md) | 合并采样、解析初值和 BC7 候选优化能否缩短同质量编码时间？ | [正式报告](train008/REPORT.md)，3,000 步配对耗时比中位数 2.02 倍，1,500 步未通过同质量筛选 |
| [TRAIN-009 · Shift XR2 分层 BC7 编码](train009/README.md) | 按层选择能否补回 1,500 步的质量损失，精简 QAT 能否缩短同质量编码时间？ | [正式报告](train009/REPORT.md)，ALC 补回 Q35 均值，近景仍低 0.20 dB，未触发同质量计时 |

## 分支与归档

- 训练代码和离线结果在 `training/trainNNN/` 下维护。PC 的着色器、游戏回放和运行时报告在 `pc/expNNN/` 下维护。跨分支读取正式产物时记录提交号和清单哈希。两个分支从共同提交分开后，目录中的对方代码只代表同步时的版本。
- 本机 Agent 按每轮执行单运行、校验并上传 `data/` 原始数值与可移植清单。分析、图表和 `REPORT.md` 在数据返回后补充。记录训练时间时区分从零开始、复用已有权重和恢复检查点。报告峰值时说明采集范围及工具。
- 训练、验证和最终留出 UV 分开。先查相关论文、公开实现与历史实验，再固定控制变量和评价方法。沿用 [PC 评测约定](../pc/EVALUATION.md) 中的码率与画质口径，另列离线成本和失败样本。
- `training/runs/` 和 `pc/runs/` 由根目录的 [忽略规则](../.gitignore) 覆盖。权重、特征链、原始贴图、缓存、日志都保留在本机。PC 场景截图随对应的 PC 实验归档，见 [EXP-024 截图约定](../pc/exp024/README.md)。

## 使用已有克隆

先确认本地改动已妥善保存，当前没有任务正在读写同一工作区。首次从远端获取训练分支可执行以下命令。

```powershell
git fetch origin refs/heads/training:refs/remotes/origin/training
git switch -c training origin/training
```

已有本地分支时，使用 `git switch training` 和 `git pull --ff-only origin training`。在同一克隆中切换分支会保留被忽略的模型缓存。若使用独立 worktree，两边需要指向同一份本机产物目录，单独拉取 Git 清单无法恢复模型。
