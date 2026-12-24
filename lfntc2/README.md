# LFNTC 2.0

在现有 Shift XR2 的部署预算内研究两件事。增加离线计算能否缩小与双链 B0 的画质差距？同等画质下，哪些 GPU 优化能减少单张材质从读入到验收的时间？

| 实验 | 工作内容 | 本机入口 |
|---|---|---|
| [LF2-001](lf2_001/README.md) | 动态 LOD 合批训练、CUDA Graph、真实 BC7、分层选块与尺度差分蒸馏 | [Windows Agent 执行单](lf2_001/AGENT_PROMPT.md) |

本线维护在 `lfntc2` 分支，基于 [TRAIN-009](https://github.com/L1nkkkk/ntc_learning/tree/6fa0452220ec0e614a9c6162bde236601b31f5be/training/train009)。[PC](https://github.com/L1nkkkk/ntc_learning/tree/pc/pc) 维护运行时，[training](https://github.com/L1nkkkk/ntc_learning/tree/training/training) 保留历史训练对照。Apple Silicon 与 ASTC 另行评测。

模型、缓存及日志留在本机 `lfntc2/runs/`。正式数值归档由本机 Agent 校验后提交，分析与报告另做。
