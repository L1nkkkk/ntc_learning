# LFNTC 2.0

在现有 Shift XR2 的部署预算内研究两件事。增加离线计算能否缩小与双链 B0 的画质差距？同等画质下，哪些 GPU 优化能减少单张材质从读入到验收的时间？

[论文版 · Shift XR2 单链神经纹理压缩的设计与评测](paper/README.md) · [原始材质、直接 BC7 与神经方案的同机位截图](paper/gallery.md)

[大众版 · 游戏里的一块地砖，为什么要存这么多张图？](lf2_004/BLOG.md) · [技术详版 · 砍掉一条 Mip 链，省下的 20% 值吗？](lf2_004/BLOG-TECHNICAL.md)

| 实验 | 工作内容 | 本机入口 |
|---|---|---|
| [LF2-004R](lf2_004r/README.md) | [Sponza 实景回放](lf2_004/BLOG-TECHNICAL.md) · 两条路线的 120 帧，目标区 PSNR 均为完整双链 > 单链 > 近等字节双链。附同机位截图与材质分配估算 | [原始数据](lf2_004r/data/) · [结果复算](lf2_004r/analyze.py) |
| [LF2-004](lf2_004/README.md) | [技术报告](lf2_004/REPORT.md) · 双方同样续训后，完整 B0 的 Q35 比 XR2 高 0.657 dB。近等字节下 XR2 比 B0 913 高 2.891 dB。[256² 小实验](lf2_004/analysis/pilot/README.md) | [Windows Agent 执行单](lf2_004/AGENT_PROMPT.md) |
| [LF2-003](lf2_003/README.md) | [技术报告](lf2_003/REPORT.md) · 四套 1K 材质的 Joint + ALC 比仅预训练的 B0 少用 19.87% 载荷，Q35 提高 1.197 dB。大教师差分蒸馏未带来额外收益 | [Windows Agent 执行单](lf2_003/AGENT_PROMPT.md) |
| [LF2-002](lf2_002/README.md) | [技术报告](lf2_002/REPORT.md) · 四套 1K 材质都选中 T-Large，浮点留出 Q35 为 62.838 dB。学生部署结果见 LF2-003 | [Windows Agent 执行单](lf2_002/AGENT_PROMPT.md) |
| [LF2-001](lf2_001/README.md) | [技术报告](lf2_001/REPORT.md) · Graph + Base 配对加速 2.07×。分层编码 ALC 把相对 B0 的 Q35 差距缩至 0.289 dB | [Windows Agent 执行单](lf2_001/AGENT_PROMPT.md) |

本线维护在 `lfntc2` 分支，基于 [TRAIN-009](https://github.com/L1nkkkk/ntc_learning/tree/6fa0452220ec0e614a9c6162bde236601b31f5be/training/train009)。[PC](https://github.com/L1nkkkk/ntc_learning/tree/pc/pc) 维护运行时，[training](https://github.com/L1nkkkk/ntc_learning/tree/training/training) 保留历史训练对照。Apple Silicon 与 ASTC 另行评测。

模型、缓存及日志留在本机 `lfntc2/runs/`。本机 Agent 校验后只提交各实验的原始数值。LF2-001 的[原始数据](lf2_001/data/)与[报告复算脚本](lf2_001/analysis/report_lf2.py)可单独使用。
