# ntc_learning

Learning workspace for neural texture compression, focused on **FNTC** (Fast NTC),
with NVIDIA RTXNTC as background reference.

## 研究入口

| 研究线 | 维护分支 | 当前工作 |
|---|---|---|
| [LFNTC 2.0](lfntc2/README.md) | [lfntc2](https://github.com/L1nkkkk/ntc_learning/tree/lfntc2/lfntc2) | [Shift XR2 论文版与同机位渲染对照](lfntc2/paper/README.md) · [游戏里的一块地砖，为什么要存这么多张图？](lfntc2/lf2_004/BLOG.md) · [技术详版](lfntc2/lf2_004/BLOG-TECHNICAL.md) · [LF2-004 同步数双链与单链报告](lfntc2/lf2_004/REPORT.md) · [本地执行单](lfntc2/lf2_004/AGENT_PROMPT.md) · [LF2-003 单链与蒸馏报告](lfntc2/lf2_003/REPORT.md) · [LF2-002 教师报告](lfntc2/lf2_002/REPORT.md) · [LF2-001 技术报告](lfntc2/lf2_001/REPORT.md) |
| [PC 架构与运行时](https://github.com/L1nkkkk/ntc_learning/tree/pc/pc) | `pc` | [EXP-026](https://github.com/L1nkkkk/ntc_learning/blob/35bf84c43e1f7e5fd29967cf7b349fffa491ab2d/pc/exp026/REPORT.md) 保留 Shift XR2 运行时 |
| [离线训练与编码](training/README.md) | [training](https://github.com/L1nkkkk/ntc_learning/tree/training/training) | [TRAIN-009](training/train009/REPORT.md) 分层 BC7 与短训练对照 |

本分支基于 TRAIN-009。LF2-001 在独立目录内更换离线训练与编码方法，沿用 PC 线的解码格式和着色器。

## Layout

```
ntc_learning/
├── references/        Sponza screenshots per scene: GT / Baseline (likely ASTC 6x6) / FNTC_Recompressed  [Git LFS]
├── tools/compare.py   PSNR / SSIM of Baseline and FNTC against GT  -> results/
├── pc/                Desktop BC7, shaders, gameplay captures and GPU benchmarks
├── training/          Offline encoding, training costs and quality comparisons
├── ntc_lab/           Shared environment, material loaders and earlier experiments
├── experiments/       Earlier training runs, configs and scripts
├── docs/              Learning notes
├── third_party/       Upstream code as git submodules (do not edit; fork first if changes are needed)
│   ├── NeuralTextureTraining/   JackFishxxx/NeuralTextureTraining @ branch FNTC  (main focus)
│   └── RTXNTC/                  NVIDIA-RTX/RTXNTC  (reference)
└── results/           Generated metrics / diff maps (git-ignored)
```

Large texture datasets go in `datasets/` (git-ignored); sync them via cloud drive.

## New machine setup

```powershell
git lfs install
git clone --recurse-submodules https://github.com/L1nkkkk/ntc_learning.git
cd ntc_learning
# Choose the PC branch here, or use git switch training for offline encoding.
git switch pc
# RTXNTC has its own nested submodules, only needed if building it:
git -C third_party/RTXNTC submodule update --init --recursive
```

## Quick start

```powershell
python tools/compare.py --diff results/diff
```

学习入口：[ntc_explainer.html](ntc_explainer.html) —— 带真实训练产物与 Sponza 对比图的图文讲解，
浏览器直接双击打开。图片素材由 `tools/make_explainer_assets.py` 从 `references/` 与 `results/` 生成。

## Learning path

1. Read the FNTC write-up: https://www.cnblogs.com/KillerAery/p/19284313
2. Run FNTC training (`third_party/NeuralTextureTraining`, `config_pc.yaml` / `config_mobile.yaml`) on a 1k PBR set; export DDS feature grids + `network_data.npz`.
3. Read `model.py`: hash grid, quantization-aware training, export.
4. UE5 integration: https://github.com/JackFishxxx/UnrealEngine/tree/5.5.1-FNTC (needs Epic-linked GitHub account).
5. RTXNTC docs for contrast: STF filtering, Inference on Sample / Load / Feedback.
