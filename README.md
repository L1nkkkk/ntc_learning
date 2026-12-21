# ntc_learning

Learning workspace for neural texture compression, focused on **FNTC** (Fast NTC),
with NVIDIA RTXNTC as background reference.

## 研究入口

| 研究线 | 维护分支 | 当前工作 |
|---|---|---|
| [Mac 与 Metal](mac/README.md) | [mac](https://github.com/L1nkkkk/ntc_learning/tree/mac/mac) | [MAC-001](mac/mac001/README.md) 在 Apple M4 上核验 ASTC 和 BC7 的上传、采样和过滤 |
| [PC 架构与运行时](https://github.com/L1nkkkk/ntc_learning/tree/pc/pc) | [pc](https://github.com/L1nkkkk/ntc_learning/tree/pc) | [EXP-026](pc/exp026/REPORT.md) 单链 Shift XR2 与 BC7 推理基准 |
| [离线训练与编码](https://github.com/L1nkkkk/ntc_learning/tree/training/training) | [training](https://github.com/L1nkkkk/ntc_learning/tree/training) | [TRAIN-009](https://github.com/L1nkkkk/ntc_learning/blob/6fa0452220ec0e614a9c6162bde236601b31f5be/training/train009/REPORT.md) 比较训练预算和 BC7 编码策略 |

当前为 `mac` 分支。M4 首次运行请直接看 [Mac 快速开始](mac/README.md) 或 [本机执行单](mac/mac001/AGENT_PROMPT.md)，无需下载场景和训练依赖。其他两线按各自分支维护。

## Layout

```
ntc_learning/
├── references/        Sponza screenshots per scene: GT / Baseline (likely ASTC 6x6) / FNTC_Recompressed  [Git LFS]
├── tools/compare.py   PSNR / SSIM of Baseline and FNTC against GT  -> results/
├── pc/                Desktop BC7, shaders, gameplay captures and GPU benchmarks
├── mac/               Apple Silicon, Metal sampling, ASTC and BC7 inference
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

## Windows / PC setup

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
