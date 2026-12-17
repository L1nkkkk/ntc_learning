# ntc_learning

Learning workspace for neural texture compression, focused on **FNTC** (Fast NTC),
with NVIDIA RTXNTC as background reference.

## 研究入口

| 研究线 | 维护分支 | 当前工作 |
|---|---|---|
| [PC 架构与运行时](pc/README.md) | [pc](https://github.com/L1nkkkk/ntc_learning/tree/pc/pc) | [EXP-024](pc/exp024/README.md) 比较原尺寸 Godot 画质、GPU 时间与显存 |
| [离线训练与编码](training/README.md) | [training](https://github.com/L1nkkkk/ntc_learning/tree/training/training) | [TRAIN-001](training/train001/README.md) 建立 1K～4K 联合训练基准 |

两线共用一次训练结果。先在训练线记录编码成本并验收模型，再由 PC 线核对模型哈希并回放。两项均处于计划阶段。最近的实测见 [EXP-023A](pc/exp023a/REPORT.md)。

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
