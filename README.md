# ntc_learning

Learning workspace for neural texture compression, focused on **FNTC** (Fast NTC),
with NVIDIA RTXNTC as background reference.

PC 端研究从 [pc/](pc/README.md) 进入，涵盖 EXP-015 至 EXP-020 的 BC7 基线、轻量解码器和桌面 GPU 验证。

## Layout

```
ntc_learning/
├── references/        Sponza screenshots per scene: GT / Baseline (likely ASTC 6x6) / FNTC_Recompressed  [Git LFS]
├── tools/compare.py   PSNR / SSIM of Baseline and FNTC against GT  -> results/
├── experiments/       My own training runs, configs, scripts (one subfolder per experiment)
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
