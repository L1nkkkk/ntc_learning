# EXP-009 Experiment Plan: FNTC-G2-SCA

## Scope
- Architecture: G2 grouped mip sharing (`X_k = concat(G_{2k}, G_{2k+1})`) with shared channel attenuation `s in R^8` on odd LODs and exact linear continuous LOD blending.
- Baselines: EXP-008 `B0_Dual_6x6_6x6`, `B1_Dual_8x6_6x6`, `D1_FixedRole`, `D1_Bias`, `D2_FixedMod`, `G2_Grouped`.
- Evaluation protocol: 131,072 uniform random UVs (same batch for all architectures/LODs), integer LOD 0..5, continuous LOD list, dense sweep, E_delta, error decomposition, boundary/continuity metrics, per-PBR-property metrics.

## Implementation Map
- `configs/exp009_sca.yaml`: config.
- `src/ntc_lab/exp009_infra.py`: SCAG2Model (V0..V8), byte accounting, scale helpers.
- `src/ntc_lab/exp009_eval.py`: random-UV protocol, continuous sweep, E_delta, decomposition.
- `src/ntc_lab/exp009_engine.py`: training objectives L0/L1/L2/L3, PBR attribute weighting, weak high-pass regularization.
- `src/ntc_lab/exp009_tasks0_1.py`: Task 0 baseline audit and protocol checks.
- `src/ntc_lab/exp009_task1.py`: Task 1 cross-scale residual PCA/SVD.
- `src/ntc_lab/exp009_tasks2_3.py`: Task 2 V0..V8 ablation; Task 3 training objectives.
- `src/ntc_lab/exp009_task4.py`: Task 4 channel scale/FFT/gradient/contribution analysis and high-pass ablation.
- `src/ntc_lab/exp009_task5.py`: Task 5 joint ASTC block search + dual baselines + ASTC binary export.
- `src/ntc_lab/exp009_benchmark.py`: Task 6 PyTorch CUDA uncompressed benchmark + theoretical fetch model.
- `src/ntc_lab/exp009_task7.py`: Task 7 dynamic rendering, temporal error, comparison figures/GIF.
- `src/ntc_lab/exp009_plots.py`: figures.
- `src/ntc_lab/exp009.py`: unified pipeline; CLI registered as `ntc_lab.cli exp009`.
- `tests/test_exp009.py`: algebra, degeneration, E_delta, decomposition, Jacobian fast-path, byte accounting, protocol smoke.

## Phases & Commands
Run from `ntc_lab`:

```powershell
# Unit tests
.venv\Scripts\python.exe -m pytest tests/test_exp009.py -v

# Phase 1 (256^2 architecture/training analysis, 3 representative materials seed 0)
.venv\Scripts\python.exe -m ntc_lab.cli exp009 --config configs/exp009_sca.yaml --phases phase1 --tasks 2 --materials stone_paving070,ground_068,metal_plates013 --seeds 0 --alt-rounds 1
.venv\Scripts\python.exe -m ntc_lab.cli exp009 --config configs/exp009_sca.yaml --phases phase1 --tasks 3 --materials stone_paving070,ground_068 --seeds 0 --alt-rounds 1
.venv\Scripts\python.exe -m ntc_lab.cli exp009 --config configs/exp009_sca.yaml --phases phase1 --tasks 4,4h --materials stone_paving070,ground_068 --seeds 0
.venv\Scripts\python.exe -m ntc_lab.cli exp009 --config configs/exp009_sca.yaml --phases phase1 --tasks 7 --materials stone_paving070 --seeds 0

# Phase 2 (512^2 baseline protocol & PCA)
.venv\Scripts\python.exe -m ntc_lab.cli exp009 --config configs/exp009_sca.yaml --phases phase2 --tasks 0,1
.venv\Scripts\python.exe -m ntc_lab.cli exp009 --config configs/exp009_sca.yaml --phases phase2 --tasks 5 --materials stone_paving070,ground_068 --seeds 0 --size 256 --alt-rounds 2
.venv\Scripts\python.exe -m ntc_lab.cli exp009 --config configs/exp009_sca.yaml --phases benchmark --tasks 6 --benchmark-repeats 3

# Figures
.venv\Scripts\python.exe -m ntc_lab.cli exp009 --config configs/exp009_sca.yaml --phases figures
```

## Acceptance Metrics
- Balanced: >=20% full mip payload savings vs B0, LOD0 drop <=0.3 dB, continuous LOD drop <=0.5 dB, render drop <=0.5 dB, E_delta significantly better than G2, shader cost increase <=5% in uncompressed reference, intra-group 2 fetches + 1 decoder.
- Performance/Compact: 20%-40% savings with block-size search, compare against matched-budget dual baselines.

## Status (Executed Scope)
- Completed: Task 0 (9 materials), Task 1 (9 materials, 512^2), Task 2 (3 materials, 256^2, V0-V8), Task 3 (main 2 materials + lambda/attr 1 material), Task 4 (2 materials x 4 variants + high-pass), Task 5 (2 materials, 256^2, 4 blocks + 5 dual baselines), Task 6 (512^2 full matrix + 1080p/1440p key subset), Task 7 (stone_paving070 dynamic sequence).
- Not executed (pending): full Phase 3 (9 materials x 3 seeds x 512^2), Phase 4 (1024^2), 512^2 block search, native mobile ASTC hardware shader benchmark, MP4 encoding (GIF fallback provided).

## Honest Boundaries
- Native hardware ASTC TMU sampling is unmeasured on RTX 5060 (`textureCompressionASTC_LDR=false`). Task 6 timings are PyTorch CUDA uncompressed feature-grid references only.
- HLSL/GLSL files are reference implementations, not engine-compiled production shaders.
