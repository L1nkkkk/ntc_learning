# LFNTC Next-Gen Architecture Seal Report (FBR-006 → FBR-007 → FBR-008)

**Date**: 2027-01-02  
**Hardware**: NVIDIA GeForce RTX 5060 Ti (15.9 GiB VRAM, Blackwell), Godot 4.7.2 Vulkan Forward+  
**Dataset**: 21 Sponza PBR materials (`1024×1024`, 11-mip BC7, `1.40 MB` single chain = **3.0× compression** vs `3×BC7` `4.19 MB`) + 5 High-Detail / 4D-Limit Stress Materials (3 CC0 2K PBR + 4-in-1 UV Atlas + 7D Orthogonal Decal Hell).

---

## 1. Locked-In Two-Tier Production Specification (Single-Chain 1.40 MB, 3.0× Storage Compression)

All sealed architectures operate strictly inside **ONE standard 11-mip `1024×1024` BC7 texture chain (`1,398,128 B`, exact 3.0× storage compression vs `3×BC7` `4,194,384 B`)** plus a tiny FP16 decoder weight vector (`160–202 B`), verified bit-for-bit on Vulkan hardware readback (`max_mae <= 0.00019`, `mixed = 0.00e+00`, mobile end-to-end FP16 drift `<= 0.0035 dB`).

**Official 21-Material Universal Baselines (9-channel)** vs **Optional Positive-Hemisphere Fast Paths (8-channel, `weave` single-material Vulkan-verified)**:

| Tier & Status | Architecture | Fetches | Outputs | Head (FP16) | UBO (`std140`) | `dot4` | Scope & Verified Evidence |
|---|---|---|---|---:|---:|---:|---|
| **Tier 1 (Official 21-mat Baseline)** | `res4_pbr` (`pure_res4`) | 1 (0 branch) | 9 ch | 202 B | 416 B | 22 | Universal 21/21 Sponza baseline; 1-fetch; AF4 1440p frame faster than `3×BC7`; curved/smooth low-freq manifolds |
| **Tier 2 (Official 21-mat Baseline)** | **`anchor_f3_iso`** | 1–2 (`if l<3`) | 9 ch | **180 B** | **384 B** | **18** | **Flagship universal 21/21 Sponza baseline**: `F3=128²` Anchor + `F2/F3` Semantic Isolation + Lock-Base BC7 Compensation + 2-round ADMM; #1 in 21-mat Sponza AF1 & AF4 PSNR; rescues 7D orthogonal decals |
| *Tier 1 (8ch Candidate)* | `res4_8` (`Nz=sqrt`) | 1 (0 branch) | 8 ch | 184 B | 368 B | 20 | Positive-hemisphere (`Nz ≥ 0`) fast-path candidate: **`weave` single-material Vulkan verified** (`79.5 → 69.6 μs`, `-12.5%`); multi-material expansion pending |
| *Tier 2 (8ch Candidate)* | `anchor_f3_iso8` (`Nz=sqrt`) | 1–2 (`if l<3`) | 8 ch | 160 B | 320 B | 16 | Positive-hemisphere (`Nz ≥ 0`) fast-path candidate: **`weave` single-material Vulkan verified** (`65.1 μs` Ramp, `50.6 μs` L6) + `ortho_decal_hell` offline quality; multi-material expansion pending |

> **Asset Compatibility Boundary (Tangent-Space Normal Audit)**:  
> 19/21 Sponza materials and 5/5 CC0/stress materials satisfy `Nz ≥ 0`. However, two legacy Intel Sponza glTF relief assets (`crest`: 40.3% `Nz < 0`, `slot23`: 25.7% `Nz < 0`) contain inverted-Z baked normals and **cannot** use positive-hemisphere `Nz = sqrt(max(1 - Nx² - Ny², 0))` recovery. Accordingly, **the 9-channel variants (`res4_pbr` and `anchor_f3_iso`) remain the official universal production baselines**, and 8-channel variants require broader multi-material verification before promoting beyond `Nz ≥ 0` fast-path candidates.

---

## 2. Core Algorithmic Innovations Verified Across FBR-007 & FBR-008

1. **Calibrated Differentiable Cook-Torrance GGX + IBL PBR Relighting Loss (`pc/fbr007/pbr7.py`)** + **Shading-Aware 4×4 Gauss-Newton BC7 Dual-Plane Search & Per-Texel Index Refinement (`pc/fbr007/deploy7.py`)**:
   - Finite solid-angle light convolution (`ALPHA_LIGHT=0.14`, `E_SCALE=0.55`, `AMBIENT_STRENGTH=0.65`, `pbr_weight=1.0`) eliminates Dirac specular spikes while weighting albedo, normal, roughness, metallic, and AO by true shaded appearance.
   - Delivered **`+1.53 dB`** Sponza render PSNR at **+0 B / +0 μs** runtime overhead on `diag5`.
2. **Real-BC7 Proximal ADMM (`pc/fbr007/learn7.py`, `pc/fbr008/seal21.py`)**:
   - Alternates exact multi-mode Shading-Aware BC7 projection `q = BC7(z + u)` with smooth per-LOD filtered proximal Adam updates (`rho=0.25/0.60`) and damped dual updates — avoiding both Mode-6 rank collapse and discontinuous multi-mode STE instability.
   - **Controlled Attribution Note**: In the direct same-architecture FBR-007 `diag5` ablation (`casc4_pbr` vs `casc4_admm`, identical full-chain `F0..F10` float baseline), adding 2-round ADMM reduced `bc7Add` across 5/5 materials (`68.8 → 62.7e-6`, `-8.9%`), with net Vulkan readback `Q35 +0.043 dB` (`41.096 → 41.139 dB`) and Sponza AF1 render `+0.023 dB` (`45.349 → 45.372 dB`). In `anchor_f3_iso`, the logged `bc7_add_e6 = 25.3e-6` is **NOT directly comparable** to `res4_pbr`'s `51.8e-6`: in `seal21.py`, `anchor_f3_iso`'s `u8` reference already uses locked real `BC7(F3..F10)` from Stage 1 and only leaves `F0..F2` in float, whereas `res4_pbr`'s `u8` reference uses the full float chain `F0..F10`. Thus `anchor_f3_iso`'s overall pipeline gain is verified end-to-end, while isolating ADMM's standalone contribution inside `anchor_f3_iso` requires a future same-architecture, equal-budget ablation (with vs without ADMM against a unified full-float baseline).
3. **Rescued Same-Chain High/Low Split: Fixed Anchor `F3` (`128²`) + Lock-Base Real-BC7 Compensation + `F2/F3` Semantic Isolation (`pc/fbr008/seal21.py`)**:
   - Fixes all three failure modes of historical FBR-003 `d=1/2` and FBR-005 `Ramp05`:
     1. Single-hop fixed anchor at `F3` (`128×128 = 16 KB` BC7, `64×` finer than `F6`, cache-friendly with zero cascade blowup);
     2. Two-stage Lock-Base Compensation: Stage 1 deploys & freezes real multi-mode `BC7(F3..F10)` + `BaseHead`; Stage 2 fits `F0..F2` + `DetailHead` directly on the exact physical residual `GT - BaseHead(BC7(F3))`;
     3. **Strict `F2/F3` Semantic Isolation**: `zh` is clamped to `min(l, 2.0)` (strictly residual space `F0..F2`) and `zl` to `max(l, 3.0)` (strictly base space `F3..F10`), with exact 2×2 Jacobian ellipse singular-value clamping for hardware AF4 (`textureGrad`). On `weave`, this eliminated the `L2.5` dip (`+6.42 dB`), raised `Q35` by `+0.955 dB`, AF1 render by `+1.151 dB`, and hardware AF4 render by **`+2.113 dB`**!
   - Coherent warp-level skip `if (l < 3.0)` cuts far-surface `L6` compute from `76.7 → 53.7 μs` (9ch 21-mat median) / `50.6 μs` (8ch `weave`).

---

## 3. Full 21-Material Sponza Sealed Results (RTX 5060 Ti, Godot 4.7.2 Vulkan)

Source files: [seal21_vulkan_summary.txt](analysis/seal21_vulkan_summary.txt), [materials.csv](analysis/materials.csv).

### 3.1 21-Material Vulkan Hardware Readback & 1440p Compute Timing (μs)

| Arm | Storage (21 mats) | UBO | LOD0 (dB) | Q35 (dB) | n0P95 | L0 (μs) | **Ramp (μs)** | Split (μs) | Stripe (μs) | **RandUV (μs)** | **L6 (μs)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bc7` (3×BC7) | 88.0 MB (3 chains) | 0 B | 43.68 | 46.670 | 3.45° | 58.42 | 65.14 | 67.49 | 78.37 | 517.62 | — |
| `b0_full` | 36.8 MB (2 chains) | 336 B | 37.65 | 44.216 | 6.39° | 71.02 | 70.00 | 70.43 | 71.12 | 281.70 | — |
| `f6` (FBR-004) | 29.4 MB (1 chain) | 336 B | 37.16 | 41.898 | 6.24° | 75.36 | 74.03 | 74.77 | 75.17 | 135.68 | 72.59 |
| `pure` (FBR-006) | 29.4 MB (1 chain) | 192 B | 36.91 | 41.595 | 6.23° | **56.96** | **49.94** | **51.39** | **50.59** | 133.25 | **45.63** |
| **`res4_pbr` (Tier 1)** | **29.4 MB (1 chain)** | **416 B** | 37.50 | **42.852** | 6.98° | 79.60 | 78.59 | 79.39 | 79.50 | 136.00 | 77.36 |
| **`anchor_f3_iso` (Tier 2)** | **29.4 MB (1 chain)** | **384 B** | **37.55** | 42.682 | **6.55°** | 79.42 | **69.65** | 79.63 | 79.62 | **131.87** | **53.66** |

> **Offline Auto-Tier Selection Potential (Oracle Upper Bound, Not Yet Mixed-GPU Verified)**:  
> Selecting per material between `anchor_f3_iso` (8/21) and `res4_pbr` (13/21) by `Relit Q35` on pooled `holdA+holdB` yields offline metrics of `Q35 = 43.092 dB`, `LOD0 = 37.683 dB`, `Relit Q35 = 44.893 dB`, `Relit L0 = 40.608 dB`. **Methodological caveats**: (1) these `holdA+holdB` numbers use a different evaluation UV set/protocol than `B0`'s Vulkan readback (`LOD0 = 37.65`, `Q35 = 44.216`; note `res4_pbr` itself shifts `37.544` holdA+B vs `37.50` Vulkan), so direct comparison against `B0` is not apples-to-apples; (2) selection was performed in-sample on `holdA+holdB` without an independent validation split; and (3) no mixed-tier GPU scene benchmark has been run yet. Treat Auto-Tier as **offline selection potential**, pending independent-split selection and mixed-material GPU replay.

> **Storage Compression vs. Hardware Memory Bandwidth**:  
> Across 21 materials, texture storage compression is strictly **3.0×** (`29.4 MB` vs `88.0 MB`), and random-UV compute latency drops from `517.62 → 131.87 μs` (**3.93× speedup**). Actual L2/DRAM bandwidth savings (bytes fetched / GB/s) were **not directly measured via GPU hardware performance counters** (e.g., Nsight Compute) and must be reported separately from storage compression once counter profiling is performed.

### 3.2 Full 21-Material Sponza AF1: 6-Shot 1440×810 Render PSNR (dB) & 1440p Viewport GPU P50 (ms)

| Arm | walk0 | walk1 | walk2 | hold0 | hold1 | hold2 | **6-Shot Avg** | walk P50 | hold P50 | **Δ vs 3×BC7** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bc7` | 45.04 | 41.04 | 43.56 | 41.47 | 42.09 | 43.62 | 42.802 | 1.2467 ms | 1.2490 ms | `+0.0 / +0.0 μs` |
| `b0_full` | 39.83 | 36.12 | 38.43 | 36.38 | 37.00 | 38.34 | 37.683 | 1.2790 ms | 1.2825 ms | `+33.0 / +31.5 μs` |
| `f6` | 37.33 | 34.59 | 37.40 | 35.14 | 35.41 | 36.27 | 36.020 | 1.2530 ms | 1.2565 ms | `+9.0 / +7.5 μs` |
| `pure` | 37.17 | 34.07 | 36.65 | 34.55 | 35.00 | 35.98 | 35.571 | **1.2350 ms** | **1.2390 ms** | **`-7.3 / -8.0 μs`** |
| **`res4_pbr` (Tier 1)** | 38.42 | 34.11 | 37.18 | 34.49 | 35.08 | 36.79 | 36.012 | 1.2555 ms | 1.2570 ms | `+10.0 / +10.5 μs` |
| **`anchor_f3_iso` (Tier 2)** 🏆 | **38.84** | **34.87** | **37.46** | **35.20** | **35.84** | **37.21** | **36.571** | 1.2580 ms | 1.2585 ms | **`+14.0 / +12.0 μs`** |

### 3.3 Full 21-Material Sponza Hardware AF4: 6-Shot 1440×810 Render PSNR (dB) & 1440p Viewport GPU P50 (ms)

| Arm | walk0 | walk1 | walk2 | hold0 | hold1 | hold2 | **6-Shot Avg** | walk P50 | hold P50 | **Δ vs 3×BC7** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bc7` | 44.66 | 40.14 | 42.98 | 40.63 | 40.76 | 42.73 | 41.986 | 1.2630 ms | 1.2628 ms | `+0.0 / +0.0 μs` |
| `pure` | 36.36 | 33.20 | 35.91 | 33.69 | 33.86 | 34.98 | 34.669 | **1.2410 ms** | **1.2435 ms** | **`-19.5 / -19.5 μs`** |
| **`res4_pbr` (Tier 1)** 🏆 | 37.64 | 33.21 | 36.40 | 33.64 | 33.84 | 35.73 | 35.077 | **1.2570 ms** | **1.2580 ms** | **`-5.5 / -4.5 μs` (faster than 3×BC7!)** |
| **`anchor_f3_iso` (Tier 2)** 🏆 | **38.04** | **33.94** | **36.63** | **34.26** | **34.57** | **36.13** | **35.595** | 1.2975 ms | 1.2970 ms | `+34.5 / +35.7 μs` |

---

## 4. 9-Channel vs 8-Channel (`Nz = sqrt`) & 4D-Limit Stress Verification

### 4.1 8-Channel BC5-Normal Candidate Benchmark (Single-Material Paired RTX 5060 Ti Vulkan on `weave`)

Source: [out8_vulkan_summary.txt](analysis/out8_vulkan_summary.txt), [iso_unroll_summary.txt](analysis/iso_unroll_summary.txt), and [anchor_f3_slim_native_summary.txt](analysis/anchor_f3_slim_native_summary.txt).  
*(Scope: single-material paired Vulkan measurement on `weave` + offline quality on `ortho_decal_hell`; valid only for `Nz ≥ 0` tangent-space assets; multi-material validation pending.)*

- **`res4_pbr` (`416 → 368 B`)**: Ramp **`79.54 → 69.58 μs (-12.5%)`**, L6 **`-13.5%`**, with `Q35 +0.027 dB`, AF1 `+0.068 dB`, AF4 `+0.038 dB` on `weave`.
- **`anchor_f3_iso8` (`384 → 320 B`, `16 dot4`)**: Ramp **`65.09 μs`**, L6 **`50.62 μs`**, RandUV **`134.69 μs`**, AF1 **`54.810 dB`**, AF4 **`53.709 dB`** (beating `casc8_9` by `+0.485 dB` at `1.58×` the speed in the same `iso_unroll` session on `weave`).
- **`anchor_f3_full` (`1184 → 1072 B`)**: Ramp **`-10.8%`**, RandUV **`-27.1%` (`320.9 → 233.9 μs`)**, `Q35 +0.028 dB`, `n0P95` tied (`9.66°`) on `weave`.

### 4.2 4D-Limit Stress Suite (3 CC0 2K PBR + 4-in-1 UV Atlas + 7D Orthogonal Decal Hell)

Source: [stress_report.txt](../fbr007/analysis/stress_report.txt), [anchor_f3_slim_native_summary.txt](analysis/anchor_f3_slim_native_summary.txt).

- **Real 2K CC0 PBR (`metal_plates013`, `ground_068`, `stone_paving070`)**: Single-fetch 4D nonlinear (`res4/casc8` + ADMM) visually matches GT at 1:1 (`metal_plates013` `Relit L0 = 39.36 dB`, `n0P95 = 5.93°`).
- **4-in-1 UV Atlas (`uv_atlas_4in1`)**: Linear `pure_admm` flattened all normals (`22.28°`); `casc8_admm` recovered all 4 quadrants (`12.71°`); `anchor_f3` sharpened normals further to `10.99°`.
- **7D Orthogonal Decal Hell (`ortho_decal_hell`: 16px text + wetness + real AO + independent metal seam normals)**: 1-fetch `casc8_admm` flattened the underlying metal normal map; **`anchor_f3_linear` (`384 B`, `74 μs` on `weave`) rescued the metal seams & rivets (`Relit L0 = 33.73 dB`, `+1.50 dB`)**, and `anchor_f3` (`full`) eliminated even residual wetness ghosting (`n0P95 = 9.97°`, Albedo RMSE `0.0211` tying native `3×BC7`). *(Note: Stage-2 `bc7Add` in `anchor_f3` is not compared directly against 1-fetch full-chain `bc7Add` due to different `u8` reference baselines.)*

---

## 5. Falsified / Abandoned Approaches (Kept Transparent)

1. **Heightfield + `dFdx/dFdy` Hybrid Normal**: Falsified by 21-material Helmholtz curl audit (mean non-integrable curl `32.3%`, baked 3D reliefs `crest`/`slot23` collapsed at `80°–125°`, plus quad blockiness & UV seam breaks).
2. **`gated_mix3` (3-Expert Gated Linear)**: Hit GPU occupancy cliff (`114.6 μs` Ramp, `228.0 μs` RandUV) with worse quality than `casc8`.
3. **`anchor_f3_lite` (`608 B` / `31 dot4`)**: Hit Blackwell register cliff (`130.2 μs` Ramp, `187.4 μs` L6) while trailing `anchor_f3_iso` (`69.7 μs` / `384 B`) in both speed and real-scene PSNR.
4. **Loop-unrolling `casc8_8`**: Falsified (`112.50 vs 112.62 μs` — `glslang` already unrolled the constant loop).

---

## 6. Key Artifacts & Reproducible Entrypoints

- Sealed 21-material runner: `pc/fbr008/seal21.py`
- Archived verified measurements: `pc/fbr008/analysis/{materials.csv,seal21_vulkan_summary.txt,out8_vulkan_summary.txt,iso_unroll_summary.txt,anchor_f3_slim_native_summary.txt}`, `pc/fbr007/analysis/{diag5_summary.csv,diag5_native_shots_summary.txt,gated5_summary.csv,gated5_native_shots_summary.txt,stress_report.txt}`, `pc/fbr006/analysis/{summary.csv,native_summary.txt,native_aniso_summary.txt}`
- 9ch vs 8ch benchmark & tests: `pc/fbr008/out8_bench.py`, `pc/fbr008/test_out8.py`
- `F2/F3` semantic isolation verification: `pc/fbr008/verify_iso_and_unroll.py`
- FBR-007 PBR relighting / ADMM / stress suite: `pc/fbr007/{common7.py,pbr7.py,learn7.py,deploy7.py,stress7.py,test_fbr007.py}`
