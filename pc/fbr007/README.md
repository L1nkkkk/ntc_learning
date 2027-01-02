# FBR-007: Color-Conditioned Cascaded PBR Decoder + Differentiable GGX Relighting + Shading-Aware BC7 & Real-BC7 ADMM

FBR-007 builds directly on FBR-006 (`pc/fbr006/`) while keeping all single-chain 1-fetch, 0-branch, hardware-trilinear-first guarantees and full mobile FP16 (`mediump` / `f16vec4`) compatibility.

## Core Research Features

### Direction A: Rendering-Aware Optimization & Real-BC7 Closing the Loop
1. **Differentiable Cook-Torrance GGX PBR Relighting Loss (`pbr7.py`)**:
   - Replaces FBR-006's static `2x` normal bias with a physically grounded hybrid objective:
     `L = MSE_bal(9ch) + lambda_pbr * MSE_relight(K=6 GGX + ambient probes)`.
   - Automatically protects Albedo on matte diffuse regions (e.g., cloth) while focusing Normal/Roughness precision on low-roughness specular/metallic regions (e.g., gold embroidery, bare metal).
2. **Shading-Aware BC7 + Per-Texel Index Refinement (`deploy7.py`)**:
   - Computes the exact `4x4` Gauss-Newton shading metric in 4D latent space via PyTorch autograd to drive `plane4.planes` dual-plane proposals.
   - Scores all 18 legal BC7 block candidates under the exact nonlinear + PBR shading objective, then performs a coarse-to-fine (`F5..F0`) 4-color per-texel BC7 index refinement (`_adj_refine`) over exact analytic local quadrature (`centers + 2x2 Gauss`), verified bit-for-bit with `texture2ddecoder`.
3. **Real-BC7 Proximal ADMM (`learn7.py:admm_refine`)**:
   - Alternates exact multi-mode Shading-Aware BC7 projection `q = BC7(z + u)` with smooth per-LOD filtered proximal Adam updates (`min L_PBR + 0.5*rho * sum_l w_l ||z_l - (q - u)_l||^2`), avoiding both Mode-6 rank collapse and discontinuous STE mode-switching instability.

### Direction B: Color-Conditioned Cascaded PBR Decoder (`common7.py`)
Grounded in our Sponza empirical correlation finding (`Metallic R^2(Albedo) = 0.956`, `Roughness R^2(Albedo) = 0.775`, `Normal.x R^2(Albedo) = 0.117`):
- **`casc4`** (`121` FP16 params = `242 B`, `31 vec4` UBO = `496 B`, `26 dot4`):
  - Stage 1 (`h1 = 4` ReLU): Decodes Albedo + Normal (`W_an z + V_an h1 + b_an`).
  - Stage 2 (`hm = 4` ReLU on `q = [clamp(Albedo, 0, 1), z.w]`): Predicts Roughness / Metallic / AO conditioned directly on physical sRGB Albedo plus a dedicated latent residual channel `z.w` for color-uncorrelated wear/wetness.
- **`casc8`** (`165` FP16 params = `330 B`, `42 vec4` UBO = `672 B`, `36 dot4`):
  - Wide mobile-FP16 variant with two `f16vec4` hidden layers (`h1 = 8`) for Albedo + Normal and `hm = 4` for Color->ORM.

## Controlled Diagnostic Ablation (`DIAG5`)

Materials (`DIAG5`): `weave`, `slot17` (matte cloth + metallic gold embroidery), `slot23` (extreme BC7 wall + uncorrelated roughness `R^2=0.04`), `slot13` (glossy metal + nonlinear color->roughness), `floor` (matte architectural control).

| Arm | Decoder | Loss | BC7 Deploy | ADMM |
|---|---|---|---|---|
| `res4_base` | `pure_res4` | `post2n` (FBR-006 control) | `plane` (18 cand) | No |
| `res4_pbr` | `pure_res4` | `pbr` (GGX `w=1.5`) | Shading-Aware `plane` + `adj` | No |
| `casc4_pbr` | `casc4` | `pbr` (GGX `w=1.5`) | Shading-Aware `plane` + `adj` | No |
| `casc4_admm` | `casc4` | `pbr` (GGX `w=1.5`) | Shading-Aware `plane` + `adj` | 2-round Real-BC7 ADMM |

## Usage

```powershell
# Unit & parity tests
ntc_lab\.venv\Scripts\pytest.exe pc/fbr007/test_fbr007.py -v

# Controlled 5-material diagnostic ablation
ntc_lab\.venv\Scripts\python.exe -u pc/fbr007/run_fbr007.py run --materials diag5 --work pc/runs/fbr007_diag5

# Godot 4.7.2 Vulkan hardware readback + 6-shot Sponza render PSNR
ntc_lab\.venv\Scripts\python.exe -u pc/fbr007/native7.py shots --work pc/runs/fbr007_diag5 --godot "C:\Users\Link\AppData\Local\LFNTC\exp021a\tools\godot472\Godot_v4.7.2-stable_win64_console.exe"
```
