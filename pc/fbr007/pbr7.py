"""FBR-007 Differentiable Cook-Torrance GGX PBR Relighting Loss & Exact Shading-Aware Metric.

Provides:
1. Exact piecewise sRGB <-> Linear conversions with NaN-free gradients at 0 and 1.
2. Deterministic K=6 stratified view/light hemisphere GGX Cook-Torrance + ambient relighter
   (100% CUDA Graph friendly, matches Godot's PBR channel layout:
    ch 0..2 = sRGB Albedo, ch 3..5 = encoded Normal, ch 6 = Roughness, ch 7 = Metallic, ch 8 = AO).
3. Hybrid loss modes:
   - `post2n`: exact FBR-006 control (post_torch + 2x normal weight)
   - `pbr`:    balanced 9-ch MSE (1x normal) + pbr_weight * relight_mse
4. Exact 4x4 Gauss-Newton shading metric root in 4D latent space via PyTorch autograd
   for Shading-Aware BC7 dual-plane generation (`plane4.planes`).
"""

from functools import lru_cache
import math

from common7 import decode_torch, np, require, torch
from training3 import post_torch

LOSS_MODES = ("post2n", "pbr")

# Six deterministic tangent-space (View, Light, Radiance) probes spanning:
# 0: overhead diffuse/mid-spec, 1: oblique-X specular, 2: oblique-Y specular,
# 3: grazing Fresnel, 4: raking diffuse bump, 5: opposing soft fill.
_RAW_RIG = (
    ((0.00, 0.00, 1.00), (0.25, 0.25, 0.94), 2.6),
    ((0.55, 0.00, 0.84), (-0.45, 0.15, 0.88), 3.0),
    ((0.00, 0.55, 0.84), (0.15, -0.45, 0.88), 3.0),
    ((0.78, 0.25, 0.57), (-0.65, -0.25, 0.72), 2.8),
    ((-0.20, 0.35, 0.91), (0.75, -0.40, 0.53), 2.5),
    ((-0.45, -0.35, 0.82), (-0.30, 0.65, 0.70), 2.2),
)
AMBIENT_STRENGTH = 0.65
ALPHA_LIGHT = 0.14
E_SCALE = 0.55
ROUGH_FLOOR = 0.08


def _build_rig_np():
    v_list, l_list, h_list, e_list = [], [], [], []
    for v, l, e in _RAW_RIG:
        vn = np.asarray(v, dtype=np.float64)
        vn = vn / np.linalg.norm(vn)
        ln = np.asarray(l, dtype=np.float64)
        ln = ln / np.linalg.norm(ln)
        hn = vn + ln
        hn = hn / np.linalg.norm(hn)
        v_list.append(vn)
        l_list.append(ln)
        h_list.append(hn)
        e_list.append(float(e))
    v_arr = np.stack(v_list, axis=0)  # [K, 3]
    l_arr = np.stack(l_list, axis=0)  # [K, 3]
    h_arr = np.stack(h_list, axis=0)  # [K, 3]
    vdoth = np.clip(np.sum(v_arr * h_arr, axis=-1), 0.0, 1.0)  # [K]
    fres = (1.0 - vdoth) ** 5  # [K]
    e_arr = np.asarray(e_list, dtype=np.float64)  # [K]
    return v_arr, l_arr, h_arr, fres, e_arr


_RIG_NP = _build_rig_np()


@lru_cache(maxsize=8)
def _rig_torch(device_str, dtype):
    dev = torch.device(device_str)
    return tuple(torch.as_tensor(x, device=dev, dtype=dtype) for x in _RIG_NP)


def srgb_to_linear_torch(c):
    """Exact piecewise sRGB -> Linear with NaN-free gradients everywhere on [0, 1]."""
    u = c.clamp(0.0, 1.0)
    hi = ((u.clamp_min(0.04045) + 0.055) / 1.055).pow(2.4)
    return torch.where(u <= 0.04045, u / 12.92, hi)


def linear_to_srgb_torch(c):
    """Exact piecewise Linear -> sRGB with NaN-free gradients everywhere on [0, inf)."""
    u = c.clamp(0.0, 1.0)
    hi = 1.055 * u.clamp_min(0.0031308).pow(1.0 / 2.4) - 0.055
    return torch.where(u <= 0.0031308, 12.92 * u, hi)


def srgb_to_linear_np(c):
    u = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(u <= 0.04045, u / 12.92, ((np.maximum(u, 0.04045) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb_np(c):
    u = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(u <= 0.0031308, 12.92 * u, 1.055 * (np.maximum(u, 0.0031308) ** (1.0 / 2.4)) - 0.055)


def relight_torch(pbr_post):
    """Differentiable K=6 Cook-Torrance GGX + ambient relighter -> [..., K, 3] tonemapped sRGB.

    pbr_post: [..., 9] after post_torch (ch 0..2 sRGB albedo, 3..5 encoded unit normal,
              6 roughness, 7 metallic, 8 AO).
    """
    v_dir, l_dir, h_dir, fres_pow, radiance = _rig_torch(str(pbr_post.device), pbr_post.dtype)
    alb = srgb_to_linear_torch(pbr_post[..., 0:3])          # [..., 3]
    n = 2.0 * pbr_post[..., 3:6] - 1.0                      # [..., 3]
    r = pbr_post[..., 6:7].clamp(ROUGH_FLOOR, 1.0)          # [..., 1]
    met = pbr_post[..., 7:8].clamp(0.0, 1.0)                # [..., 1]
    ao = pbr_post[..., 8:9].clamp(0.0, 1.0)                 # [..., 1]

    alpha = r * r
    # Finite solid-angle light / prefiltered IBL roughness convolution avoids Dirac specular spikes.
    alpha2 = alpha * alpha + (ALPHA_LIGHT * ALPHA_LIGHT)    # [..., 1]
    r_eff = torch.sqrt(torch.sqrt(alpha2))
    k_g = ((r_eff + 1.0) * (r_eff + 1.0)) * 0.125           # [..., 1]

    # Dot products with all K probes simultaneously: [..., K]
    ndotv = torch.einsum("...c,kc->...k", n, v_dir).clamp(1.0e-3, 1.0)
    ndotl = torch.einsum("...c,kc->...k", n, l_dir).clamp(0.0, 1.0)
    ndoth = torch.einsum("...c,kc->...k", n, h_dir).clamp(0.0, 1.0)

    # GGX NDF: D = alpha^2 / (pi * (ndoth^2 * (alpha^2 - 1) + 1)^2)
    denom_d = ndoth * ndoth * (alpha2 - 1.0) + 1.0
    ndf = alpha2 / (math.pi * denom_d * denom_d + 1.0e-7)   # [..., K]

    # Smith Schlick-GGX geometry term (cancels ndotv * ndotl smoothly in Cook-Torrance)
    g_v = 1.0 / (ndotv * (1.0 - k_g) + k_g)                 # [..., K]
    g_l = 1.0 / (ndotl * (1.0 - k_g) + k_g)                 # [..., K]
    vis = 0.25 * ndf * g_v * g_l                            # [..., K]

    # Schlick Fresnel: F0 = mix(0.04, alb, met) -> [..., 1, 3]
    f0 = 0.04 * (1.0 - met) + alb * met                     # [..., 3]
    fres = f0.unsqueeze(-2) + (1.0 - f0).unsqueeze(-2) * fres_pow.unsqueeze(-1)  # [..., K, 3]

    # Specular + Diffuse direct lighting -> [..., K, 3]
    spec = vis.unsqueeze(-1) * fres
    diff = ((1.0 - fres) * (1.0 - met).unsqueeze(-2) * (1.0 / math.pi)) * alb.unsqueeze(-2)
    direct = (diff + spec) * (ndotl * radiance * E_SCALE).unsqueeze(-1)

    # Split-sum style hemisphere ambient IBL (diffuse sky + roughness-modulated metallic env)
    hemi = (0.5 + 0.5 * n[..., 2:3]).clamp(0.15, 1.0)       # [..., 1]
    env_spec = f0 * (1.0 - 0.65 * r) * (0.45 + 0.55 * hemi)
    amb = AMBIENT_STRENGTH * ao * ((1.0 - met) * alb * hemi + env_spec)

    hdr = direct + amb.unsqueeze(-2)                         # [..., K, 3]
    tonemapped = hdr / (1.0 + hdr)                           # Reinhard [0, 1)
    return linear_to_srgb_torch(tonemapped)


def relight_np(pbr_post):
    """Independent FP64 Cook-Torrance GGX + ambient IBL relighter -> [..., K, 3] tonemapped sRGB."""
    v_dir, l_dir, h_dir, fres_pow, radiance = _RIG_NP
    u = np.asarray(pbr_post, dtype=np.float64)
    alb = srgb_to_linear_np(u[..., 0:3])
    n = 2.0 * u[..., 3:6] - 1.0
    r = np.clip(u[..., 6:7], ROUGH_FLOOR, 1.0)
    met = np.clip(u[..., 7:8], 0.0, 1.0)
    ao = np.clip(u[..., 8:9], 0.0, 1.0)

    alpha2 = (r * r) ** 2 + (ALPHA_LIGHT * ALPHA_LIGHT)
    r_eff = np.sqrt(np.sqrt(alpha2))
    k_g = ((r_eff + 1.0) ** 2) * 0.125

    ndotv = np.clip(np.einsum("...c,kc->...k", n, v_dir), 1.0e-3, 1.0)
    ndotl = np.clip(np.einsum("...c,kc->...k", n, l_dir), 0.0, 1.0)
    ndoth = np.clip(np.einsum("...c,kc->...k", n, h_dir), 0.0, 1.0)

    denom_d = ndoth * ndoth * (alpha2 - 1.0) + 1.0
    ndf = alpha2 / (math.pi * denom_d * denom_d + 1.0e-7)
    vis = 0.25 * ndf / ((ndotv * (1.0 - k_g) + k_g) * (ndotl * (1.0 - k_g) + k_g))

    f0 = 0.04 * (1.0 - met) + alb * met
    fres = f0[..., None, :] + (1.0 - f0)[..., None, :] * fres_pow[:, None]
    spec = vis[..., None] * fres
    diff = ((1.0 - fres) * (1.0 - met)[..., None, :] / math.pi) * alb[..., None, :]
    direct = (diff + spec) * (ndotl * radiance * E_SCALE)[..., None]

    hemi = np.clip(0.5 + 0.5 * n[..., 2:3], 0.15, 1.0)
    env_spec = f0 * (1.0 - 0.65 * r) * (0.45 + 0.55 * hemi)
    amb = AMBIENT_STRENGTH * ao * ((1.0 - met) * alb * hemi + env_spec)
    hdr = direct + amb[..., None, :]
    return linear_to_srgb_np(hdr / (1.0 + hdr))


def per_sample_loss_torch(pred_raw, target, mode="pbr", pbr_weight=1.0, target_relit=None):
    """Return per-sample scalar loss tensor [...] from pred_raw [..., 9] and target [..., 9]."""
    require(mode in LOSS_MODES, f"unknown loss mode: {mode}")
    pred_p = post_torch(pred_raw)
    sq = (pred_p - target).square()
    if mode == "post2n":
        return (sq.sum(-1) + sq[..., 3:6].sum(-1)) / 12.0
    ch_mse = sq.mean(-1)
    if pbr_weight <= 0.0:
        return ch_mse
    pred_relit = relight_torch(pred_p)
    tgt_relit = relight_torch(target) if target_relit is None else target_relit
    relit_mse = (pred_relit - tgt_relit).square().mean((-2, -1))
    return ch_mse + float(pbr_weight) * relit_mse


def shading_metric_root(layer_z, head, arch, device, mode="pbr", pbr_weight=1.0, max_samples=2048):
    """Exact 4x4 Gauss-Newton metric root R (R^T R = E[J_z^T H J_z]) via PyTorch autograd.

    Works identically for all FBR-007 architectures (pure, pure_res4, casc4, casc8) and both
    post2n and Cook-Torrance GGX PBR shading objectives. Used by plane4.planes().
    """
    require(mode in LOSS_MODES, f"unknown loss mode: {mode}")
    pts = np.asarray(layer_z, dtype=np.float32).reshape(-1, 4)
    if len(pts) > max_samples:
        step = max(1, len(pts) // max_samples)
        pts = pts[::step][:max_samples]
    dev = torch.device(device)
    z = torch.as_tensor(pts, device=dev, dtype=torch.float32).detach().requires_grad_(True)
    h = torch.as_tensor(np.asarray(head, dtype=np.float32).reshape(-1), device=dev)

    y_raw = decode_torch(z, h, arch)
    y_post = post_torch(y_raw)
    metric = torch.zeros((4, 4), device=dev, dtype=torch.float64)
    n_pts = float(len(z))

    # Channel Jacobian term: post2n puts 2/12 on normals & 1/12 on others; pbr uses 1/9 balanced.
    if mode == "post2n":
        ch_w = (1.0 / 12.0,) * 3 + (2.0 / 12.0,) * 3 + (1.0 / 12.0,) * 3
    else:
        ch_w = (1.0 / 9.0,) * 9

    need_relight = (mode == "pbr") and (pbr_weight > 0.0)
    rad = relight_torch(y_post).reshape(len(z), -1) if need_relight else None

    for j in range(9):
        retain = (j < 8) or need_relight
        g = torch.autograd.grad(y_post[:, j].sum(), z, retain_graph=retain, create_graph=False)[0]
        metric += (ch_w[j] / n_pts) * (g.double().T @ g.double())

    if need_relight:
        n_rad = rad.shape[1]  # K * 3 = 18
        w_rad = float(pbr_weight) / (float(n_rad) * n_pts)
        for j in range(n_rad):
            g = torch.autograd.grad(rad[:, j].sum(), z, retain_graph=(j < n_rad - 1), create_graph=False)[0]
            metric += w_rad * (g.double().T @ g.double())

    mat = metric.detach().cpu().numpy()
    mat = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(mat)
    floor = max(1.0e-10, float(vals.max()) * 1.0e-8)
    return np.sqrt(np.maximum(vals, floor))[:, None] * vecs.T
