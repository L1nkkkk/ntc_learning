"""Statistical, information-theoretic, spectral, and spatial correlation analysis for PBR materials (§3)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma

from ..data.pbr import MaterialSet


def _channel_hist(x: np.ndarray, bins: int = 64) -> np.ndarray:
    counts, _ = np.histogram(x, bins=bins, range=(0.0, 1.0))
    return (counts / max(1, x.size)).astype(np.float64)


def mutual_information_hist(
    x: np.ndarray,
    y: np.ndarray,
    bins: int = 64,
    miller_madow: bool = True,
) -> Tuple[float, float, float, float]:
    """Histogram plug-in MI I(X; Y) in bits on fixed [0, 1] grid with optional Miller-Madow correction.

    Note: using fixed [0, 1] range preserves physical meaning (no per-channel min-max stretch),
    though narrow-range channels occupy fewer active bins (recorded explicitly via H(X), H(Y)).

    Returns: (mi_bits, nmi, h_x_bits, h_y_bits)
    """
    n = float(x.size)
    c_xy, _, _ = np.histogram2d(x, y, bins=bins, range=[[0.0, 1.0], [0.0, 1.0]])
    c_x = c_xy.sum(axis=1)
    c_y = c_xy.sum(axis=0)

    p_xy = c_xy / n
    p_x = c_x / n
    p_y = c_y / n

    nz_x = p_x > 0
    nz_y = p_y > 0
    nz_xy = p_xy > 0

    h_x = -float(np.sum(p_x[nz_x] * np.log2(p_x[nz_x])))
    h_y = -float(np.sum(p_y[nz_y] * np.log2(p_y[nz_y])))
    h_xy = -float(np.sum(p_xy[nz_xy] * np.log2(p_xy[nz_xy])))

    mi = h_x + h_y - h_xy
    if miller_madow:
        # Miller-Madow asymptotic finite-sample bias correction: (|supp| - 1)/(2N ln 2)
        kx = int(np.count_nonzero(c_x))
        ky = int(np.count_nonzero(c_y))
        kxy = int(np.count_nonzero(c_xy))
        bias_bits = ((kx - 1) + (ky - 1) - (kxy - 1)) / (2.0 * n * math.log(2.0))
        # Note: plugin H_hat underestimates H, so plugin MI = Hx + Hy - Hxy overestimates MI by
        # ((kxy - 1) - (kx - 1) - (ky - 1)) / (2N ln 2) -> subtract that positive bias!
        mi = mi - ((kxy - 1) - (kx - 1) - (ky - 1)) / (2.0 * n * math.log(2.0))
    mi = max(0.0, float(mi))
    denom = math.sqrt(max(h_x * h_y, 1e-12))
    nmi = min(1.0, mi / denom) if denom > 1e-9 else 0.0
    return mi, nmi, h_x, h_y


def mutual_information_ksg(
    x: np.ndarray,
    y: np.ndarray,
    k: int = 5,
    max_samples: int = 8192,
    seed: int = 0,
) -> float:
    """Continuous KSG (Kraskov-Stogbauer-Grassberger, Algorithm 1) MI in bits on subsampled pixels.

    Used alongside histogram MI to verify robustness against binning discretization.
    Adds infinitesimal jitter (1e-9) to break exact ties from 8-bit image quantization.
    """
    n_total = x.size
    rng = np.random.default_rng(seed)
    if n_total > max_samples:
        idx = rng.choice(n_total, size=max_samples, replace=False)
        xs, ys = x[idx].astype(np.float64), y[idx].astype(np.float64)
    else:
        xs, ys = x.astype(np.float64), y.astype(np.float64)
    n = xs.size
    # Break exact 8-bit ties without altering macro distribution
    xs = xs + rng.normal(0.0, 1e-7, size=n)
    ys = ys + rng.normal(0.0, 1e-7, size=n)
    pts = np.column_stack([xs, ys])
    tree_xy = cKDTree(pts)
    dists, _ = tree_xy.query(pts, k=k + 1, p=np.inf)
    eps = np.nextafter(dists[:, k], 0.0)

    tree_x = cKDTree(xs[:, None])
    tree_y = cKDTree(ys[:, None])
    nx = np.array([len(tree_x.query_ball_point([xs[i]], eps[i], p=np.inf)) - 1 for i in range(n)])
    ny = np.array([len(tree_y.query_ball_point([ys[i]], eps[i], p=np.inf)) - 1 for i in range(n)])
    nx = np.maximum(nx, 0)
    ny = np.maximum(ny, 0)
    mi_nats = digamma(k) - np.mean(digamma(nx + 1) + digamma(ny + 1)) + digamma(n)
    return max(0.0, float(mi_nats / math.log(2.0)))


def _sobel_grad_mag(img2d: np.ndarray) -> np.ndarray:
    """Periodic Sobel gradient magnitude on a [H, W] float64 channel."""
    p = np.pad(img2d, ((1, 1), (1, 1)), mode="wrap")
    gx = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    ) * 0.125
    gy = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    ) * 0.125
    return np.hypot(gx, gy)


def _patch_std(img2d: np.ndarray, patch: int = 8) -> np.ndarray:
    h, w = img2d.shape
    hp, wp = h // patch, w // patch
    blocks = img2d[: hp * patch, : wp * patch].reshape(hp, patch, wp, patch)
    return blocks.std(axis=(1, 3)).ravel()


def analyze_material_statistics(mat: MaterialSet, mi_bins: int = 64) -> Dict[str, Any]:
    """Compute complete §3 channel stats, Pearson, MI, PCA/SVD, 2D FFT, and spatial correlations."""
    t = mat.tensor.astype(np.float64)
    h, w, c = t.shape
    n = h * w
    flat = t.reshape(n, c)

    # Map membership per channel (used to isolate cross-map vs intra-map correlations)
    ch_to_map = [""] * c
    for m in mat.maps:
        for ch in range(m.start_ch, m.end_ch):
            ch_to_map[ch] = m.name
    cross_mask = np.zeros((c, c), dtype=bool)
    for i in range(c):
        for j in range(c):
            if ch_to_map[i] != ch_to_map[j]:
                cross_mask[i, j] = True
    offdiag_mask = ~np.eye(c, dtype=bool)

    # 1. Per-channel distributions & histograms
    channel_stats: List[Dict[str, Any]] = []
    histograms = np.zeros((c, 32), dtype=np.float64)
    for i in range(c):
        col = flat[:, i]
        histograms[i] = _channel_hist(col, bins=32)
        channel_stats.append(
            {
                "index": i,
                "name": mat.channel_names[i],
                "map": ch_to_map[i],
                "mean": float(col.mean()),
                "std": float(col.std()),
                "var": float(col.var()),
                "min": float(col.min()),
                "max": float(col.max()),
                "range": float(col.max() - col.min()),
                "p05": float(np.percentile(col, 5)),
                "p95": float(np.percentile(col, 95)),
            }
        )

    # 2. Pearson correlation matrix
    stds = flat.std(axis=0)
    centered = flat - flat.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(1, n - 1)
    denom = np.outer(stds, stds)
    pearson = np.where(denom > 1e-12, (centered.T @ centered) / (n * np.maximum(denom, 1e-12)), 0.0)
    np.fill_diagonal(pearson, 1.0)
    pearson = np.clip(pearson, -1.0, 1.0)

    # 3. Mutual Information matrices (histogram Miller-Madow at mi_bins + sensitivity check)
    mi_mat = np.zeros((c, c), dtype=np.float64)
    nmi_mat = np.zeros((c, c), dtype=np.float64)
    entropies = np.zeros(c, dtype=np.float64)
    for i in range(c):
        for j in range(i, c):
            mi, nmi, hx, hy = mutual_information_hist(flat[:, i], flat[:, j], bins=mi_bins, miller_madow=True)
            mi_mat[i, j] = mi_mat[j, i] = mi
            nmi_mat[i, j] = nmi_mat[j, i] = nmi
            entropies[i] = hx
            entropies[j] = hy

    # Binning sensitivity & KSG cross-check on representative cross-map pairs
    # (first 3 cross-map pairs to stay fast and explicit)
    cross_pairs: List[Tuple[int, int]] = [
        (i, j) for i in range(c) for j in range(i + 1, c) if cross_mask[i, j]
    ]
    mi_sensitivity = []
    for bins_test in (32, 64, 128):
        vals = [mutual_information_hist(flat[:, i], flat[:, j], bins=bins_test, miller_madow=True)[0] for i, j in cross_pairs]
        mi_sensitivity.append({"bins": bins_test, "mean_cross_mi_bits": float(np.mean(vals)) if vals else 0.0})
    ksg_vals = [mutual_information_ksg(flat[:, i], flat[:, j], k=5, max_samples=4096, seed=0) for i, j in cross_pairs[:6]]

    # 4. PCA / SVD (both centered physical variance & standardized correlation)
    u, s_raw, vt_raw = np.linalg.svd(centered, full_matrices=False)
    eig_raw = (s_raw ** 2) / n
    evr_raw = eig_raw / max(eig_raw.sum(), 1e-12)
    cev_raw = np.cumsum(evr_raw)

    pca_recon_psnr: Dict[int, float] = {}
    for k in range(1, c + 1):
        rec = (u[:, :k] * s_raw[:k]) @ vt_raw[:k, :] + flat.mean(axis=0, keepdims=True)
        err = float(np.mean((flat - np.clip(rec, 0.0, 1.0)) ** 2))
        pca_recon_psnr[k] = float("inf") if err <= 1e-15 else 10.0 * math.log10(1.0 / err)

    z = np.where(stds > 1e-12, centered / np.maximum(stds, 1e-12), 0.0)
    _, s_std, _ = np.linalg.svd(z, full_matrices=False)
    eig_std = (s_std ** 2) / n
    evr_std = eig_std / max(eig_std.sum(), 1e-12)
    cev_std = np.cumsum(evr_std)

    eff_rank_95_raw = int(np.searchsorted(cev_raw, 0.95) + 1)
    eff_rank_95_std = int(np.searchsorted(cev_std, 0.95) + 1)

    # 5. 2D Spectrum per channel & cross-spectral coherence
    fy = np.fft.fftfreq(h, d=1.0 / h)
    fx = np.fft.fftfreq(w, d=1.0 / w)
    ry, rx = np.meshgrid(fy, fx, indexing="ij")
    rmag = np.hypot(rx, ry)
    r_edges = np.linspace(0.0, min(h, w) / 2.0, 33)

    ffts = []
    radial_psds = np.zeros((c, 32), dtype=np.float64)
    hf16_shares = np.zeros(c, dtype=np.float64)
    hf32_shares = np.zeros(c, dtype=np.float64)
    spectral_centroids = np.zeros(c, dtype=np.float64)

    for i in range(c):
        ch_c = t[..., i] - t[..., i].mean()
        F = np.fft.fft2(ch_c)
        ffts.append(F)
        psd = np.abs(F) ** 2
        total_p = float(psd.sum())
        if total_p > 1e-12:
            hf16_shares[i] = float(psd[rmag > 16.0].sum() / total_p)
            hf32_shares[i] = float(psd[rmag > 32.0].sum() / total_p)
            spectral_centroids[i] = float((psd * rmag).sum() / total_p)
            for b in range(32):
                mask = (rmag >= r_edges[b]) & (rmag < r_edges[b + 1])
                if mask.any():
                    radial_psds[i, b] = float(psd[mask].mean())

    # Cross-spectral coherence (smoothed in radial rings to avoid |X Y^*| / |X||Y| == 1 identity on single bin!)
    coherence_mat = np.eye(c, dtype=np.float64)
    ring_masks = [(rmag >= r_edges[b]) & (rmag < r_edges[b + 1]) for b in range(1, 32)]
    for i in range(c):
        for j in range(i + 1, c):
            cohs = []
            for msk in ring_masks:
                if not msk.any():
                    continue
                s_xy = np.mean(ffts[i][msk] * np.conj(ffts[j][msk]))
                s_xx = np.mean(np.abs(ffts[i][msk]) ** 2)
                s_yy = np.mean(np.abs(ffts[j][msk]) ** 2)
                if s_xx > 1e-12 and s_yy > 1e-12:
                    cohs.append(float(np.abs(s_xy) ** 2 / (s_xx * s_yy)))
            val = float(np.mean(cohs)) if cohs else 0.0
            coherence_mat[i, j] = coherence_mat[j, i] = val

    # 6. Local spatial structure correlation (gradient magnitude + 8x8 patch std)
    grads = np.stack([_sobel_grad_mag(t[..., i]).ravel() for i in range(c)], axis=1)
    g_std = grads.std(axis=0)
    g_c = grads - grads.mean(axis=0, keepdims=True)
    g_den = np.outer(g_std, g_std)
    grad_pearson = np.where(g_den > 1e-12, (g_c.T @ g_c) / (n * np.maximum(g_den, 1e-12)), 0.0)
    np.fill_diagonal(grad_pearson, 1.0)
    grad_pearson = np.clip(grad_pearson, -1.0, 1.0)

    pstds = np.stack([_patch_std(t[..., i], patch=8) for i in range(c)], axis=1)
    p_std = pstds.std(axis=0)
    p_c = pstds - pstds.mean(axis=0, keepdims=True)
    p_den = np.outer(p_std, p_std)
    patch_std_pearson = np.where(p_den > 1e-12, (p_c.T @ p_c) / (pstds.shape[0] * np.maximum(p_den, 1e-12)), 0.0)
    np.fill_diagonal(patch_std_pearson, 1.0)
    patch_std_pearson = np.clip(patch_std_pearson, -1.0, 1.0)

    def _mask_mean(mat2d: np.ndarray, msk: np.ndarray) -> float:
        return float(mat2d[msk].mean()) if msk.any() else 0.0

    # Key semantic pairwise descriptors (if maps exist)
    def _pair_metric(map_a: str, map_b: str, mat2d: np.ndarray, take_abs: bool = True) -> float:
        ma = next((m for m in mat.maps if m.name == map_a), None)
        mb = next((m for m in mat.maps if m.name == map_b), None)
        if ma is None or mb is None:
            return float("nan")
        block = mat2d[ma.start_ch : ma.end_ch, mb.start_ch : mb.end_ch]
        return float(np.abs(block).mean() if take_abs else block.mean())

    summary = {
        "name": mat.name,
        "category": mat.category,
        "height": h,
        "width": w,
        "num_channels": c,
        "num_maps": len(mat.maps),
        "mean_abs_pearson_offdiag": _mask_mean(np.abs(pearson), offdiag_mask),
        "mean_abs_pearson_cross_map": _mask_mean(np.abs(pearson), cross_mask),
        "max_abs_pearson_cross_map": float(np.abs(pearson)[cross_mask].max()) if cross_mask.any() else 0.0,
        "mean_mi_bits_cross_map": _mask_mean(mi_mat, cross_mask),
        "mean_nmi_cross_map": _mask_mean(nmi_mat, cross_mask),
        "mean_ksg_mi_bits_sample": float(np.mean(ksg_vals)) if ksg_vals else 0.0,
        "mean_grad_pearson_cross_map": _mask_mean(np.abs(grad_pearson), cross_mask),
        "mean_patch_std_corr_cross_map": _mask_mean(np.abs(patch_std_pearson), cross_mask),
        "mean_spectral_coherence_cross_map": _mask_mean(coherence_mat, cross_mask),
        "pca_cev_raw_k1": float(cev_raw[0]),
        "pca_cev_raw_k2": float(cev_raw[min(1, c - 1)]),
        "pca_cev_raw_k3": float(cev_raw[min(2, c - 1)]),
        "pca_cev_raw_k4": float(cev_raw[min(3, c - 1)]),
        "pca_cev_std_k1": float(cev_std[0]),
        "pca_cev_std_k3": float(cev_std[min(2, c - 1)]),
        "pca_eff_rank_95_raw": eff_rank_95_raw,
        "pca_eff_rank_95_std": eff_rank_95_std,
        "pca_recon_psnr_k2": float(pca_recon_psnr[min(2, c)]),
        "pca_recon_psnr_k3": float(pca_recon_psnr[min(3, c)]),
        "pca_recon_psnr_k4": float(pca_recon_psnr[min(4, c)]),
        "mean_hf16_share": float(hf16_shares.mean()),
        "mean_hf32_share": float(hf32_shares.mean()),
        "albedo_roughness_abs_r": _pair_metric("albedo", "roughness", pearson),
        "albedo_roughness_mi": _pair_metric("albedo", "roughness", mi_mat, False),
        "albedo_height_abs_r": _pair_metric("albedo", "height", pearson),
        "normal_height_grad_r": _pair_metric("normal", "height", grad_pearson),
        "normal_albedo_grad_r": _pair_metric("normal", "albedo", grad_pearson),
    }

    return {
        "summary": summary,
        "channel_stats": channel_stats,
        "histograms": histograms,
        "pearson": pearson,
        "mi_bits": mi_mat,
        "nmi": nmi_mat,
        "entropies_bits": entropies,
        "mi_sensitivity": mi_sensitivity,
        "mi_ksg_sample_bits": ksg_vals,
        "svd_raw": {"singular_values": s_raw, "evr": evr_raw, "cev": cev_raw, "recon_psnr": pca_recon_psnr},
        "svd_std": {"singular_values": s_std, "evr": evr_std, "cev": cev_std},
        "spectrum": {
            "radial_centers": 0.5 * (r_edges[:-1] + r_edges[1:]),
            "radial_psds": radial_psds,
            "hf16_shares": hf16_shares,
            "hf32_shares": hf32_shares,
            "spectral_centroids": spectral_centroids,
            "coherence": coherence_mat,
        },
        "grad_pearson": grad_pearson,
        "patch_std_pearson": patch_std_pearson,
        "ch_to_map": ch_to_map,
    }
