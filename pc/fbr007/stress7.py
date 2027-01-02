"""FBR-007 4D-Limit Stress Test: 2K Complex CC0 PBR + AAA Multi-Material UV Atlas + 6D Orthogonal Decal Torture.

Tests the exact physical limits of 1-fetch 4D single-chain compression (`pure_admm`, `res4_admm`,
`casc8_admm`) against native `3xBC7` (4.19 MB) on 5 progressively harder 1024^2 11-mip materials:
1. metal_plates013  : Real 2K CC0 PBR with ALL 9 channels actively varying (Color, Normal, Rough, Metal, REAL AO!)
2. ground_068       : Real 2K CC0 PBR with extreme high-frequency chaotic gravel/soil normals + REAL AO
3. stone_paving070  : Real 2K CC0 PBR with sharp cobblestone/mortar transitions + REAL AO
4. uv_atlas_4in1    : AAA hero-asset 4-quadrant multi-material UV atlas (metal + soil + stone + weave cloth/gold)
5. ortho_decal_hell : 6+ orthogonal-dimension torture test (independent crisp color text/graphics + independent
                      metal bumps + independent diagonal wetness roughness + metallic paint overlay)
"""

import argparse
import csv
import gc
import gzip
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

HERE = Path(__file__).resolve().parent
PC = HERE.parent
REPO = PC.parent
sys.path[:0] = [str(HERE), str(PC / "fbr006"), str(PC / "fbr005"), str(PC / "fbr004"), str(PC / "fbr003")]

import common7 as k
from common7 import L, SHA, atomic, c, m, p, put, read, require, signature
import deploy7
import learn7
import measures3 as measure
import pbr7
import plan4
import score7 as sc
from run_fbr007 import ARM_SPECS

STRESS_MATS = ("metal_plates013", "ground_068", "stone_paving070", "uv_atlas_4in1", "ortho_decal_hell")
DEFAULT_ARMS = ("pure_admm", "res4_admm", "casc8_admm")


def _srgb_to_linear_f32(x):
    u = np.clip(x, 0.0, 1.0).astype(np.float32)
    return np.where(u <= 0.04045, u / 12.92, ((np.maximum(u, 0.04045) + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def _load_gray(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def _box2(arr):
    """Exact 2x2 physical box downsample of [2H, 2W, 9] with unit normal renormalization."""
    h, w, ch = arr.shape
    out = arr.reshape(h // 2, 2, w // 2, 2, ch).mean(axis=(1, 3)).astype(np.float32)
    n = out[..., 3:6]
    out[..., 3:6] = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1.0e-6)
    return out


def build_mip_pyramid(base_1024):
    """Build exact 11-level physical mip pyramid (1024 -> 1) matching Sponza layout L."""
    require(base_1024.shape == (1024, 1024, 9), f"expected (1024,1024,9), got {base_1024.shape}")
    mips = [np.ascontiguousarray(base_1024, dtype=np.float32)]
    cur = mips[0]
    for side in L.dims[1:]:
        cur = _box2(cur)
        require(cur.shape == (side, side, 9), f"bad mip shape {cur.shape}")
        mips.append(np.ascontiguousarray(cur, dtype=np.float32))
    return mips


def _load_cc0_2k_to_1k(folder, prefix="", dx_normal=True, has_metal=False):
    """Load 2K CC0 PBR maps -> physical linear 9ch [2048,2048,9] -> exact 2x2 box to 1024^2."""
    col = _srgb_to_linear_f32(_load_rgb(folder / f"{prefix}Color.jpg"))
    n_name = f"{prefix}NormalDX.jpg" if dx_normal else f"{prefix}NormalGL.jpg"
    n_raw = _load_rgb(folder / n_name) * 2.0 - 1.0
    if dx_normal:
        n_raw[..., 1] = -n_raw[..., 1]  # DX -> OpenGL/Godot tangent-space normal
    n_raw = n_raw / np.maximum(np.linalg.norm(n_raw, axis=-1, keepdims=True), 1.0e-6)
    rgh = _load_gray(folder / f"{prefix}Roughness.jpg")[..., None]
    met = _load_gray(folder / f"{prefix}Metalness.jpg")[..., None] if has_metal else np.zeros_like(rgh)
    ao = _load_gray(folder / f"{prefix}AmbientOcclusion.jpg")[..., None]
    phys2k = np.concatenate([col, n_raw, rgh, met, ao], axis=-1).astype(np.float32)
    require(phys2k.shape == (2048, 2048, 9), f"bad 2k shape {phys2k.shape}")
    return _box2(phys2k)


def _make_ortho_decal_hell(metal_1k):
    """Create 6+ orthogonal-dimension torture texture: crisp colored decals/text + independent bump + independent wetness."""
    base = metal_1k.copy()
    H, W = 1024, 1024
    # 1. Render crisp high-contrast non-PBR graphics, color bars, checkerboard & fine text onto an RGB decal canvas
    alb_srgb = (pbr7.linear_to_srgb_np(base[..., :3]) * 255.0).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(alb_srgb, mode="RGB")
    draw = ImageDraw.Draw(img)
    try:
        font_lg = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 44)
        font_md = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", 26)
        font_sm = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 16)
    except Exception:
        font_lg = font_md = font_sm = ImageFont.load_default()

    # Saturated multi-hue hazard stripes & color chart (orthogonal to metal rust/gray!)
    palette = [(230, 35, 35), (30, 200, 60), (35, 95, 240), (245, 210, 20), (220, 40, 210), (20, 215, 225)]
    for i, col in enumerate(palette):
        draw.rectangle([40 + i * 155, 48, 175 + i * 155, 138], fill=col, outline=(15, 15, 15), width=3)
    # High-frequency fine checkerboard & 2px grid (spatial high-freq color test)
    for y in range(170, 330, 8):
        for x in range(48, 448, 8):
            if ((x // 8) + (y // 8)) % 2 == 0:
                draw.rectangle([x, y, x + 7, y + 7], fill=(245, 245, 245))
            else:
                draw.rectangle([x, y, x + 7, y + 7], fill=(20, 30, 140))
    # Crisp fine warning text & technical markings across bumpy metal
    draw.rectangle([480, 170, 980, 340], fill=(240, 200, 20), outline=(10, 10, 10), width=5)
    draw.text((500, 185), "WARNING: 4D LIMIT", fill=(15, 15, 15), font=font_lg)
    draw.text((500, 245), "LFNTC-007 0123456789", fill=(180, 15, 15), font=font_md)
    draw.text((500, 288), "FINE TEXT 16px: ABCDEFGHIJKLMNOPQRSTUVWXYZ", fill=(10, 40, 140), font=font_sm)

    # Fine diagonal colored stripes & concentric thin rings on lower half
    for r in range(24, 210, 18):
        col = palette[(r // 18) % len(palette)]
        draw.ellipse([260 - r, 720 - r, 260 + r, 720 + r], outline=col, width=4)
    for k_i in range(0, 420, 14):
        draw.line([(540 + k_i, 520), (540 + k_i, 940)], fill=(250, 250, 250) if (k_i // 14) % 2 == 0 else (20, 180, 90), width=3)
    draw.text((560, 440), "ORTHOGONAL DECAL + WETNESS + BUMP", fill=(255, 255, 255), font=font_md)
    draw.text((560, 475), "Independent RGB / Normal / Rough / Metal / AO", fill=(80, 245, 255), font=font_sm)

    base[..., :3] = _srgb_to_linear_f32(np.asarray(img, dtype=np.float32) / 255.0)

    # 2. Overlay COMPLETELY INDEPENDENT diagonal smooth wetness puddles (rough=0.08) + dry bands (rough=0.88)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32) / float(H)
    puddle = (np.sin(6.283 * (2.0 * xx + 3.0 * yy)) + 0.5 * np.cos(6.283 * (4.0 * xx - 2.0 * yy))) > 0.25
    base[..., 6] = np.where(puddle, 0.08, np.clip(base[..., 6] * 0.7 + 0.30, 0.0, 1.0)).astype(np.float32)
    # 3. Independent circular metallic coating zones orthogonal to BOTH decals and puddles!
    met_zone = ((xx - 0.52) ** 2 + (yy - 0.52) ** 2) < (0.31 ** 2)
    base[..., 7] = np.where(met_zone, 0.95, 0.05).astype(np.float32)
    return base


def load_stress_materials(raw_root, sponza_assets):
    """Build all 5 stress-test 11-level mip pyramids cleanly in memory."""
    metal_1k = _load_cc0_2k_to_1k(raw_root / "metal_plates013", prefix="", dx_normal=True, has_metal=True)
    ground_1k = _load_cc0_2k_to_1k(raw_root / "ground_068", prefix="Ground068_2K-JPG_", dx_normal=False, has_metal=False)
    stone_1k = _load_cc0_2k_to_1k(raw_root / "stone_paving070", prefix="", dx_normal=True, has_metal=False)
    weave_1k = p.source("weave", sponza_assets)[0]  # (1024, 1024, 9)

    # 4-in-1 AAA Multi-Material UV Atlas: 4 distinct 512x512 tiles packed into 1024x1024
    atlas_1k = np.empty((1024, 1024, 9), dtype=np.float32)
    atlas_1k[:512, :512] = _box2(metal_1k)
    atlas_1k[:512, 512:] = _box2(ground_1k)
    atlas_1k[512:, :512] = _box2(stone_1k)
    atlas_1k[512:, 512:] = _box2(weave_1k)

    decal_1k = _make_ortho_decal_hell(metal_1k)
    return {
        "metal_plates013": build_mip_pyramid(metal_1k),
        "ground_068": build_mip_pyramid(ground_1k),
        "stone_paving070": build_mip_pyramid(stone_1k),
        "uv_atlas_4in1": build_mip_pyramid(atlas_1k),
        "ortho_decal_hell": build_mip_pyramid(decal_1k),
    }


def analyze_complexity(phys_map):
    """Quantify intrinsic channel stds, Albedo->ORM nonlinear R^2, and top-4 PCA variance."""
    def poly3(x):
        r, g, b = x[:, 0], x[:, 1], x[:, 2]
        return np.column_stack([
            np.ones(len(x)), r, g, b, r*r, g*g, b*b, r*g, r*b, g*b,
            r**3, g**3, b**3, r*r*g, r*r*b, g*g*r, g*g*b, b*b*r, b*b*g, r*g*b,
        ])

    def r2_nl(X, y):
        v = np.var(y)
        if v < 1e-4:
            return None
        w = np.linalg.solve(X.T @ X + 1e-4 * np.eye(X.shape[1]), X.T @ y)
        return float(max(0.0, 1.0 - np.mean((y - X @ w) ** 2) / v))

    lines = [
        f"{'material':<17} | {'std(R/M/AO)':<17} | {'R2_R':>5} {'R2_M':>5} {'R2_AO':>5} {'R2_Nx':>5} | {'PCA4(9ch)':>9} {'PCA6(9ch)':>9}"
    ]
    lines.append("-" * len(lines[0]))
    stats = {}
    for name, mips in phys_map.items():
        enc = m.encode(mips[0])[::4, ::4].reshape(-1, 9).astype(np.float64)
        X = poly3(enc[:, :3])
        r2_r, r2_m, r2_ao, r2_nx = (r2_nl(X, enc[:, j]) for j in (6, 7, 8, 3))
        c9 = enc - enc.mean(0)
        s = np.linalg.svd(c9, compute_uv=False) ** 2
        v4, v6 = float(s[:4].sum() / s.sum()), float(s[:6].sum() / s.sum())
        sr, sm, sao = float(enc[:, 6].std()), float(enc[:, 7].std()), float(enc[:, 8].std())
        stats[name] = dict(std_r=sr, std_m=sm, std_ao=sao, r2_r=r2_r, r2_m=r2_m, r2_ao=r2_ao, r2_nx=r2_nx, pca4=v4, pca6=v6)
        fmt = lambda v: "  —  " if v is None else f"{v:5.2f}"
        lines.append(
            f"{name:<17} | {sr:.2f} / {sm:.2f} / {sao:.2f} | {fmt(r2_r)} {fmt(r2_m)} {fmt(r2_ao)} {fmt(r2_nx)} | "
            f"{v4*100:8.2f}% {v6*100:8.2f}%"
        )
    return "\n".join(lines), stats


def eval_3x_bc7(phys, smoke):
    """Real ISPC 3xBC7 hardware baseline (3 textures x 11 mips = 4,194,384 B) evaluated on holdA+holdB."""
    # Pack each mip into 3 RGBA8 BC7 textures: tex0=[albedo,1], tex1=[normal,1], tex2=[rough,metal,ao,1]
    dec_mips = []
    for lv in phys:
        enc = m.encode(lv)
        h, w, _ = enc.shape
        out = np.empty((h, w, 9), dtype=np.float32)
        for ch_slice, dst_slice in ((slice(0, 3), slice(0, 3)), (slice(3, 6), slice(3, 6)), (slice(6, 9), slice(6, 9))):
            rgba = np.ones((h, w, 4), dtype=np.float32)
            rgba[..., :3] = np.clip(enc[..., ch_slice], 0.0, 1.0)
            u8 = np.rint(rgba * 255.0).clip(0, 255).astype(np.uint8)
            pad = np.pad(u8, ((0, max(0, 4 - h)), (0, max(0, 4 - w)), (0, 0)), mode="edge")
            dec = c.decompress(c.compress(pad), len(pad))[:h, :w, :3].astype(np.float32) / 255.0
            out[..., dst_slice] = dec
        dec_mips.append(out)

    pooled_splits = []
    for key in ("holdA", "holdB"):
        uv = plan4.eval_uv(key, smoke)
        gt = measure.reference(phys, uv)
        gt_rel = [pbr7.relight_np(t) for t in gt]
        # Hardware trilinear on each of the 3 BC7 textures separately
        s11 = np.stack([m.sample(lv, uv) for lv in dec_mips], axis=0)
        rows = []
        for idx, lam in enumerate(k.EVAL_LODS):
            lo = min(int(math.floor(lam)), 10)
            hi = min(lo + 1, 10)
            frac = lam - lo
            pred = (1.0 - frac) * s11[lo] + frac * s11[hi]
            y = m.post(pred)
            target = gt[idx]
            err = (y - target) ** 2
            mse = float(err.mean())
            cos = 4.0 * np.sum((y[:, 3:6] - 0.5) * (target[:, 3:6] - 0.5), axis=1)
            r_mse = float(((pbr7.relight_np(y) - gt_rel[idx]) ** 2).mean())
            rows.append([
                float(-10.0 * np.log10(max(mse, 1.0e-12))),
                mse,
                float(np.percentile(np.degrees(np.arccos(cos.clip(-1.0, 1.0))), 95)),
                *[float(np.sqrt(err[:, j].mean())) for j in (6, slice(0, 3), 7, 8)],
                float(-10.0 * np.log10(max(r_mse, 1.0e-12))),
                r_mse,
            ])
        pooled_splits.append(np.asarray(rows, dtype=np.float64))
    a, b = pooled_splits
    pooled = 0.5 * (a + b)
    pooled[:, 0] = -10.0 * np.log10(np.maximum(pooled[:, 1], 1.0e-12))
    pooled[:, 3:7] = np.sqrt(0.5 * (a[:, 3:7] ** 2 + b[:, 3:7] ** 2))
    pooled[:, 7] = -10.0 * np.log10(np.maximum(pooled[:, 8], 1.0e-12))
    hs = sc.brief(pooled.tolist())
    hs["l0_normal_p95"] = float(pooled[0, 2])
    hs["l0_roughness_rmse"] = float(pooled[0, 3])
    hs["l0_color_rmse"] = float(pooled[0, 4])
    hs["l0_metallic_rmse"] = float(pooled[0, 5])
    hs["l0_ao_rmse"] = float(pooled[0, 6])
    return hs, dec_mips[0]


def _render_preview_tile(pbr_enc_1024):
    """Render 1024x1024 encoded PBR [0,1]^9 under single realistic oblique sun + IBL for human visual inspection."""
    # Use probe 1 (oblique specular) + probe 0 (overhead) blended 50/50 -> crisp natural material look!
    # Process in 128-row strips to keep RAM tiny.
    H, W, _ = pbr_enc_1024.shape
    out = np.empty((H, W, 3), dtype=np.float32)
    for y0 in range(0, H, 128):
        strip = m.post(pbr_enc_1024[y0 : y0 + 128].reshape(-1, 9))
        rel = pbr7.relight_np(strip)  # [N, 6, 3]
        # Blend overhead (0), oblique-X spec (1), raking bump (4) for rich 3D visual read
        vis = 0.40 * rel[:, 0] + 0.35 * rel[:, 1] + 0.25 * rel[:, 4]
        out[y0 : y0 + 128] = vis.reshape(128, W, 3)
    return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)


def save_visual_sheet(out_path, name, gt_enc, bc7_enc, arm_preds, arm_metrics):
    """Save 1:1 visual comparison sheet: Relit Preview + Albedo + Normal + 8x Relit Error across GT, 3xBC7, and 4D arms."""
    # Choose a sharp representative 384x384 1:1 crop (for uv_atlas_4in1 center on the 4-way seam at 512,512;
    # for ortho_decal_hell capture crisp text + checkerboard + wetness boundary at y=155..539, x=420..804!)
    if name == "uv_atlas_4in1":
        y0, x0 = 320, 320
    elif name == "ortho_decal_hell":
        y0, x0 = 155, 420
    else:
        y0, x0 = 256, 256
    sz = 384
    sl = (slice(y0, y0 + sz), slice(x0, x0 + sz))

    gt_rel = _render_preview_tile(gt_enc)[sl]
    cols = [("Ground Truth", gt_enc[sl], gt_rel)]
    bc7_rel = _render_preview_tile(bc7_enc)[sl]
    cols.append((f"3xBC7 (4.19MB | Q35 {arm_metrics['bc7_3x']['q35']:.1f})", bc7_enc[sl], bc7_rel))
    for arm, enc in arm_preds.items():
        rel = _render_preview_tile(enc)[sl]
        mt = arm_metrics[arm]
        cols.append((f"{arm} (1.40MB | Q35 {mt['q35']:.1f} relL0 {mt['relit_l0']:.1f})", enc[sl], rel))

    pad, lbl = 8, 26
    rows_labels = ["GGX Relit (1:1 crop)", "Albedo sRGB", "Normal Map", "8x Relit Error (black=0)"]
    W_out = len(cols) * sz + (len(cols) + 1) * pad
    H_out = lbl + len(rows_labels) * (sz + pad) + pad
    canvas = Image.new("RGB", (W_out, H_out), (22, 22, 26))
    draw = ImageDraw.Draw(canvas)

    for ci, (title, enc_c, rel_c) in enumerate(cols):
        px = pad + ci * (sz + pad)
        draw.text((px + 4, 5), title, fill=(240, 240, 240))
        alb_u8 = (np.clip(enc_c[..., :3], 0, 1) * 255.0).astype(np.uint8)
        nrm_u8 = (np.clip(enc_c[..., 3:6], 0, 1) * 255.0).astype(np.uint8)
        err = np.abs(rel_c.astype(np.float32) - gt_rel.astype(np.float32)).mean(-1) * 8.0
        hm = np.stack([
            np.clip(err, 0, 255), np.clip(err * 0.45, 0, 255), np.clip((err - 128) * 1.5, 0, 255)
        ], axis=-1).astype(np.uint8)
        tiles = [rel_c, alb_u8, nrm_u8, hm]
        for ri, tile in enumerate(tiles):
            py = lbl + ri * (sz + pad)
            canvas.paste(Image.fromarray(tile), (px, py))
            if ci == 0:
                draw.text((px + 4, py + 4), rows_labels[ri], fill=(255, 255, 160))
    canvas.save(out_path)


def decode_full_lod0(blob, arch):
    """Decode exact 1024x1024 LOD0 encoded PBR map [1024,1024,9] from deployed BC7+FP16 blob."""
    grid, head = k.unpack7(blob, arch)
    z0 = m.split(grid, L)[0]  # [1024, 1024, 4]
    out = np.empty((1024, 1024, 9), dtype=np.float32)
    for y0 in range(0, 1024, 128):
        raw = k.decode_np(z0[y0 : y0 + 128].reshape(-1, 4), head, arch)
        out[y0 : y0 + 128] = m.post(raw).reshape(128, 1024, 9)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=PC / "runs/fbr007_stress")
    ap.add_argument("--raw", type=Path, default=REPO / "datasets/pbr_exp003/raw")
    ap.add_argument("--assets", type=Path, default=PC / "runs/exp025/assets")
    ap.add_argument("--materials", default=",".join(STRESS_MATS))
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    ap.add_argument("--codec", default="plane", choices=deploy7.CODECS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    emit = lambda msg: print(msg, flush=True)
    mats = [x.strip() for x in args.materials.split(",") if x.strip()]
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    arm_arches = {a: ARM_SPECS[a]["arch"] for a in arms}
    args.work.mkdir(parents=True, exist_ok=True)
    root = args.work / ("smoke" if args.smoke else "full")
    vis_dir = args.work / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)

    emit("Loading 2K CC0 PBR & torture-test stress materials...")
    all_phys = load_stress_materials(args.raw, args.assets)
    phys_map = {name: all_phys[name] for name in mats}
    comp_table, comp_stats = analyze_complexity(phys_map)
    emit("\n=== Intrinsic Material Complexity (vs Sponza AO=0.00 const) ===\n" + comp_table + "\n")
    put(args.work / "complexity.json", comp_stats)

    arches = sorted({ARM_SPECS[a]["arch"] for a in arms})
    engine = "eager"
    if torch.device(args.device).type == "cuda":
        qres = learn7.qualify(phys_map[mats[0]], args.device, arches=arches, loss_mode="pbr", pbr_weight=1.0)
        engine = qres["engine"]
        emit(f"CUDA Graph qualification: engine={engine} (eager/graph={qres['ratio']:.3f}x)")

    records = {}
    bc7_stats = {}
    t_all = perf_counter()

    for idx, name in enumerate(mats, 1):
        emit(f"\n=== [{idx}/{len(mats)}] Stress Material: {name} ===")
        phys = phys_map[name]
        rec_file = root / "records" / f"{name}.json.gz"
        bc7_file = root / "records" / f"{name}_bc7.json"
        if bc7_file.is_file():
            bc7_row = read(bc7_file)
            bc7_lod0 = None
        else:
            emit(f"{name}/bc7_3x evaluating real ISPC 3xBC7 baseline...")
            bc7_row, bc7_lod0 = eval_3x_bc7(phys, args.smoke)
            put(bc7_file, bc7_row)
        bc7_stats[name] = bc7_row

        if rec_file.is_file():
            emit(f"skip completed {name}")
            records[name] = json.loads(gzip.decompress(rec_file.read_bytes()))
        else:
            folder = root / "cases" / name
            item = dict(name=name, smoke=bool(args.smoke), arms={})
            for arm in arms:
                cfg = ARM_SPECS[arm]
                arch, lm, pw = cfg["arch"], cfg["loss_mode"], cfg["pbr_weight"]
                use_adj, use_admm = cfg["use_adj"], cfg["use_admm"]
                loc = folder / arm
                emit(f"{name}/{arm} base training (arch={arch}, loss={lm})")
                base_g, base_h, fit = learn7.train(
                    loc / "base" if use_admm else loc,
                    arch, phys, args.device, engine, args.smoke, emit,
                    loss_mode=lm, pbr_weight=pw, nl_reg=1e-4,
                )
                admm_info = None
                if use_admm:
                    emit(f"{name}/{arm} Real-BC7 Proximal ADMM (2 rounds)")
                    def _proj(z_in, h_in, _r, _arch=arch, _lm=lm, _pw=pw):
                        return deploy7.project_bc7(
                            _arch, z_in, h_in, phys, args.device, args.smoke,
                            codec=args.codec, loss_mode=_lm, pbr_weight=_pw,
                        )
                    grid, head, admm_info = learn7.admm_refine(
                        loc, arch, base_g, base_h, phys, args.device, engine, args.smoke, _proj, emit,
                        loss_mode=lm, pbr_weight=pw, nl_reg=1e-4,
                    )
                    parent_fp = admm_info["final"]
                else:
                    grid, head, parent_fp = base_g, base_h, fit["final"]

                export = loc / "export.json"
                if export.is_file():
                    saved = read(export)
                    require(saved["parent"] == parent_fp, f"stale export for {name}/{arm}")
                    dep_rec = saved["record"]
                    blobs = {t: (loc / f"{t}.bin").read_bytes() for t in dep_rec["outputs"]}
                else:
                    emit(f"{name}/{arm} deploying BC7 (codec={args.codec}, adj={use_adj})")
                    blobs, dep_rec = deploy7.deploy(
                        arch, grid, head, phys, args.device, args.smoke, emit,
                        codec=args.codec, loss_mode=lm, pbr_weight=pw, use_adj=use_adj,
                    )
                    for tag, blob in blobs.items():
                        atomic(loc / f"{tag}.bin", blob)
                    put(export, dict(parent=parent_fp, record=dep_rec))

                emit(f"{name}/{arm} scoring 81-LOD G-buffer + GGX Relight + FP16 audit")
                curves = sc.curves(phys, arch, grid, head, blobs, args.smoke, emit)
                item["arms"][arm] = dict(fit=fit, admm=admm_info, deploy=dep_rec, curves=curves)
                del blobs, grid, head
                gc.collect()
                if torch.device(args.device).type == "cuda":
                    torch.cuda.empty_cache()
            rec_file.parent.mkdir(parents=True, exist_ok=True)
            atomic(rec_file, gzip.compress(json.dumps(item).encode("utf-8"), compresslevel=4))
            records[name] = item

        # Save 1:1 visual comparison sheet for this stress material
        if bc7_lod0 is None:
            _, bc7_lod0 = eval_3x_bc7(phys, True)
        arm_preds = {}
        arm_mt = {"bc7_3x": bc7_row}
        tmp_sum = sc.summarize_paired({name: records[name]}, arms, arm_arches)["by_material"][name]
        for arm in arms:
            blob = (root / "cases" / name / arm / "refit.bin").read_bytes()
            arm_preds[arm] = decode_full_lod0(blob, arm_arches[arm])
            arm_mt[arm] = tmp_sum[arm]
        save_visual_sheet(vis_dir / f"{name}_compare.png", name, m.encode(phys[0]), bc7_lod0, arm_preds, arm_mt)
        emit(f"Saved visual sheet -> {vis_dir / f'{name}_compare.png'}")

    summary = sc.summarize_paired(records, arms, arm_arches)
    table = sc.format_table(summary, arms, arm_arches)
    emit("\n=== FBR-007 4D-LIMIT STRESS SUMMARY (5-material mean) ===\n" + table)

    # Also print per-material full breakdown including 3xBC7 baseline & AO RMSE!
    lines = ["\n=== Per-Material Breakdown vs Native 3xBC7 ==="]
    for name in mats:
        b = bc7_stats[name]
        lines.append(f"\n[{name}]")
        lines.append(
            f"  {'bc7_3x':<11} (4.19MB) | Q35={b['q35']:6.3f} L0={b['l0']:5.2f} n0={b['l0_normal_p95']:5.2f}d "
            f"alb={b['l0_color_rmse']:.4f} rgh={b['l0_roughness_rmse']:.4f} ao={b['l0_ao_rmse']:.4f} | "
            f"relQ35={b['relit_q35']:5.2f} relL0={b['relit_l0']:5.2f}"
        )
        for arm in arms:
            e = summary["by_material"][name][arm]
            # Extract pooled AO RMSE from holdA+holdB
            cv = records[name]["arms"][arm]["curves"]
            ao_a, ao_b = cv["holdA"]["refit"][0][6], cv["holdB"]["refit"][0][6]
            ao_rmse = math.sqrt(0.5 * (ao_a * ao_a + ao_b * ao_b))
            lines.append(
                f"  {arm:<11} (1.40MB) | Q35={e['q35']:6.3f} L0={e['l0']:5.2f} n0={e['l0_normal_p95']:5.2f}d "
                f"alb={e['l0_color_rmse']:.4f} rgh={e['l0_roughness_rmse']:.4f} ao={ao_rmse:.4f} | "
                f"relQ35={e['relit_q35']:5.2f} relL0={e['relit_l0']:5.2f} | "
                f"u8={e['val_u8_q35']:5.2f} bc7Add={e['val_refit_add_mse_e6']:5.1f} f16d={e['fp16_q35_drop_db']:.3f}"
            )
    detail_txt = "\n".join(lines)
    emit(detail_txt)
    atomic(args.work / "report.txt", (comp_table + "\n\n" + table + "\n" + detail_txt + "\n").encode("utf-8"))
    put(args.work / "summary.json", dict(seconds=perf_counter() - t_all, complexity=comp_stats, bc7_3x=bc7_stats, summary=summary))
    emit(f"\nDone in {(perf_counter() - t_all)/60.0:.1f} min -> {args.work / 'report.txt'}")


if __name__ == "__main__":
    main()
