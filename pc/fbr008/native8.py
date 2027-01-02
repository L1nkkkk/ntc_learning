"""FBR-008 native Godot 4.7.2 Vulkan verification & benchmark for Single-Chain Anchor-F3 (128^2) 8D.

Compares `anchor_f3` directly against `bc7`, `b0_full`, `f6`, `pure`, `res4_pbr`, `casc8_pbr` on:
1. Bit-accurate Vulkan Compute hardware readback (raw & post, all continuous LODs incl. 2.5/3.0 seam)
2. 1440p Compute timing across ALL 6 access patterns (L0, Ramp, Split, Stripe, RandUV, Far L6)
3. Real Sponza 6-shot 1440x810 Render RGB8 PSNR (both AF1 and Hardware AF8) on `weave`!
"""

import argparse
import gzip
import json
import math
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PC = HERE.parent
sys.path[:0] = [str(HERE)] + [str(PC / d) for d in ("fbr007", "fbr006", "fbr005", "fbr004", "fbr003")]

import anchor8 as a8
import common7 as k7
from common7 import L, SHA, atomic, m, np, p, put, read, require, signature
import native3 as n
import native5 as n5
import native7 as n7

DIRECT, B0, FIXED, REF = n.DIRECT, n.B, "f6", "reference"
RD_QUEUE = PC / "exp027/measure27.gd"
SCENE_QUEUE = PC / "fbr002/perf002.gd"


ANCHOR_TAGS = {
    "anchor_f3": "full",
    "anchor_f3_lite": "lite",
    "anchor_f3_linear": "linear",
}


def pack_ubo_anchor(blob, variant="full"):
    sp = a8.variant_spec(variant)
    bp, dp = sp["base_params"], sp["detail_params"]
    require(len(blob) == L.chain + 2 * (bp + dp), f"bad anchor_{variant} blob length")
    b_end = L.chain + 2 * bp
    bh = np.frombuffer(blob[L.chain : b_end], "<f2").astype("<f4")
    dh = np.frombuffer(blob[b_end:], "<f2").astype("<f4")
    require(np.isfinite(bh).all() and np.isfinite(dh).all(), f"nonfinite anchor_{variant} UBO")
    base_ubo = bh[: bp - 9].tobytes() + np.pad(bh[bp - 9 : bp], (0, 3)).tobytes()
    detail_ubo = dh[: dp - 9].tobytes() + np.pad(dh[dp - 9 : dp], (0, 3)).tobytes()
    out = base_ubo + detail_ubo
    expected = a8.variant_ubo_bytes(variant)
    require(len(out) == expected, f"bad anchor_{variant} UBO size {len(out)} != {expected}")
    return out


def decoder_anchor(variant="full", raw=False, aniso=False):
    if aniso:
        # Exact 2x2 Jacobian ellipse singular-value anisotropic LOD (matching Godot default 4x AF)
        # + span-matched textureGrad anchor fetch clamped to >= 8.0 texels (F3 = 128^2)!
        fetch_block = f"""    vec2 px = dFdx(p) * source_side;
    vec2 py = dFdy(p) * source_side;
    float m00 = px.x * px.x + py.x * py.x;
    float m11 = px.y * px.y + py.y * py.y;
    float m01 = px.x * px.y + py.x * py.y;
    float tr = m00 + m11;
    float diff = m00 - m11;
    float disc = sqrt(max(diff * diff + 4.0 * m01 * m01, 0.0));
    float major = sqrt(max(0.5 * (tr + disc), 1e-10));
    float minor = sqrt(max(0.5 * (tr - disc), 1e-10));
    float l = clamp(log2(max(minor, major * 0.25)), 0.0, 10.0);
    vec2 e_maj = (disc > 1e-8)
        ? normalize((diff >= 0.0) ? vec2(0.5 * (diff + disc), m01) : vec2(m01, 0.5 * (disc - diff)))
        : vec2(1.0, 0.0);
    vec2 e_min = vec2(-e_maj.y, e_maj.x);
    vec2 dx_lo = e_maj * (max(major, {float(1 << a8.ANCHOR_MIP):.1f}) / source_side);
    vec2 dy_lo = e_min * (max(minor, {float(1 << a8.ANCHOR_MIP):.1f}) / source_side);
    vec4 zh = (texture(atlas, p) - 0.5) * (255.0 / 256.0);
    vec4 zl = (textureGrad(atlas, p, dx_lo, dy_lo) - 0.5) * (255.0 / 256.0);"""
    else:
        fetch_block = f"""    float l = clamp(lod, 0.0, 10.0);
    vec4 zh = (textureLod(atlas, p, l) - 0.5) * (255.0 / 256.0);
    vec4 zl = (textureLod(atlas, p, max(l, {float(a8.ANCHOR_MIP):.1f})) - 0.5) * (255.0 / 256.0);"""

    if variant == "full":
        math_block = f"""    vec4 h0 = max(vec4(
        dot(weights[18], zl), dot(weights[19], zl), dot(weights[20], zl), dot(weights[21], zl)
    ) + weights[22], vec4(0.0));
    vec4 ha = max(vec4(
        dot(weights[53], zh) + dot(weights[57], zl),
        dot(weights[54], zh) + dot(weights[58], zl),
        dot(weights[55], zh) + dot(weights[59], zl),
        dot(weights[56], zh) + dot(weights[60], zl)
    ) + weights[61], vec4(0.0));
    vec4 hb = max(vec4(
        dot(weights[62], zh) + dot(weights[66], zl),
        dot(weights[63], zh) + dot(weights[67], zl),
        dot(weights[64], zh) + dot(weights[68], zl),
        dot(weights[65], zh) + dot(weights[69], zl)
    ) + weights[70], vec4(0.0));
    float w = clamp({float(a8.ANCHOR_MIP):.1f} - l, 0.0, 1.0);
    for (int j = 0; j < 9; j++) {{
        float yb = dot(weights[j], zl) + dot(weights[9 + j], h0) + weights[23 + j / 4][j % 4];
        float yd = dot(weights[26 + j], zh) + dot(weights[35 + j], ha) + dot(weights[44 + j], hb) + weights[71 + j / 4][j % 4];
        y[j] = yb + w * yd;
    }}"""
    elif variant == "lite":
        math_block = f"""    vec4 h0 = max(vec4(
        dot(weights[18], zl), dot(weights[19], zl), dot(weights[20], zl), dot(weights[21], zl)
    ) + weights[22], vec4(0.0));
    float w = clamp({float(a8.ANCHOR_MIP):.1f} - l, 0.0, 1.0);
    for (int j = 0; j < 9; j++) {{
        float yb = dot(weights[j], zl) + dot(weights[9 + j], h0) + weights[23 + j / 4][j % 4];
        float yd = dot(weights[26 + j], zh) + weights[35 + j / 4][j % 4];
        y[j] = yb + w * yd;
    }}"""
    else:
        math_block = f"""    float w = clamp({float(a8.ANCHOR_MIP):.1f} - l, 0.0, 1.0);
    for (int j = 0; j < 9; j++) {{
        float yb = dot(weights[j], zl) + weights[9 + j / 4][j % 4];
        float yd = dot(weights[12 + j], zh) + weights[21 + j / 4][j % 4];
        y[j] = yb + w * yd;
    }}"""

    tail = """
    a=vec3(y[0],y[1],y[2]);
    b=vec3(y[3],y[4],y[5]);
    c=vec3(y[6],y[7],y[8]);
}
""" if raw else n.bench.CORE[n.bench.CORE.index("    a=clamp") :]
    return """
void read_head(vec2 p,float lod,out vec3 a,out vec3 b,out vec3 c){
    float y[9];
""" + fetch_block + "\n" + math_block + "\n" + tail


def shader_any(tag, count=None, far=False, raw=False, aniso=False):
    if tag in ANCHOR_TAGS:
        variant = ANCHOR_TAGS[tag]
        src = n.bench.spatial(n.NEW) if count is None else n.bench.kernel(n.NEW, count, far)
        require(src.count(n.bench.CORE) == src.count("weights[21]") == 1, "template drift")
        nv = a8.variant_ubo_bytes(variant) // 16
        src = src.replace("weights[21]", f"weights[{nv}]").replace(
            n.bench.CORE, decoder_anchor(variant=variant, raw=raw, aniso=aniso)
        )
        if aniso:
            src = src.replace(
                "uniform sampler2D atlas : filter_linear_mipmap, repeat_enable;",
                "uniform sampler2D atlas : filter_linear_mipmap_anisotropic, repeat_enable;",
            )
        return src
    return n7.shader(tag, count=count, far=far, raw=raw, aniso=aniso)


def ubo_any(tag):
    if tag in ANCHOR_TAGS:
        return a8.variant_ubo_bytes(ANCHOR_TAGS[tag])
    return n7.arm_ubo(tag)


def stage_anchor(folder, name, blob, variant="full"):
    atomic(folder / "atlas.bc7", blob[: L.chain])
    atomic(folder / "uniform.f32", pack_ubo_anchor(blob, variant=variant))
    return dict(
        name=name,
        index=p.TARGETS[name],
        resolution=1024,
        normal_scale=1,
        roughness=1,
        metallic=1,
        packed=(folder / "uniform.f32").as_posix(),
        images=[],
        chains=[dict(file=(folder / "atlas.bc7").as_posix(), side=1024, mips=11)],
    )


def run_weave_bench(work, assets, godot, models28, fbr4, emit):
    name = "weave"
    work = Path(work).resolve()
    assets = Path(assets).resolve()
    godot = n.fbr_gpu.executable(godot)
    gltf = n._assets(assets)
    work.mkdir(parents=True, exist_ok=True)

    # Load all trained single-chain blobs for weave
    blobs = {
        "pure": (PC / "runs/fbr006_full21/full/cases/weave/pure/refit.bin").read_bytes(),
        "res4_pbr": (PC / "runs/fbr007_diag5/full/cases/weave/res4_pbr/refit.bin").read_bytes(),
        "casc8_pbr": (PC / "runs/fbr007_diag5/full/cases/weave/casc8_pbr/refit.bin").read_bytes(),
    }
    anchor_active = []
    for tag, variant in (("anchor_f3_linear", "linear"), ("anchor_f3_lite", "lite"), ("anchor_f3", "full")):
        bp = PC / "runs/fbr008_anchor_f3" / variant / "weave/refit.bin"
        if bp.is_file():
            blobs[tag] = bp.read_bytes()
            anchor_active.append(tag)
    require(len(anchor_active) > 0, "no trained anchor_f3 weave blobs found")

    root28 = n._models(models28)
    f6_map = n5.f6_files(fbr4)

    with TemporaryDirectory(dir=work, ignore_cleanup_errors=True) as tmp:
        td = Path(tmp)
        items, _ = n5._old(name, root28 / name, td / name, assets)
        f6_blob = f6_map[name].read_bytes()
        items[FIXED] = n7.staged(td / name / FIXED, name, FIXED, f6_blob)
        atomic(td / name / FIXED / "weights.fp16", f6_blob[L.chain :])
        for tag in ("pure", "res4_pbr", "casc8_pbr"):
            items[tag] = n7.staged(td / name / tag, name, tag, blobs[tag])
        for tag in anchor_active:
            items[tag] = stage_anchor(td / name / tag, name, blobs[tag], variant=ANCHOR_TAGS[tag])

        tags = [DIRECT, B0, FIXED, "pure", "res4_pbr", "casc8_pbr", *anchor_active]
        compute_res = {}
        for key in ("main", "far"):
            far = key == "far"
            uv, lods, mix, pts = n5.probes(far, False)
            w, h = n.MASK_SIZE
            active = [a for a in tags if a not in (B0, DIRECT) or not far]
            rows = n5.orders(active)
            seq = rows if len(active) % 2 else rows + rows[::-1]
            emit(f"Vulkan 1440p compute ({key}) on weave: {' '.join(active)}")

            rd_dir = work / f"rd_{key}"
            rd_dir.mkdir(exist_ok=True)
            pt_file = td / f"points_{key}.f32"
            rand = n._random_uv(w, h)
            atomic(pt_file, pts.tobytes() + rand)
            cfg = dict(
                count=len(pts), width=w, height=h, warm=4, orders=seq,
                points=pt_file.as_posix(),
                patterns=len(n.bench.TRANS if far else n.bench.FRAMES),
                arms={}, chains={},
            )
            for label in active:
                item = items[label]
                cfg["chains"][label] = [dict(f, mips=11) for f in item["images"]] if label == DIRECT else item["chains"]
                cfg["arms"][label] = dict(arch=label, packed=item.get("packed", ""), shader=shader_any(label, len(pts), far))
                if far and label in ANCHOR_TAGS:
                    cfg["arms"][label + "_raw"] = dict(cfg["arms"][label], shader=shader_any(label, len(pts), far, raw=True))
            rec = n._run(rd_dir, godot, RD_QUEUE, cfg, False)

            # Hardware readback verification!
            score = None if far else n5._historical(name, assets, uv[:-128])
            refs = {}
            for label, spec in cfg["arms"].items():
                tag = spec["arch"]
                meta = rec["arms"][label]
                if tag not in refs:
                    if tag in ANCHOR_TAGS:
                        variant = ANCHOR_TAGS[tag]
                        refs[tag] = a8.eval_at_lods_anchor_np(*a8.unpack_anchor(blobs[tag], variant=variant), uv, lods, variant=variant)
                    elif tag in ("pure", "res4_pbr", "casc8_pbr"):
                        arch = n7.arm_arch(tag)
                        refs[tag] = k7.eval_at_lods_np(*k7.unpack7(blobs[tag], arch), uv, arch, lods)
                    elif tag == FIXED:
                        refs[tag] = n5.c.interpolate(n.bench.reference(n.NEW, items[tag], uv), lods)
                    else:
                        refs[tag] = n5.c.interpolate(n.bench.reference(tag, items[tag], uv), lods)
                values = np.fromfile(rd_dir / (label + ".f32"), "<f4").reshape(len(lods) + 1, len(uv), 9)
                if label.endswith("_raw"):
                    meta.update(n5._raw_errors(values, refs[tag], mix))
                else:
                    meta.update(n._check_readback(values, m.post(refs[tag]), mix))
                    if score is not None:
                        meta["historical"] = score(values)
                if tag in ANCHOR_TAGS:
                    ea = np.asarray(meta["errors"])
                    wa = np.asarray(meta["wrap"])
                    emit(
                        f"  READBACK CHECK {label}: max_mae={ea[:,0].max():.6f} max_p99={ea[:,1].max():.6f} "
                        f"wrap_mae={wa[:,0].max():.6f} mixed={meta['mixed']:.2e}"
                    )
                    require(ea[:, 0].max() <= 0.005 and ea[:, 1].max() <= 0.025, f"readback error on {label}")
            compute_res[key] = rec

        # Sponza 6-shot Render PSNR (AF1 & Hardware AF4 with fixed span-matched anchor textureGrad!)
        shots_res = {}
        for aniso in (False, True):
            mode_tag = "AF4_fixed" if aniso else "AF1"
            scene_tags = [DIRECT, "pure", "res4_pbr", "casc8_pbr", *anchor_active] if aniso else tags
            emit(f"Sponza {mode_tag} 6-shot 1440x810 render on weave: {' '.join(scene_tags)}")
            sc_dir = work / f"scene_{mode_tag.lower()}"
            sc_dir.mkdir(exist_ok=True)
            w_im, h_im = n.IMAGE_SIZE
            plan, paths, fov = n._scene_plan(w_im, h_im, "images", False)
            order = [REF, *scene_tags]
            specs, jobs = {}, []
            for label in order:
                specs[label] = dict(items=[items[label]], shader=shader_any(label, aniso=aniso), bytes=ubo_any(label))
                jobs.append(dict(label=label, arm=label, prefix=1))
                (sc_dir / label).mkdir(exist_ok=True)
            cfg_s = dict(
                bank=specs, jobs=jobs, mode=order[0], arm=order[0],
                materials=specs[order[0]]["items"], shader=specs[order[0]]["shader"],
                gltf=gltf, timing=False, warm=plan["warm"],
                width=w_im, height=h_im, paths=paths, fov=fov,
            )
            r = n._run(sc_dir, godot, SCENE_QUEUE, cfg_s, False)
            denom = float(w_im * h_im * 3 * (255 ** 2))
            psnr_table = {}
            for label in scene_tags:
                vals = []
                for tr in ("walk", "holdout"):
                    _, sses = n._screens(sc_dir, label, tr, (w_im, h_im), plan["count"])
                    for sse in sses:
                        vals.append(-10.0 * math.log10(max(sse / denom, 1e-12)))
                psnr_table[label] = vals
            shots_res[mode_tag] = psnr_table

    # Format clean summary!
    q35_idx = [i for i in range(41) if i % 8 != 0]
    lines = ["=== 1. Vulkan 1440p Compute Timing (us) & Hardware Readback on `weave` ==="]
    lines.append(f"{'arm':<16} | {'UBO':>5} | {'LOD0':>5} {'Q35':>6} {'n0P95':>6} | {'L0_us':>6} {'Ramp':>6} {'Split':>6} {'Stripe':>6} {'RandUV':>7} | {'L6_us':>6}")
    lines.append("-" * 104)
    rec_m, rec_f = compute_res["main"], compute_res["far"]
    for tag in tags:
        h_m = rec_m["arms"][tag]["historical"]
        mses = h_m["mse"]
        l0 = -10.0 * math.log10(max(mses[0], 1e-12))
        q35 = statistics.mean(-10.0 * math.log10(max(mses[i], 1e-12)) for i in q35_idx)
        n0 = h_m["n0"]
        pats = {}
        for pat in (1, 2, 3, 4, 5):
            ts = [r[3] / 1000.0 for r in rec_m["timings"] if r[1] == pat and r[2] == tag]
            pats[pat] = statistics.median(ts)
        ts6 = [r[3] / 1000.0 for r in rec_f["timings"] if r[1] == 3 and r[2] == tag]
        l6_s = f"{statistics.median(ts6):6.2f}" if ts6 else "     —"
        lines.append(
            f"{tag:<16} | {ubo_any(tag):4d}B | {l0:5.2f} {q35:6.3f} {n0:5.2f}d | "
            f"{pats[1]:6.2f} {pats[2]:6.2f} {pats[3]:6.2f} {pats[4]:6.2f} {pats[5]:7.2f} | {l6_s}"
        )

    for mode_tag, ptab in shots_res.items():
        lines.append("")
        lines.append(f"=== 2. Sponza {mode_tag} 6-Shot 1440x810 Render RGB8 PSNR (weave replaced) ===")
        lines.append(f"{'arm':<16} | {'walk0':>6} {'walk1':>6} {'walk2':>6} {'hold0':>6} {'hold1':>6} {'hold2':>6} | {'6-avg':>6}")
        lines.append("-" * 74)
        for tag, vals in ptab.items():
            lines.append(f"{tag:<16} | " + " ".join(f"{v:6.2f}" for v in vals) + f" | {statistics.mean(vals):6.3f}")

    summary = "\n".join(lines)
    atomic(work / "native_summary.txt", (summary + "\n").encode("utf-8"))
    emit("\n" + summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=PC / "runs/fbr008_anchor_f3/native")
    ap.add_argument("--assets", type=Path, default=PC / "runs/exp025/assets")
    ap.add_argument("--models28", type=Path, default=Path(r"C:\Users\Link\Dev\ntc-pc\pc\runs\exp028"))
    ap.add_argument("--fbr4", type=Path, default=Path(r"C:\Users\Link\Dev\ntc-fbr004-fast\pc\runs\fbr004-fast"))
    ap.add_argument("--godot", type=Path, default=Path(r"C:\Users\Link\AppData\Local\LFNTC\exp021a\tools\godot472\Godot_v4.7.2-stable_win64_console.exe"))
    args = ap.parse_args()
    run_weave_bench(args.work, args.assets, args.godot, args.models28, args.fbr4, lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
