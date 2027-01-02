"""FBR-007 native Godot 4.7.2 Vulkan benchmarks, hardware readback verification, and AF1/AF8 Sponza replay.

Supports both:
- Full 21-material Sponza Vulkan benchmarks (Compute Ramp + 1440p Viewport P50 + 6-shot Render PSNR)
- Partial diagnostic material overlays (e.g., diag5: weave, slot17, slot23, slot13, floor), where
  untested materials use exact reference textures so 6-shot Sponza RGB8 Render PSNR isolates the
  exact visual impact of FBR-007 arms (`res4_base`, `res4_pbr`, `casc4_pbr`, `casc4_admm`, `casc8_*`).
"""

import argparse
import gzip
import json
import math
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory

from common7 import (
    ARCHS, HERE, L, PC, SHA, UBO_BYTES, atomic, eval_at_lods_np,
    m, np, p, pack_ubo, put, read, require, shader_body, signature, unpack7,
)
import native3 as n
import native5 as n5
from run_fbr007 import ARM_SPECS

DIRECT, B0, FIXED, REF = n.DIRECT, n.B, "f6", "reference"
RD_QUEUE = PC / "exp027/measure27.gd"
SCENE_QUEUE = PC / "fbr002/perf002.gd"


def arm_arch(tag):
    if tag in ARM_SPECS:
        return ARM_SPECS[tag]["arch"]
    return tag


def arm_ubo(tag):
    arch = arm_arch(tag)
    if arch in UBO_BYTES:
        return UBO_BYTES[arch]
    if tag == FIXED:
        return 336
    if tag == B0:
        return n.UNIFORM[B0]
    return 0


def decoder(arch, raw=False, aniso=False):
    require(arch in ARCHS, f"unknown FBR-007 arch: {arch}")
    fetch = "texture(atlas, p)" if aniso else "textureLod(atlas, p, l)"
    body = shader_body(arch, fetch=fetch)
    tail = """
    a=vec3(y[0],y[1],y[2]);
    b=vec3(y[3],y[4],y[5]);
    c=vec3(y[6],y[7],y[8]);
}
""" if raw else n.bench.CORE[n.bench.CORE.index("    a=clamp") :]
    return """
void read_head(vec2 p,float lod,out vec3 a,out vec3 b,out vec3 c){
    float l=clamp(lod,0.0,10.0);
    float y[9];
""" + body + "\n" + tail


def shader(tag, count=None, far=False, raw=False, aniso=False):
    require(not (aniso and count is not None), "aniso is spatial-shader only")
    arch = arm_arch(tag)
    template = n.NEW if arch in (*ARCHS, FIXED) else arch
    src = n.bench.spatial(template) if count is None else n.bench.kernel(template, count, far)
    if arch in ARCHS:
        require(src.count(n.bench.CORE) == src.count("weights[21]") == 1, "template drift")
        # CRITICAL: replace weights[21] BEFORE inserting body so body's own weights[21] stays intact!
        src = src.replace("weights[21]", f"weights[{UBO_BYTES[arch] // 16}]").replace(
            n.bench.CORE, decoder(arch, raw, aniso)
        )
        if aniso:
            src = src.replace(
                "uniform sampler2D atlas : filter_linear_mipmap, repeat_enable;",
                "uniform sampler2D atlas : filter_linear_mipmap_anisotropic, repeat_enable;",
            )
        return src
    require(not raw, "raw kernel only for FBR-007 arches")
    if aniso and arch in (DIRECT, REF):
        src = src.replace("filter_linear_mipmap, repeat_enable;", "filter_linear_mipmap_anisotropic, repeat_enable;")
        src = src.replace("textureLod(tex_c,p,l)", "texture(tex_c,p)")
        src = src.replace("textureLod(tex_n,p,l)", "texture(tex_n,p)")
        src = src.replace("textureLod(tex_m,p,l)", "texture(tex_m,p)")
    return src


def staged(folder, name, tag, blob):
    arch = arm_arch(tag)
    atomic(folder / "atlas.bc7", blob[: L.chain])
    ubo = n5.pack(blob, FIXED) if tag == FIXED else pack_ubo(blob, arch)
    atomic(folder / "uniform.f32", ubo)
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


def prepare(folder, blobs, arms, assets, models28, fbr4, smoke, emit, include_controls=True):
    root = None
    if not smoke and include_controls and models28 is not None:
        try:
            root = n._models(models28)
        except ValueError:
            pass
    fixed = {} if (smoke or not include_controls) else n5.f6_files(fbr4)
    full21 = set(blobs) == set(n.NAMES)
    names = list(blobs) if smoke else list(n.NAMES)
    bank, rebuilt = {}, {}
    for name in names:
        dest = folder / name
        items = {}
        if not smoke:
            items, rebuilt[name] = n5._old(name, root / name if root else None, dest, assets)
            if not include_controls:
                items.pop(B0, None)
            if fixed and full21:
                items[FIXED] = staged(dest / FIXED, name, FIXED, fixed[name].read_bytes())
        if name in blobs:
            for tag in arms:
                items[tag] = staged(dest / tag, name, tag, blobs[name][tag])
        bank[name] = items
    skipped = {}
    if not smoke and include_controls:
        for arm in (B0, FIXED):
            absent = [k for k in n.NAMES if arm not in bank[k]]
            if absent:
                skipped[arm] = absent
                emit(f"Skip {arm}: {len(absent)} missing models")
                for row in bank.values():
                    row.pop(arm, None)
    return bank, dict(rebuilt=rebuilt, skipped=skipped, full21=full21)


def _plan(tags, far, smoke):
    _, lods, _, pts = n5.probes(far, smoke)
    w, h = (192, 104) if smoke else n.MASK_SIZE
    active = [a for a in tags if a not in (B0, DIRECT) or not far]
    rows = n5.orders(active)
    seq = rows[:1] if smoke else (rows if len(active) % 2 else rows + rows[::-1])
    return dict(
        width=w,
        height=h,
        warm=0 if smoke else 4,
        count=len(pts),
        probes_sha=SHA(pts.tobytes()),
        levels=lods.tolist(),
        patterns=n.bench.TRANS if far else n.bench.FRAMES,
        orders=seq,
    )


def _rd(folder, godot, items, row, plan, arms, far, smoke, name, assets):
    uv, lods, mix, pts = n5.probes(far, smoke)
    folder.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=folder, ignore_cleanup_errors=True) as scratch:
        path = Path(scratch) / "points.f32"
        rand = n._random_uv(plan["width"], plan["height"])
        atomic(path, pts.tobytes() + rand)
        cfg = {k: plan[k] for k in ("count", "width", "height", "warm", "orders")}
        cfg.update(points=path.as_posix(), patterns=len(plan["patterns"]), arms={}, chains={})
        for label in plan["orders"][0]:
            item = items[label]
            cfg["chains"][label] = (
                [dict(f, mips=11) for f in item["images"]] if label == DIRECT else item["chains"]
            )
            cfg["arms"][label] = dict(
                arch=label, packed=item.get("packed", ""), shader=shader(label, len(pts), far)
            )
            if far and label in arms:
                cfg["arms"][label + "_raw"] = dict(
                    cfg["arms"][label], shader=shader(label, len(pts), far, raw=True)
                )
        rec = n._run(folder, godot, RD_QUEUE, cfg, smoke)
    rec.update(**plan, random_uv_sha=SHA(rand))
    refs = {}
    score = None if far or smoke else n5._historical(name, assets, uv[:-128])
    for label, spec in cfg["arms"].items():
        tag = spec["arch"]
        meta = rec["arms"][label]
        fp = SHA(Path(spec["packed"]).read_bytes()) if spec["packed"] else ""
        require(meta["spirv"] == n.pl.file_hash(folder / (label + ".spv")) and meta["packed_sha"] == fp,
                "compute upload " + label)
        if tag not in refs:
            if tag in arms:
                arch = arm_arch(tag)
                refs[tag] = eval_at_lods_np(*unpack7(row[tag], arch), uv, arch, lods)
            elif tag == FIXED:
                refs[tag] = n5.c.interpolate(n.bench.reference(n.NEW, items[tag], uv), lods)
            else:
                refs[tag] = n5.c.interpolate(n.bench.reference(tag, items[tag], uv), lods)
        values = np.fromfile(folder / (label + ".f32"), "<f4").reshape(len(lods) + 1, len(uv), 9)
        if label.endswith("_raw"):
            meta.update(n5._raw_errors(values, refs[tag], mix))
        else:
            meta.update(n._check_readback(values, m.post(refs[tag]), mix))
            if score is not None:
                meta["historical"] = score(values)
    return rec


def verify_rd(rec, tags, arms, far, smoke):
    n._device(rec, smoke)
    plan = _plan(tags, far, smoke)
    labels = set(plan["orders"][0])
    if far:
        labels.update(a + "_raw" for a in arms)
    require(not rec["skipped"] and set(rec["arms"]) == labels, "compute probes changed")
    for label, meta in rec["arms"].items():
        is_raw = label.endswith("_raw")
        tag = label.removesuffix("_raw")
        require(
            meta["uniform_bytes"] == arm_ubo(tag) and 0 <= meta["mixed"] < 1e-4,
            f"UBO/mixed mismatch on {label}",
        )
        if not is_raw:
            lo, hi = meta["normal"]
            require(0.999 < lo <= hi < 1.001, "GPU normal length")
        for key in ("errors", "wrap"):
            a = np.asarray(meta[key])
            require(
                a.shape == (len(plan["levels"]), 3)
                and np.isfinite(a).all()
                and a[:, 0].max() <= 0.005
                and a[:, 1].max() <= 0.025,
                f"readback error {label} {key} max_mae={a[:,0].max():.6f}",
            )


def _scene(folder, godot, bank, gltf, tags, active_names, step, smoke=False, aniso=False):
    screenshot = step == "images"
    if smoke:
        plan, paths, fov = n._scene_plan(256, 144, 0, True)
        order = list(tags)
    else:
        w, h = n.IMAGE_SIZE if screenshot else n.MASK_SIZE
        plan, paths, fov = n._scene_plan(w, h, "images" if screenshot else 0, False)
        order = [REF, *tags] if screenshot else n5.orders(tags)[step]
    timed = not screenshot
    folder.mkdir(parents=True, exist_ok=True)
    specs, jobs = {}, []
    for label in order:
        specs[label] = dict(
            items=[bank[k][label] if label in bank[k] else bank[k][REF] for k in active_names],
            shader=shader(label, aniso=aniso),
            bytes=arm_ubo(label),
        )
        # Note: if partial overlay (some mats use REF), use REF shader only when label==REF;
        # for partial overlays, replace ONLY active_names! Wait: perf002 swaps materials[0..prefix],
        # so active_names MUST be the exact tested materials (prefix = len(active_names))!
        jobs.append(dict(label=label, arm=label, prefix=len(active_names)))
        if not timed:
            (folder / label).mkdir(exist_ok=True)
    initial = jobs[0]["arm"]
    cfg = dict(
        bank=specs,
        jobs=jobs,
        mode=initial,
        arm=initial,
        materials=specs[initial]["items"],
        shader=specs[initial]["shader"],
        gltf=gltf,
        timing=timed,
        warm=plan["warm"],
        width=plan["size"][0],
        height=plan["size"][1],
        paths=paths,
        fov=fov,
    )
    r = n._run(folder, godot, SCENE_QUEUE, cfg, smoke)
    require(r["size"] == plan["size"], "viewport size")
    r.update({**plan, "order": order, "step": step, "cameras": {}, "samples": {}, "changed": {}, "aniso": bool(aniso)})
    if not timed:
        r["sse_rgb8"] = {}
    for label, run_rec in r.pop("runs").items():
        r["changed"][label] = run_rec["changed"]
        samples = r["samples"][label] = {}
        if not timed:
            r["sse_rgb8"][label] = {}
        for track in n.TRACKS:
            q = run_rec["tracks"][track]
            key = signature(q["views"])
            require(
                q["effective_count"] == len(q["views"]) == plan["count"]
                and r["cameras"].setdefault(track, key) == key,
                "effective cameras",
            )
            if timed:
                samples[track] = q["times"]
            else:
                samples[track], r["sse_rgb8"][label][track] = n._screens(
                    folder, label, track, plan["size"], plan["count"]
                )
    return r


def run_benchmark(
    folder, blobs, arms, assets, godot, models28, fbr4, smoke=False, aniso=False, shots_only=False, emit=print
):
    names = list(blobs)
    require(names and all(set(x) == set(arms) for x in blobs.values()), "model set mismatch")
    payloads = {k: {a: SHA(v) for a, v in row.items()} for k, row in blobs.items()}
    folder, assets = Path(folder).resolve(), Path(assets).resolve()
    godot = n.fbr_gpu.executable(godot)
    gltf = n._assets(assets)
    folder.mkdir(exist_ok=True, parents=True)
    full21 = set(names) == set(n.NAMES)
    include_controls = (not aniso) and full21 and (not shots_only)
    with TemporaryDirectory(dir=folder, ignore_cleanup_errors=True) as temp:
        bank, controls = prepare(
            Path(temp), blobs, arms, assets, models28, fbr4, smoke, emit, include_controls=include_controls
        )
        tags = list(arms) if smoke else ([DIRECT, *arms] if not include_controls else [
            *[a for a in (DIRECT, B0, FIXED) if a not in controls["skipped"]], *arms
        ])
        log = dict(
            smoke=bool(smoke),
            aniso=bool(aniso),
            shots_only=bool(shots_only),
            full21=bool(full21),
            materials=list(names),
            arms=list(arms),
            tags=tags,
            payloads=payloads,
            controls=controls,
            assets=n.ASSETS_SHA,
            compute={},
            scenes=[],
        )
        identity = signature([log, p.normhash(Path(__file__)), p.normhash(HERE / "common7.py")])
        cache_dir = folder / identity[:16]

        def cached(k, make):
            return p.prev.old.cached(cache_dir / (k + ".json"), signature([identity, k]), make)

        if not aniso:
            for i, name in enumerate(names, 1):
                emit(f"Vulkan compute {i}/{len(names)} {name} ({' '.join(tags)})")
                pair = log["compute"][name] = {}
                for key in ("main", "far"):
                    far = key == "far"
                    plan = _plan(tags, far, smoke)

                    def probe():
                        z = _rd(cache_dir / f"{key}-{name}", godot, bank[name], blobs[name], plan, arms, far, smoke, name, assets)
                        z.update(name=name, models=payloads[name])
                        verify_rd(z, tags, arms, far, smoke)
                        return z

                    rec = pair[key] = cached(f"{key}-{name}", probe)
                    verify_rd(rec, tags, arms, far, smoke)

        # Scene steps: perf002 replaces ONLY active_names (leaves untouched mats as scene default/REF)!
        if smoke:
            steps = [0]
        elif shots_only:
            steps = ["images"]
        else:
            steps = ["images", *range(len(n5.orders(tags)))]
        for step in steps:
            mode_tag = "AF8" if aniso else "AF1"
            emit(f"Sponza {mode_tag} step={step} ({len(names)} materials, {len(tags)} arms)")
            r = cached(
                f"scene-{step}",
                lambda: _scene(cache_dir / f"scene-{step}", godot, bank, gltf, tags, names, step, smoke, aniso),
            )
            log["scenes"].append(r)

        screens = {}
        if not smoke and log["scenes"]:
            img_rec = log["scenes"][0]
            for label, tracks in img_rec["samples"].items():
                for track, hashes in tracks.items():
                    for idx, digest in enumerate(hashes):
                        fname = f"{label}-{track}-{idx}.png"
                        src_png = cache_dir / "scene-images" / label / f"{track}-{idx}.png"
                        require(src_png.is_file() and n.pl.file_hash(src_png) == digest, f"missing png {fname}")
                        screens[fname] = src_png
    return log, screens


def summarize(log):
    tags = log["tags"]
    lines = []
    q35_idx = [i for i in range(41) if i % 8 != 0]

    if log["compute"]:
        mats = sorted(log["compute"])
        lines.append(f"=== 1. Vulkan Hardware Readback ({len(mats)}-mat mean, 4096 UV) & 1440p Compute (us) ===")
        lines.append(f"{'arm':<12} | {'LOD0':>6} {'Q35':>6} {'n0P95':>6} | {'L0_us':>6} {'Ramp':>6} {'Split':>6} {'Stripe':>6} {'RandUV':>7} | {'L6_us':>6}")
        lines.append("-" * 93)
        for tag in tags:
            l0s, q35s, n0s = [], [], []
            pats = {k: [] for k in (1, 2, 3, 4, 5)}
            l6s = []
            for m_name in mats:
                rec_m = log["compute"][m_name]["main"]
                h = rec_m["arms"][tag]["historical"]
                mses = h["mse"]
                l0s.append(-10.0 * math.log10(max(mses[0], 1e-12)))
                q35s.append(statistics.mean(-10.0 * math.log10(max(mses[i], 1e-12)) for i in q35_idx))
                n0s.append(h["n0"])
                for pat in pats:
                    ts = [r[3] / 1000.0 for r in rec_m["timings"] if r[1] == pat and r[2] == tag]
                    if ts:
                        pats[pat].append(statistics.median(ts))
                rec_f = log["compute"][m_name]["far"]
                ts6 = [r[3] / 1000.0 for r in rec_f["timings"] if r[1] == 3 and r[2] == tag]
                if ts6:
                    l6s.append(statistics.median(ts6))
            l6_str = f"{statistics.median(l6s):6.2f}" if l6s else "     —"
            lines.append(
                f"{tag:<12} | {statistics.mean(l0s):6.2f} {statistics.mean(q35s):6.3f} {statistics.mean(n0s):5.2f}d | "
                f"{statistics.median(pats[1]):6.2f} {statistics.median(pats[2]):6.2f} "
                f"{statistics.median(pats[3]):6.2f} {statistics.median(pats[4]):6.2f} "
                f"{statistics.median(pats[5]):7.2f} | {l6_str}"
            )

    if log["scenes"] and not log["smoke"]:
        mode_str = "Hardware Anisotropic (AF)" if log["aniso"] else "AF1"
        img = log["scenes"][0]
        w, h = img["size"]
        denom = float(w * h * 3 * (255 ** 2))
        timed_rounds = log["scenes"][1:]
        lines.append("")
        lines.append(f"=== 2. Sponza {mode_str} ({len(log['materials'])} mats): 6-Shot 1440x810 Render RGB8 PSNR (dB) ===")
        hdr = f"{'arm':<12} | {'walk0':>6} {'walk1':>6} {'walk2':>6} {'hold0':>6} {'hold1':>6} {'hold2':>6} | {'6-avg':>6}"
        if timed_rounds:
            hdr += f" | {'walkP50':>7} {'holdP50':>7} | {'dBC7_w':>7} {'dBC7_h':>7}"
        lines.append(hdr)
        lines.append("-" * len(hdr))
        round_p50 = {t: {tr: [] for tr in n.TRACKS} for t in tags}
        for r in timed_rounds:
            for t in tags:
                for tr in n.TRACKS:
                    round_p50[t][tr].append(statistics.median(row[1] for row in r["samples"][t][tr]))
        for tag in tags:
            psnrs = []
            for tr in ("walk", "holdout"):
                for sse in img["sse_rgb8"][tag][tr]:
                    psnrs.append(-10.0 * math.log10(max(sse / denom, 1e-12)))
            row_s = f"{tag:<12} | " + " ".join(f"{v:6.2f}" for v in psnrs) + f" | {statistics.mean(psnrs):6.3f}"
            if timed_rounds:
                w_p50 = statistics.median(round_p50[tag]["walk"])
                h_p50 = statistics.median(round_p50[tag]["holdout"])
                if DIRECT in round_p50:
                    dw = statistics.median(a - b for a, b in zip(round_p50[tag]["walk"], round_p50[DIRECT]["walk"])) * 1000.0
                    dh = statistics.median(a - b for a, b in zip(round_p50[tag]["holdout"], round_p50[DIRECT]["holdout"])) * 1000.0
                    d_str = f"{dw:+6.1f}u {dh:+6.1f}u"
                else:
                    d_str = "      —       —"
                row_s += f" | {w_p50:7.4f} {h_p50:7.4f} | {d_str}"
            lines.append(row_s)
    return "\n".join(lines)


def load_blobs_from_quality(work, smoke=False):
    qdir = work / "quality"
    case_root = work / "full/cases"
    if not (qdir / "manifest.json").is_file() and (work / "smoke_quality/manifest.json").is_file():
        qdir = work / "smoke_quality"
        case_root = work / "smoke/cases"
    manifest = read(qdir / "manifest.json")
    arms = manifest["arms"]
    materials = manifest["materials"][:1] if smoke else manifest["materials"]
    blobs = {}
    for name in materials:
        blobs[name] = {}
        for arm in arms:
            path = case_root / name / arm / "refit.bin"
            require(path.is_file(), f"missing trained refit.bin: {path}")
            blobs[name][arm] = path.read_bytes()
    return blobs, arms


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("smoke", "shots", "bench", "aniso", "summary"))
    ap.add_argument("--work", type=Path, default=PC / "runs/fbr007_diag5")
    ap.add_argument("--assets", type=Path, default=PC / "runs/exp025/assets")
    ap.add_argument("--models28", type=Path, default=Path(r"C:\Users\Link\Dev\ntc-pc\pc\runs\exp028"))
    ap.add_argument("--fbr4", type=Path, default=Path(r"C:\Users\Link\Dev\ntc-fbr004-fast\pc\runs\fbr004-fast"))
    ap.add_argument("--godot", type=Path)
    arg = ap.parse_args()
    arg.work = arg.work.resolve()
    emit = lambda msg: print(msg, flush=True)

    if arg.action == "summary":
        for tag in ("native", "native_shots", "native_aniso"):
            gz = arg.work / "benchmark" / f"{tag}.json.gz"
            if gz.is_file():
                log = json.loads(gzip.decompress(gz.read_bytes()))
                emit(f"\n[{tag}]")
                emit(summarize(log))
        return

    smoke = arg.action == "smoke"
    aniso = arg.action == "aniso"
    shots_only = arg.action == "shots"
    blobs, arms = load_blobs_from_quality(arg.work, smoke=smoke)
    sub = "native_smoke" if smoke else ("native_aniso" if aniso else ("native_shots" if shots_only else "native"))
    log, screens = run_benchmark(
        arg.work / sub, blobs, arms, arg.assets, arg.godot, arg.models28, arg.fbr4,
        smoke=smoke, aniso=aniso, shots_only=shots_only, emit=emit,
    )
    bdir = arg.work / "benchmark"
    bdir.mkdir(parents=True, exist_ok=True)
    if not smoke:
        tag = sub
        atomic(bdir / f"{tag}.json.gz", gzip.compress(json.dumps(log).encode("utf-8"), compresslevel=6))
        sdir = arg.work / f"screens_{tag}"
        sdir.mkdir(parents=True, exist_ok=True)
        for fname, src_png in screens.items():
            atomic(sdir / fname, src_png.read_bytes())
        text = summarize(log)
        atomic(bdir / f"{tag}_summary.txt", text.encode("utf-8"))
        emit("\n" + text)
    else:
        emit("NATIVE SMOKE PASSED (Vulkan readback + spatial shader verified)")


if __name__ == "__main__":
    main()
