"""FBR-006 native Godot 4.7.2 Vulkan benchmarks, hardware readback verification, and AF Sponza replay.

Reuses the exact FBR-005 Godot queues (measure27.gd, perf002.gd), camera paths, historical controls
(direct 3xBC7, B0, fixed F6), and Williams balanced round orders, while supporting all 1-fetch
FBR-006 arms (pure, pure_quad, pure_res4, pure_lod) and an optional hardware anisotropic pass.
"""

import argparse
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory

from common6 import (
    ARMS as ALL_ARMS, HERE, L, PC, SHA, UBO_BYTES, atomic, eval_at_lods_np,
    m, np, p, pack_ubo, put, read, require, signature, unpack6,
)
import fbr_history
import native3 as n
import native5 as n5

DUP = "repeat"
FIXED = "f6"
DIRECT, B0, REF = n.DIRECT, n.B, "reference"
RD_QUEUE = PC / "exp027/measure27.gd"
SCENE_QUEUE = PC / "fbr002/perf002.gd"

UBO = {
    **UBO_BYTES,
    FIXED: 336,
    B0: n.UNIFORM[B0],
    DIRECT: 0,
    REF: 0,
}


def actual(tag):
    return "pure" if tag == DUP else tag


def decoder(arm, raw=False, aniso=False):
    require(arm in ALL_ARMS, f"unknown FBR-006 arm: {arm}")
    fetch = "texture(atlas,p)" if aniso else "textureLod(atlas,p,l)"
    if arm == "pure":
        body = f"""
    vec4 z=({fetch}-0.5)*(255.0/256.0);
    for(int j=0;j<9;j++){{
        y[j]=dot(weights[j],z)+weights[9+j/4][j%4];
    }}
"""
    elif arm == "pure_quad":
        body = f"""
    vec4 z=({fetch}-0.5)*(255.0/256.0);
    vec4 z2=z*z;
    for(int j=0;j<9;j++){{
        y[j]=dot(weights[j],z)+dot(weights[9+j],z2)+weights[18+j/4][j%4];
    }}
"""
    elif arm == "pure_res4":
        body = f"""
    vec4 z=({fetch}-0.5)*(255.0/256.0);
    vec4 h=max(vec4(dot(weights[18],z),dot(weights[19],z),dot(weights[20],z),dot(weights[21],z))+weights[22],vec4(0.0));
    for(int j=0;j<9;j++){{
        y[j]=dot(weights[j],z)+dot(weights[9+j],h)+weights[23+j/4][j%4];
    }}
"""
    else:
        body = f"""
    vec4 z=({fetch}-0.5)*(255.0/256.0);
    float t=clamp(l*(1.0/6.0),0.0,1.0);
    for(int j=0;j<9;j++){{
        float y0=dot(weights[j],z)+weights[9+j/4][j%4];
        float y1=dot(weights[12+j],z)+weights[21+j/4][j%4];
        y[j]=mix(y0,y1,t);
    }}
"""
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
""" + body + tail


def shader(arm, count=None, far=False, raw=False, aniso=False):
    require(not (aniso and count is not None), "aniso is spatial-shader only")
    template = n.NEW if arm in (*ALL_ARMS, FIXED) else arm
    src = n.bench.spatial(template) if count is None else n.bench.kernel(template, count, far)
    if arm in ALL_ARMS:
        require(src.count(n.bench.CORE) == src.count("weights[21]") == 1, "template drift")
        src = src.replace("weights[21]", f"weights[{UBO[arm] // 16}]").replace(
            n.bench.CORE, decoder(arm, raw, aniso)
        )
        if aniso:
            src = src.replace(
                "uniform sampler2D atlas : filter_linear_mipmap, repeat_enable;",
                "uniform sampler2D atlas : filter_linear_mipmap_anisotropic, repeat_enable;",
            )
        return src
    require(not raw, "raw kernel only for FBR-006 arms")
    if aniso and arm in (DIRECT, REF):
        src = src.replace("filter_linear_mipmap, repeat_enable;", "filter_linear_mipmap_anisotropic, repeat_enable;")
        src = src.replace("textureLod(tex_c,p,l)", "texture(tex_c,p)")
        src = src.replace("textureLod(tex_n,p,l)", "texture(tex_n,p)")
        src = src.replace("textureLod(tex_m,p,l)", "texture(tex_m,p)")
    return src


def staged(folder, name, arm, blob):
    atomic(folder / "atlas.bc7", blob[: L.chain])
    if arm == FIXED:
        atomic(folder / "weights.fp16", blob[L.chain :])
        ubo = n5.pack(blob, FIXED)
    else:
        ubo = pack_ubo(blob, arm)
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
    bank, rebuilt = {}, {}
    for name, row in blobs.items():
        dest = folder / name
        items = {}
        if not smoke:
            items, rebuilt[name] = n5._old(name, root / name if root else None, dest, assets)
            if not include_controls:
                items.pop(B0, None)
            if fixed:
                items[FIXED] = staged(dest / FIXED, name, FIXED, fixed[name].read_bytes())
        for tag in arms:
            items[tag] = staged(dest / tag, name, tag, row[tag])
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
    return bank, dict(rebuilt=rebuilt, skipped=skipped)


def _tags(arms, controls, smoke, include_controls=True):
    if smoke:
        return [*arms, DUP] if "pure" in arms else list(arms)
    if not include_controls:
        return [DIRECT, *arms]
    skip = controls["skipped"]
    base = [a for a in (DIRECT, B0, FIXED) if a not in skip]
    return base + list(arms) + ([DUP] if "pure" in arms else [])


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
            arm = actual(label)
            item = items[arm]
            cfg["chains"][arm] = (
                [dict(f, mips=11) for f in item["images"]] if arm == DIRECT else item["chains"]
            )
            cfg["arms"][label] = dict(
                arch=arm, packed=item.get("packed", ""), shader=shader(arm, len(pts), far)
            )
            if far and label in arms:
                cfg["arms"][label + "_raw"] = dict(
                    cfg["arms"][label], shader=shader(arm, len(pts), far, raw=True)
                )
        rec = n._run(folder, godot, RD_QUEUE, cfg, smoke)
    rec.update(**plan, random_uv_sha=SHA(rand))
    refs = {}
    score = None if far or smoke else n5._historical(name, assets, uv[:-128])
    for label, spec in cfg["arms"].items():
        arm = spec["arch"]
        meta = rec["arms"][label]
        fp = SHA(Path(spec["packed"]).read_bytes()) if spec["packed"] else ""
        require(meta["spirv"] == n.pl.file_hash(folder / (label + ".spv")) and meta["packed_sha"] == fp,
                "compute upload " + label)
        if arm not in refs:
            if arm in ALL_ARMS:
                # True hardware order: feature-space trilinear interpolation BEFORE decode!
                refs[arm] = eval_at_lods_np(*unpack6(row[arm], arm), uv, arm, lods)
            elif arm == FIXED:
                refs[arm] = n5.c.interpolate(n.bench.reference(n.NEW, items[arm], uv), lods)
            else:
                refs[arm] = n5.c.interpolate(n.bench.reference(arm, items[arm], uv), lods)
        values = np.fromfile(folder / (label + ".f32"), "<f4").reshape(len(lods) + 1, len(uv), 9)
        if label.endswith("_raw"):
            meta.update(n5._raw_errors(values, refs[arm], mix))
        else:
            meta.update(n._check_readback(values, m.post(refs[arm]), mix))
            if score is not None:
                meta["historical"] = score(values)
    return rec


def verify_rd(rec, tags, arms, name, far, smoke):
    n._device(rec, smoke)
    plan = _plan(tags, far, smoke)
    seq = plan["orders"]
    labels = set(seq[0])
    if far:
        labels.update(a + "_raw" for a in arms)
    require(
        not rec["skipped"]
        and set(rec["arms"]) == labels
        and all(rec[k] == v for k, v in plan.items())
        and rec["random_uv_sha"] == n5._noise(smoke),
        "compute probes changed",
    )
    expected = [
        [i, j, arm]
        for i, row in enumerate(seq)
        for j in range(1, len(plan["patterns"]) + 1)
        for arm in row
    ]
    require(
        [r[:3] for r in rec["timings"]] == expected
        and all(len(r) == 4 and type(r[3]) is int and r[3] > 0 for r in rec["timings"]),
        "invalid GPU timestamps",
    )
    for label, meta in rec["arms"].items():
        is_raw = label.endswith("_raw")
        arm = actual(label.removesuffix("_raw"))
        require(
            meta["shader_sha"] == SHA(shader(arm, plan["count"], far, is_raw).encode())
            and n._hash(meta["spirv"])
            and n._hash(meta["values_sha"])
            and meta["uniform_bytes"] == UBO[arm]
            and 0 <= meta["mixed"] < 1e-4,
            "shader/UBO/mixed mismatch " + label,
        )
        if not is_raw:
            lo, hi = meta["normal"]
            require(0.999 < lo <= hi < 1.001, "GPU normal length")
        for key in ("errors", "wrap"):
            a = np.asarray(meta[key])
            require(
                a.shape == (len(plan["levels"]), 3)
                and np.isfinite(a).all()
                and a.min() >= 0
                and a[:, 0].max() <= 0.005
                and a[:, 1].max() <= 0.025
                and np.all(a[:, :2] <= a[:, 2:] + 1e-12),
                f"readback error {label} {key} max_mae={a[:,0].max():.6f} max_p99={a[:,1].max():.6f}",
            )
    if DUP in labels:
        require(rec["arms"]["pure"] == rec["arms"][DUP], "A/A divergence")


def _scene_plan(tags, step, smoke=False):
    if smoke:
        plan, paths, fov = n._scene_plan(256, 144, 0, True)
        return dict(plan, order=list(tags)), paths, fov
    screenshot = step == "images"
    w, h = n.IMAGE_SIZE if screenshot else n.MASK_SIZE
    plan, paths, fov = n._scene_plan(w, h, "images" if screenshot else 0, False)
    seq = [REF, *[t for t in tags if t != DUP]] if screenshot else n5.orders(tags)[step]
    return dict(plan, order=seq, step=step), paths, fov


def _scene(folder, godot, bank, gltf, tags, step, smoke=False, aniso=False):
    plan, paths, fov = _scene_plan(tags, step, smoke)
    names = ("floor",) if smoke else n.NAMES
    timed = step != "images"
    folder.mkdir(parents=True, exist_ok=True)
    specs, jobs = {}, []
    for label in plan["order"]:
        arm = actual(label)
        specs[arm] = dict(items=[bank[k][arm] for k in names], shader=shader(arm, aniso=aniso), bytes=UBO[arm])
        jobs.append(dict(label=label, arm=arm, prefix=len(names)))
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
    r.update(**plan, cameras={}, samples={}, changed={}, aniso=bool(aniso))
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
    folder, blobs, arms, assets, godot, models28, fbr4, smoke=False, aniso=False, emit=print
):
    names = ("floor",) if smoke else n.NAMES
    require(set(blobs) == set(names) and all(set(x) == set(arms) for x in blobs.values()), "model set mismatch")
    payloads = {k: {a: SHA(v) for a, v in row.items()} for k, row in blobs.items()}
    folder, assets = Path(folder).resolve(), Path(assets).resolve()
    godot = n.fbr_gpu.executable(godot)
    gltf = n._assets(assets)
    folder.mkdir(exist_ok=True, parents=True)
    include_controls = not aniso
    with TemporaryDirectory(dir=folder, ignore_cleanup_errors=True) as temp:
        bank, controls = prepare(
            Path(temp), blobs, arms, assets, models28, fbr4, smoke, emit, include_controls=include_controls
        )
        tags = _tags(arms, controls, smoke, include_controls=include_controls)
        log = dict(
            smoke=bool(smoke),
            aniso=bool(aniso),
            arms=list(arms),
            tags=tags,
            payloads=payloads,
            controls=controls,
            assets=n.ASSETS_SHA,
            compute={},
            scenes=[],
        )
        identity = signature([log, p.normhash(Path(__file__)), p.normhash(HERE / "common6.py")])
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
                        verify_rd(z, tags, arms, name, far, smoke)
                        return z

                    rec = pair[key] = cached(f"{key}-{name}", probe)
                    verify_rd(rec, tags, arms, name, far, smoke)

        steps = [0] if smoke else ["images", *range(len(n5.orders(tags)))]
        for step in steps:
            mode_tag = "AF8" if aniso else "AF1"
            emit(f"Sponza {mode_tag} step={step} ({len(names)} materials, {len(tags)} arms)")
            r = cached(
                f"scene-{step}",
                lambda: _scene(cache_dir / f"scene-{step}", godot, bank, gltf, tags, step, smoke, aniso),
            )
            log["scenes"].append(r)

        screens = {}
        if not smoke:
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
    """Format Compute Ramp, Historical Vulkan Q35/L0/n0, 1440p Viewport P50, and 6-shot Render PSNR."""
    tags = log["tags"]
    lines = []
    q35_idx = [i for i in range(41) if i % 8 != 0]

    if log["compute"]:
        lines.append("=== 1. Vulkan Hardware Readback (21-mat mean, EXP-028 4096 UV) & 1440p Compute (us) ===")
        lines.append(f"{'arm':<11} | {'LOD0':>6} {'Q35':>6} {'n0P95':>6} | {'L0_us':>6} {'Ramp':>6} {'Split':>6} {'Stripe':>6} {'RandUV':>7} | {'L6_us':>6}")
        lines.append("-" * 92)
        mats = sorted(log["compute"])
        for tag in tags:
            if tag == DUP:
                continue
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
                f"{tag:<11} | {statistics.mean(l0s):6.2f} {statistics.mean(q35s):6.3f} {statistics.mean(n0s):5.2f}d | "
                f"{statistics.median(pats[1]):6.2f} {statistics.median(pats[2]):6.2f} "
                f"{statistics.median(pats[3]):6.2f} {statistics.median(pats[4]):6.2f} "
                f"{statistics.median(pats[5]):7.2f} | {l6_str}"
            )

    if log["scenes"] and not log["smoke"]:
        mode_str = "Hardware Anisotropic (AF)" if log["aniso"] else "AF1"
        img = log["scenes"][0]
        w, h = img["size"]
        denom = float(w * h * 3 * (255 ** 2))
        lines.append("")
        lines.append(f"=== 2. Sponza {mode_str}: 6-Shot 1440x810 Render RGB8 PSNR (dB) & 1440p Viewport GPU P50 (ms) ===")
        lines.append(f"{'arm':<11} | {'walk0':>6} {'walk1':>6} {'walk2':>6} {'hold0':>6} {'hold1':>6} {'hold2':>6} | {'6-avg':>6} | {'walkP50':>7} {'holdP50':>7} | {'dBC7_w':>7} {'dBC7_h':>7}")
        lines.append("-" * 108)
        timed_rounds = log["scenes"][1:]
        # Per-round P50 per arm & track
        round_p50 = {t: {tr: [] for tr in n.TRACKS} for t in tags}
        for r in timed_rounds:
            for t in tags:
                for tr in n.TRACKS:
                    gpu_ms = [row[1] for row in r["samples"][t][tr]]
                    round_p50[t][tr].append(statistics.median(gpu_ms))
        for tag in tags:
            if tag == DUP:
                continue
            psnrs = []
            for tr in ("walk", "holdout"):
                for sse in img["sse_rgb8"][tag][tr]:
                    psnrs.append(-10.0 * math.log10(max(sse / denom, 1e-12)))
            w_p50 = statistics.median(round_p50[tag]["walk"])
            h_p50 = statistics.median(round_p50[tag]["holdout"])
            if DIRECT in round_p50:
                dw = statistics.median(a - b for a, b in zip(round_p50[tag]["walk"], round_p50[DIRECT]["walk"])) * 1000.0
                dh = statistics.median(a - b for a, b in zip(round_p50[tag]["holdout"], round_p50[DIRECT]["holdout"])) * 1000.0
                d_str = f"{dw:+6.1f}u {dh:+6.1f}u"
            else:
                d_str = "      —       —"
            lines.append(
                f"{tag:<11} | " + " ".join(f"{v:6.2f}" for v in psnrs)
                + f" | {statistics.mean(psnrs):6.3f} | {w_p50:7.4f} {h_p50:7.4f} | {d_str}"
            )
    return "\n".join(lines)


def load_blobs_from_quality(work, smoke=False):
    qdir = work / "quality"
    manifest = read(qdir / "manifest.json")
    arms = manifest["protocol"]["arms"]
    materials = ["floor"] if smoke else manifest["protocol"]["materials"]
    blobs = {}
    for name in materials:
        blobs[name] = {}
        for arm in arms:
            path = work / "full/cases" / name / arm / "refit.bin"
            require(path.is_file(), f"missing trained refit.bin: {path}")
            blobs[name][arm] = path.read_bytes()
    return blobs, arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "bench", "aniso", "summary"))
    parser.add_argument("--work", type=Path, default=PC / "runs/fbr006_full21")
    parser.add_argument("--assets", type=Path, default=PC / "runs/exp025/assets")
    parser.add_argument("--models28", type=Path, default=Path(r"C:\Users\Link\Dev\ntc-pc\pc\runs\exp028"))
    parser.add_argument("--fbr4", type=Path, default=Path(r"C:\Users\Link\Dev\ntc-fbr004-fast\pc\runs\fbr004-fast"))
    parser.add_argument("--godot", type=Path)
    arg = parser.parse_args()
    arg.work = arg.work.resolve()
    emit = lambda msg: print(msg, flush=True)

    if arg.action == "summary":
        for tag in ("native", "native_aniso"):
            gz = arg.work / "benchmark" / f"{tag}.json.gz"
            if gz.is_file():
                log = json.loads(gzip.decompress(gz.read_bytes()))
                emit(f"\n[{tag}]")
                emit(summarize(log))
        return

    smoke = arg.action == "smoke"
    aniso = arg.action == "aniso"
    blobs, arms = load_blobs_from_quality(arg.work, smoke=smoke)
    sub = "native_smoke" if smoke else ("native_aniso" if aniso else "native")
    log, screens = run_benchmark(
        arg.work / sub, blobs, arms, arg.assets, arg.godot, arg.models28, arg.fbr4,
        smoke=smoke, aniso=aniso, emit=emit,
    )
    bdir = arg.work / "benchmark"
    bdir.mkdir(parents=True, exist_ok=True)
    if not smoke:
        tag = "native_aniso" if aniso else "native"
        atomic(bdir / f"{tag}.json.gz", gzip.compress(json.dumps(log).encode("utf-8"), compresslevel=6))
        sdir = arg.work / ("screens_aniso" if aniso else "screens")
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
