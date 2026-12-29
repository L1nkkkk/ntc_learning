"""FBR-003 paired measurements on the 21 pinned Sponza materials.

Each compute call runs the EXP-027 Vulkan queue for one material. Each scene
call launches a new Godot process with a shared glTF and prebound resources.
The GPU queue tests source LOD 0..5. Only the spatial shaders sample the
separate historical RGBA16F tails. The FBR-only full-chain probes are separate.
"""

from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image

import bench002 as bench
import dabc as d
import fbr_gpu
import gpu28
import plan28 as pl
from dabc import L, PC, SHA, require, signature

DIRECT, B, X, FR3 = pl.DIRECT, pl.B, pl.X, pl.D
FR1, BASE, NEW, REPEAT = "FR1", bench.BASE, bench.NEW, "repeat"
FBR = (BASE, NEW)
CONTROLS = (DIRECT, B, X, FR1, FR3)
ARMS = (*CONTROLS, BASE, NEW, REPEAT)
IMAGES = ("reference", *CONTROLS, BASE, NEW)
PATTERNS = tuple(bench.FRAMES)
TRACKS = pl.TRACKS
NAMES = tuple(pl.TARGETS)
ROUNDS = len(ARMS)  # One balanced square per resolution, one process per row.
RD_ROUNDS = 2 * ROUNDS
IMAGE_SIZE = (1440, 810)
MASK_SIZE = (2560, 1440)
SIZES = (IMAGE_SIZE, (1920, 1080), MASK_SIZE, (3840, 2160))
CHANNELS = ("tex_c", "tex_n", "tex_m")
UNIFORM = {DIRECT: 0, B: 336, X: 2432, FR1: 576, FR3: 576, BASE: 336, NEW: 336}
ASSETS_SHA = "91735c4ccc1cf59e473a14b427f4e4bfcbf236999b2b07bcb2219e55ccb31f81"
MODELS_KEY = "997060b99a0efb36"
# Same three frames (0,30,59) as FBR-002 performance/raw.json screens.
IMAGE_CAMERAS = {
    "walk": "8d3b73c0e99e48c8e16d3edba5a79c8d0c950441ee333911551376988df6160a",
    "holdout": "598a659d94ae121f120ff5104be0ef08b9765cf26227c25a91f900880a61af60",
}


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


@lru_cache(maxsize=1)
def _archive():
    raw = (pl.HERE / "data/raw.json").read_bytes().replace(b"\r\n", b"\n")
    require(SHA(raw) == bench.RAW28, "EXP-028 raw archive changed")
    doc = json.loads(raw)
    counts = doc["quality"]["images"]["counts"]
    require(
        len(NAMES) == 21
        and set(counts) == set(doc["materials"]) == set(NAMES)
        and sum(counts.values()) == 88,
        "EXP-028 population",
    )
    for name in NAMES:
        row = doc["materials"][name]
        require(row["slot"] == pl.TARGETS[name], "Sponza index drift " + name)
        if name in bench.TAGS:
            require(row["source"] == d.PLAN["inputs"][name], "FBR-002 source drift " + name)
    return dict(
        materials=doc["materials"],
        counts=counts,
        fr1={n: doc["compute"][n]["arms"][FR1]["packed_sha"] for n in NAMES},
        timing=doc["viewport"]["2560"][0]["cameras"],
        mask=doc["coverage"]["2560"]["cameras"],
    )


def _models(path):
    path = Path(path).resolve()
    for p in (path, path / "models", path / MODELS_KEY / "models", path / "full" / MODELS_KEY / "models"):
        if (p / "weave").is_dir():
            return p
    raise ValueError("Missing EXP-028 models. Supply the models directory under full/" + MODELS_KEY)


def _fr1(fp):
    # The archived FR3 UBO stores bias deltas. Recover absolute biases directly
    # from the deployed FP16 head, never by summing the rounded differences.
    require(len(fp) == 252, "FR-Bias head size")
    v = np.frombuffer(fp, "<f2").astype("<f4")
    return pl.pc_probe.weights(FR1, v[:72], v[72:].reshape(6, 9))


def _controls(root, name, stage=None, images=False):
    """Read existing exports, verify each component, write only the FR1 upload copy."""
    folder = root / name
    old = _archive()["materials"][name]
    common = dict(
        name=name, index=pl.TARGETS[name], resolution=1024, normal_scale=1, roughness=1, metallic=1
    )
    items = {}
    for arm in ("tail", DIRECT, "reference"):
        if arm == "reference" and not images:
            continue
        side = 16 if arm == "tail" else 1024
        suffix = ".bc7" if arm == DIRECT else ".half"
        files, parts = [], []
        for channel in CHANNELS:
            path = folder / arm / (channel + suffix)
            data = path.read_bytes()
            parts.append(data)
            files.append(dict(name=channel, file=path.as_posix(), side=side, sha256=SHA(data)))
        hashes = [x["sha256"] for x in files]
        sizes = [[h, len(v)] for h, v in zip(hashes, parts)]
        if arm == "tail":
            tail, tail_bytes = files, b"".join(parts)
            require(sizes == old["tail_files"] and SHA(tail_bytes) == old["tail"], "tail bytes " + name)
            continue
        if arm == DIRECT:
            z = old["models"][DIRECT]
            require(sizes == z["chains"] and SHA(b"".join(parts)) == z["id"], "direct BC7 " + name)
        else:
            require(hashes == old["reference"], "RGBA16F reference " + name)
        items[arm] = dict(common, images=files)
    for arm in (B, X, FR3):
        spec = pl.m.model_files(folder / arm, "B0" if arm == B else "G2", 1024)
        fp = Path(spec["weights"]).read_bytes()
        blobs = [Path(i["file"]).read_bytes() for i in spec["chains"]]
        raw = b"".join(blobs) + fp
        source = folder / arm / "uniform.f32"
        params = source.read_bytes()
        z = old["models"][arm]
        require(
            [[SHA(b), len(b)] for b in blobs] == z["chains"]
            and SHA(fp) == z["weights"]
            and SHA(raw) == z["id"]
            and SHA(raw + tail_bytes) == z["storage"]["sha"]
            and len(raw) + len(tail_bytes) == pl.BYTES[arm]
            and params == pl.buffer(arm, fp)
            and len(params) == UNIFORM[arm]
            and SHA(params) == z["ubo"],
            "deployment " + name + "/" + arm,
        )
        items[arm] = dict(common, chains=spec["chains"], packed=source.as_posix(), images=tail)
        if arm == FR3:
            buf = _fr1(fp)
            require(SHA(buf) == _archive()["fr1"][name], "FR1 upload " + name)
            if stage is not None:
                dest = stage / name / FR1 / "uniform.f32"
                pl.atomic(dest, buf)
                items[FR1] = dict(items[FR3], packed=dest.as_posix())
    return items


def preflight(models: Path):
    """Check all 21 real EXP-028 controls without modifying their directories."""
    import verify28

    manifest = pl.read(pl.HERE / "data/manifest.json")
    require(
        manifest["raw"] == bench.RAW28
        and pl.digest(manifest["run"])[:16] == MODELS_KEY
        and manifest["run"]["signature"] == verify28.signature(),
        "EXP-028 source or manifest drift",
    )
    root = _models(models)
    for name in NAMES:
        _controls(root, name, images=True)
    return dict(
        archive=bench.RAW28,
        targets=dict(pl.TARGETS),
        surfaces=dict(_archive()["counts"]),
        fr1_ubo=dict(_archive()["fr1"]),
        generation=MODELS_KEY,
        code=manifest["run"]["signature"],
    )


def _fbr(pair):
    require(len(pair) == 2, "expected baseline and selected")
    result = {}
    for arm, blob in zip(FBR, pair):
        require(
            len(blob) == L.chain + 162 and np.isfinite(np.frombuffer(blob[L.chain :], "<f2")).all(),
            "bad FBR-003 deployment",
        )
        result[arm] = SHA(blob)
    return result


def _items(root, stage, name, pair, images=False):
    items = _controls(root, name, stage, images)
    for arm, blob in zip(FBR, pair):
        item = bench.feature_spec(stage / name / arm, name, blob)
        require(
            pl.file_hash(Path(item["chains"][0]["file"])) == SHA(blob[: L.chain])
            and Path(item["packed"]).read_bytes() == bench.pack(blob[L.chain :]),
            "FBR staging mismatch " + name + "/" + arm,
        )
        items[arm] = item
    return items


def _spatial(arm):
    if arm != FR1:
        return bench.spatial(arm)

    # Reuse the complete FR3 spatial path, including physical 5..6 blending,
    # normal handling, source color conversion, glTF factor and tail sampler.
    def decoder(tag):
        return pl.pc_probe.decoder(tag, 1024).replace("1.e-6", "1.0e-6").replace("=.5+.5", "=0.5+0.5")

    src = pl.spatial(FR3, 1024)
    require(src.count(decoder(FR3)) == 1 and "weights[36]" in src, "FR spatial template")
    return src.replace(decoder(FR3), decoder(FR1))


def order(i):
    """Williams design. Each directed predecessor and each position occurs once."""
    require(type(i) is int and 0 <= i < ROUNDS, "invalid replay round")
    return [ARMS[(j + i) % ROUNDS] for j in (0, 1, -1, 2, -2, 3, -3, 4)]


def _actual(label):
    return BASE if label == REPEAT else label


def _telemetry():
    # Sampling outside the paired command queue leaves its GPU timestamps alone.
    # Values are pre/post process snapshots, never per-dispatch counters.
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,temperature.gpu,clocks.gr,clocks.mem,power.draw",
                "--format=csv,noheader,nounits",
            ],
            encoding="utf8",
            errors="replace",
            timeout=10,
            stderr=subprocess.DEVNULL,
        )
        return raw.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return []


def _run(folder, exe, script, cfg, smoke):
    require(smoke or platform.system() == "Windows", "Formal FBR-003 timing requires Windows")
    session = SimpleNamespace(path=folder, exe=fbr_gpu.executable(exe), smoke=smoke)
    before = [] if smoke else _telemetry()
    rec = gpu28.godot(session, folder, script, cfg)
    rec.update(
        system=platform.system(),
        engine=fbr_gpu.ENGINE,
        smoke=smoke,
        archive=bench.RAW28,
        telemetry=dict(before=before, after=[] if smoke else _telemetry()),
    )
    return rec


def _device(rec, smoke):
    require(
        rec["smoke"] is smoke
        and rec["archive"] == bench.RAW28
        and rec["engine"] == fbr_gpu.ENGINE
        and rec["gpu"]
        and rec["method"] == "forward_plus"
        and rec["driver"].lower() == "vulkan"
        and (smoke or (rec["system"] == "Windows" and "5060 ti" in rec["gpu"].lower())),
        "Vulkan process identity",
    )
    require(
        set(rec["telemetry"]) == {"before", "after"}
        and all(
            isinstance(v, list) and all(isinstance(s, str) for s in v) for v in rec["telemetry"].values()
        ),
        "GPU snapshot layout",
    )


def _probes(smoke):
    n = 16 if smoke else 64
    uv = np.vstack((d.m.points(n, 9711), fbr_gpu.inputs(L)[0][256:]))
    ix = np.resize([4, 12, 20, 28, 36, 40, 24, 0], len(uv))
    pts = np.zeros((42, len(uv), 4), "<f4")
    pts[:, :, :2] = uv
    pts[:-1, :, 2] = np.arange(41)[:, None] / 8
    pts[-1, :, 2] = ix / 8
    return uv, ix, pts.reshape(-1, 4)


def _random_uv(width, height):
    return np.random.default_rng(9702).integers(0, 65536, (width * height, 2), dtype="<u2").tobytes()


@lru_cache(maxsize=2)
def _rd_plan(smoke):
    w, h = (192, 104) if smoke else MASK_SIZE
    pts = _probes(smoke)[2]
    rows = [order(i) for i in range(ROUNDS)]
    return dict(
        width=w,
        height=h,
        warm=0 if smoke else 4,
        count=len(pts),
        probes_sha=SHA(pts.tobytes()),
        random_uv_sha=SHA(_random_uv(w, h)),
        patterns=list(PATTERNS),
        orders=rows[:2] if smoke else rows + rows[::-1],
    )


def _ubo(name, arm):
    if arm == DIRECT:
        return ""
    if arm == FR1:
        return _archive()["fr1"][name]
    return _archive()["materials"][name]["models"][arm]["ubo"]


def _check_readback(values, ref, ix):
    require(
        np.isfinite(values).all() and values.min() >= -1.0e-6 and values.max() <= 1.000001,
        "invalid postprocessed RD values",
    )
    normal = np.linalg.norm(2 * values[..., 3:6] - 1, axis=-1)
    mixed = float(abs(values[-1] - values[ix, np.arange(len(ix))]).max())
    err = abs(values[:-1] - ref)

    def summary(x):
        return np.column_stack((x.mean((1, 2)), np.percentile(x, 99, axis=(1, 2)), x.max((1, 2)))).tolist()

    return dict(
        values_sha=SHA(values.tobytes()),
        mixed=mixed,
        normal=[float(normal.min()), float(normal.max())],
        errors=summary(err[:, :-128]),
        wrap=summary(err[:, -128:]),
    )


def compute(folder, exe, models, name, baseline, selected, smoke=False):
    """Same-material 2560x1440 timestamps, including an exact A/A rebind."""
    folder = Path(folder).resolve()
    folder.mkdir(exist_ok=True, parents=True)
    payloads = _fbr((baseline, selected))
    uv, ix, points = _probes(smoke)
    plan = deepcopy(_rd_plan(smoke))
    with TemporaryDirectory(dir=folder, ignore_cleanup_errors=True) as tmp:
        stage = Path(tmp)
        items = _items(_models(models), stage, name, (baseline, selected))
        pts = stage / "points.f32"
        pl.atomic(pts, points.tobytes() + _random_uv(plan["width"], plan["height"]))
        cfg = {k: plan[k] for k in ("count", "width", "height", "warm", "orders")}
        cfg.update(points=pts.as_posix(), patterns=len(PATTERNS), chains={}, arms={})
        for label in ARMS:
            arm = _actual(label)
            arch = FR3 if arm == FR1 else arm
            item = items[arm]
            cfg["chains"][arch] = (
                [dict(f, mips=11) for f in item["images"]] if arm == DIRECT else item["chains"]
            )
            cfg["arms"][label] = dict(
                arch=arch, packed=item.get("packed", ""), shader=bench.kernel(arm, len(points), False)
            )
        rec = _run(folder, exe, PC / "exp027/measure27.gd", cfg, smoke)
        rec.update(name=name, payloads=payloads, **plan)
        # Read the very same BC7 files and original halves on the CPU. A/A and
        # FR1 share their deployed inputs with baseline and FR3 respectively.
        saved = {}
        for label in ARMS:
            arm = _actual(label)
            source = FR3 if arm == FR1 else arm
            meta = rec["arms"][label]
            packed = items[arm].get("packed")
            require(
                meta["spirv"] == SHA((folder / (label + ".spv")).read_bytes())
                and meta["packed_sha"] == (SHA(Path(packed).read_bytes()) if packed else ""),
                "RD SPIR-V or UBO " + label,
            )
            values = np.fromfile(folder / (label + ".f32"), "<f4").reshape(42, len(uv), 9)
            raw = bench.reference(source, items[source], uv)
            ref = d.m.post(d.c.interpolate(raw, np.arange(41) / 8))
            meta.update(_check_readback(values, ref, ix))
            if label in (FR1, FR3):
                saved[label] = values
        rec["fr1_vs_fr3"] = float(abs(saved[FR1] - saved[FR3]).max())
        verify_compute(rec, smoke)
    return rec


def verify_compute(result, smoke=False):
    r = result
    _device(r, smoke)
    name = r["name"]
    plan = _rd_plan(smoke)
    require(
        name in NAMES
        and all(r[k] == v for k, v in plan.items())
        and not r["skipped"]
        and set(r["arms"]) == set(ARMS),
        "RD schedule or arms",
    )
    require(
        set(r["payloads"]) == set(FBR) and all(map(_hash, r["payloads"].values())), "FBR payload hashes"
    )
    expected = [
        [i, j, a] for i, row in enumerate(plan["orders"]) for j in range(1, len(PATTERNS) + 1) for a in row
    ]
    require(
        [t[:3] for t in r["timings"]] == expected
        and all(len(t) == 4 and type(t[3]) is int and t[3] > 0 for t in r["timings"]),
        "Vulkan timestamp sequence",
    )
    for label in ARMS:
        arm, z = _actual(label), r["arms"][label]
        require(
            z["shader_sha"] == SHA(bench.kernel(arm, plan["count"], False).encode())
            and _hash(z["spirv"])
            and _hash(z["values_sha"])
            and z["uniform_bytes"] == UNIFORM[arm]
            and (_hash(z["packed_sha"]) if arm in FBR else z["packed_sha"] == _ubo(name, arm)),
            "RD shader or packed coefficients " + label,
        )
        lo, hi = z["normal"]
        require(0.999 < lo <= hi < 1.001 and 0 <= z["mixed"] < 1.0e-4, "RD normal or mixed lanes")
        for tag in ("errors", "wrap"):
            a = np.asarray(z[tag])
            require(
                a.shape == (41, 3)
                and np.isfinite(a).all()
                and a.min() >= 0
                and a[:, 0].max() <= 0.005
                and a[:, 1].max() <= 0.025
                and np.all(a[:, :2] <= a[:, 2:] + 1.0e-12),
                "RD CPU parity " + label + "/" + tag,
            )
    require(r["arms"][BASE] == r["arms"][REPEAT] and 0 <= r["fr1_vs_fr3"] <= 1.0e-4, "RD A/A or FR parity")


def _scene_plan(width, height, step, smoke):
    require(step in ("images", "mask") or type(step) is int, "invalid scene task")
    timed = type(step) is int
    allowed = SIZES if timed else (MASK_SIZE,) if step == "mask" else (IMAGE_SIZE,)
    require((width, height) in allowed or (smoke and width > 0 and height > 0), "scene resolution")
    seq = order(step) if timed else ["mask"] if step == "mask" else list(IMAGES)
    count = 3 if smoke or step == "images" else 180 if timed else 60
    warm = 6 if smoke else 60 if timed else 12
    views = pl.recipe(False)["views"]
    paths, fov = {}, {}
    for track in TRACKS:
        frames = views[track]
        ids = [0, 30, 59] if step == "images" else [i % len(frames) for i in range(count)]
        paths[track] = [[frames[i][0], frames[i][1], [0, 1, 0]] for i in ids]
        fov[track] = frames[0][2]
    return (
        dict(
            step=step,
            size=[width, height],
            order=seq,
            count=count,
            warm=warm,
            view_sha=signature([paths, fov]),
        ),
        paths,
        fov,
    )


def _assets(path):
    manifest = (PC / "exp025/assets.json").read_bytes().replace(b"\r\n", b"\n")
    require(SHA(manifest) == ASSETS_SHA, "Sponza asset manifest")
    for rel, size, expected in json.loads(manifest):
        file = path / rel
        require(
            file.stat().st_size == size and pl.file_hash(file) == expected,
            "missing or changed Sponza asset " + rel,
        )
    return (path / "Sponza.gltf").as_posix()


def _mask(raw, width, height, count):
    """Decode at most 96 scanlines at a time. The 120-frame pass is ~1.24 GiB."""
    require(raw.stat().st_size == count * width * height * 3, "mask length")
    frames = []
    with raw.open("rb") as stream:
        for _ in range(count):
            totals = np.zeros(len(NAMES) * 7, "i8")
            for y in range(0, height, 96):
                n = min(96, height - y)
                rgb = np.fromfile(stream, "u1", count=n * width * 3).reshape(n, width, 3)
                ids = gpu28.decode(rgb, len(NAMES))
                totals += np.bincount(ids[ids >= 0], minlength=totals.size)
            frames.append(totals.reshape(len(NAMES), 7).tolist())
    return frames


def _screens(folder, label, track, size, count):
    width, height = size
    hashes, sse = [], []
    frame_bytes = width * height * 3
    files = [folder / a / (track + ".rgb") for a in (label, "reference")]
    require(all(p.stat().st_size == frame_bytes * count for p in files), "RGB byte count")
    with files[0].open("rb") as stream, files[1].open("rb") as ref:
        for i in range(count):
            frame = np.fromfile(stream, "u1", count=frame_bytes).reshape(height, width, 3)
            truth = np.fromfile(ref, "u1", count=frame_bytes).reshape(frame.shape)
            require(frame.std() > 4, "blank Sponza frame")
            sse.append(int(np.square(frame.astype("i4") - truth).sum(dtype="i8")))
            dst = folder / label / f"{track}-{i}.png"
            Image.fromarray(frame).save(dst, compress_level=2)
            with Image.open(dst) as image:
                require(np.array_equal(image, frame), "PNG roundtrip")
            hashes.append(pl.file_hash(dst))
    return hashes, sse


def _check_bound(name, arm, rec):
    require(
        rec["index"] == pl.TARGETS[name] and rec["surfaces"] == _archive()["counts"][name],
        "glTF binding " + name,
    )
    if arm == "mask":
        return
    # Godot 4.7.2 data formats BC7_UNORM_BLOCK=144 and RGBA16F=96. The
    # spatial direct-BC7 color sampler uses a source_color view of that image.
    atlas = [1024, 1024, 11, 144]
    if arm in (DIRECT, "reference"):
        spec = atlas if arm == DIRECT else [1024, 1024, 11, 96]
        expected = dict.fromkeys(CHANNELS, spec)
    else:
        expected = {"atlas": atlas}
        if arm not in FBR:
            expected.update(dict.fromkeys(CHANNELS, [16, 16, 5, 96]))
        if arm == B:
            expected["coarse"] = [512, 512, 10, 144]
        require(
            rec["uniform_bytes"] == UNIFORM[arm]
            and (_hash(rec["packed_sha"]) if arm in FBR else rec["packed_sha"] == _ubo(name, arm)),
            "scene packed coefficients " + name + "/" + arm,
        )
    require(rec["bound"] == expected, "scene texture descriptors " + name + "/" + arm)


def scene(folder, exe, models, assets, pairs, width, height, step, smoke=False):
    """One full-coverage replay. Keep the image pass separate from timed frames."""
    plan, paths, fov = _scene_plan(width, height, step, smoke)
    folder = Path(folder).resolve()
    folder.mkdir(exist_ok=True, parents=True)
    require(set(pairs) == set(NAMES), "FBR-003 needs one deployment pair for each of the 21 materials")
    payloads = {n: _fbr(pairs[n]) for n in NAMES}
    initial = _actual(plan["order"][0])
    timed = type(step) is int
    with TemporaryDirectory(dir=folder, ignore_cleanup_errors=True) as tmp:
        if step == "mask":
            items = {n: {"mask": dict(name=n, index=pl.TARGETS[n], resolution=1024)} for n in NAMES}
        else:
            root = _models(models)
            items = {n: _items(root, Path(tmp), n, pairs[n], step == "images") for n in NAMES}
        bank, jobs = {}, []
        for label in plan["order"]:
            a = _actual(label)
            if a not in bank:
                bank[a] = dict(
                    items=[items[n][a] for n in NAMES], shader=_spatial(a), bytes=UNIFORM.get(a, 0)
                )
            jobs.append(dict(label=label, arm=a, prefix=len(NAMES)))
            if not timed:
                (folder / label).mkdir(exist_ok=True)
        cfg = dict(
            bank=bank,
            jobs=jobs,
            mode=initial,
            arm=initial,
            materials=bank[initial]["items"],
            shader=bank[initial]["shader"],
            gltf=_assets(Path(assets).resolve()),
            timing=timed,
            warm=plan["warm"],
            width=width,
            height=height,
            paths=paths,
            fov=fov,
        )
        info = _run(folder, exe, PC / "fbr002/perf002.gd", cfg, smoke)
        require(set(info["runs"]) == set(plan["order"]) and info["size"] == plan["size"], "scene outputs")
        result = dict(
            info,
            **plan,
            cameras={},
            samples={},
            payloads=payloads,
            assets=ASSETS_SHA,
            changed={},
            **({"sse_rgb8": {}} if step == "images" else {}),
        )
        for label, run in result.pop("runs").items():
            result["changed"][label] = run["changed"]
            result["samples"][label] = samples = {}
            if step == "images":
                result["sse_rgb8"][label] = {}
            require(set(run["tracks"]) == set(TRACKS), "missing camera path")
            for k in TRACKS:
                t = run["tracks"][k]
                h = signature(t["views"])
                require(
                    result["cameras"].setdefault(k, h) == h
                    and t["effective_count"] == len(t["views"]) == plan["count"],
                    "effective camera mismatch",
                )
                if timed:
                    samples[k] = t["times"]
                elif step == "mask":
                    samples[k] = _mask(folder / label / (k + ".rgb"), width, height, plan["count"])
                else:
                    samples[k], result["sse_rgb8"][label][k] = _screens(
                        folder, label, k, plan["size"], plan["count"]
                    )
        for a, row in info["bindings"].items():
            for spec in bank[a]["items"]:
                if "packed" in spec:
                    got = row["materials"][spec["name"]]["packed_sha"]
                    require(got == pl.file_hash(Path(spec["packed"])), "actual scene upload " + a)
        verify_scene(result, width, height, step, smoke)
    if not timed:
        # Only the files produced by this invocation. PNGs and hashes survive.
        for label in plan["order"]:
            for k in TRACKS:
                path = folder / label / (k + ".rgb")
                try:
                    path.unlink()
                except PermissionError:
                    # An external Windows scanner may briefly hold the verified capture.
                    pl.progress("Retained read-only capture " + str(path))
    return result


def verify_scene(result, width, height, step, smoke=False):
    r = result
    _device(r, smoke)
    plan = _scene_plan(width, height, step, smoke)[0]
    seq, count = plan["order"], plan["count"]
    require(
        all(r[k] == v for k, v in plan.items())
        and r["assets"] == ASSETS_SHA
        and r["surfaces"] == 103
        and not r["taa"]
        and r["scale"] == 1
        and r["camera_lock"] == {"tree": False, "camera": False}
        and not r["fps_limit"]
        and not r["vsync"],
        "Godot scene protocol",
    )
    cameras = IMAGE_CAMERAS if step == "images" else _archive()["mask" if step == "mask" else "timing"]
    require(
        set(r["cameras"]) == set(TRACKS)
        and all(map(_hash, r["cameras"].values()))
        and (smoke or r["cameras"] == cameras),
        "historical camera mismatch",
    )
    require(
        set(r["payloads"]) == set(NAMES)
        and all(set(p) == set(FBR) and all(map(_hash, p.values())) for p in r["payloads"].values()),
        "missing scene deployment pair",
    )
    require(
        r["changed"] == dict.fromkeys(seq, 88)
        and set(r["bindings"]) == set(map(_actual, seq))
        and set(r["samples"]) == set(seq),
        "partial scene or missing arms",
    )
    require(
        len(r["memory"]) == len(seq) * len(TRACKS)
        and all(
            set(x) == {"texture_bytes", "buffer_bytes", "video_bytes", "engine_peak"}
            and all(np.isfinite(v) and v >= 0 for v in x.values())
            for x in r["memory"]
        ),
        "memory counters",
    )
    for a, row in r["bindings"].items():
        require(
            row["shader"] == SHA(_spatial(a).encode()) and set(row["materials"]) == set(NAMES),
            "spatial shader or material count " + a,
        )
        for name, rec in row["materials"].items():
            _check_bound(name, a, rec)
    if step == "images":
        require(set(r["sse_rgb8"]) == set(seq), "missing RGB error records")
    for label, records in r["samples"].items():
        require(set(records) == set(TRACKS), "missing scene track")
        for k, values in records.items():
            a = np.asarray(values)
            if step == "mask":
                require(
                    a.shape == (count, len(NAMES), 7)
                    and a.dtype.kind in "iu"
                    and a.min() >= 0
                    and np.all(a.sum((1, 2)) <= width * height)
                    and np.all(a[:, :, :6].sum((1, 2)) > 0),
                    "invalid material and LOD mask",
                )
            elif step == "images":
                z = np.asarray(r["sse_rgb8"][label][k])
                require(
                    len(values) == len(set(values)) == count
                    and all(map(_hash, values))
                    and z.shape == (count,)
                    and z.dtype.kind in "iu"
                    and z.min() >= 0
                    and z.max() <= width * height * 3 * 255**2
                    and (z.max() == 0 if label == "reference" else z.min() > 0),
                    "RGB samples " + label,
                )
            else:
                require(
                    a.shape == (count, 3)
                    and np.isfinite(a).all()
                    and (a >= 0).all()
                    and (a[:, 1] > 0).all(),
                    "viewport timings " + label,
                )


def verify_pairing(computes, scenes, pairs=None, smoke=False):
    """Cross-check all process receipts. Optional actual bytes bind the external selection lock."""
    require(set(computes) == set(NAMES), "missing 21-way RD comparison")
    payloads = {}
    gpu = computes[NAMES[0]]["gpu"]
    for name in NAMES:
        rd = computes[name]
        verify_compute(rd, smoke)
        require(rd["name"] == name and rd["gpu"] == gpu, "RD device or material drift")
        payloads[name] = rd["payloads"]
        if pairs is not None:
            require(payloads[name] == _fbr(pairs[name]), "wrong selected deployment " + name)
            for arm, blob in zip(FBR, pairs[name]):
                require(
                    rd["arms"][arm]["packed_sha"] == SHA(bench.pack(blob[L.chain :])),
                    "RD UBO differs from sealed FP16 head " + name + "/" + arm,
                )
    seen = set()
    for rec in scenes:
        width, height = rec["size"]
        step = rec["step"]
        verify_scene(rec, width, height, step, smoke)
        key = (width, height, step)
        require(
            key not in seen and rec["gpu"] == gpu and rec["payloads"] == payloads,
            "repeated or unpaired scene",
        )
        seen.add(key)
        if step != "mask":
            for arm in (*FBR, B, X, FR1, FR3):
                for name, value in rec["bindings"][arm]["materials"].items():
                    require(
                        value["packed_sha"] == computes[name]["arms"][arm]["packed_sha"],
                        "compute vs scene UBO " + name + "/" + arm,
                    )
    if not smoke:
        expected = {(*size, i) for size in SIZES for i in range(ROUNDS)}
        require(
            seen == expected | {(*IMAGE_SIZE, "images"), (*MASK_SIZE, "mask")}, "incomplete paired replays"
        )
