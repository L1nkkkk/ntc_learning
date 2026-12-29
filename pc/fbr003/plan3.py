"""The formal population and all lengths live here. There is no small formal profile."""

import os
import sys
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
HERE = Path(__file__).resolve().parent
PC = HERE.parent
sys.path[:0] = [str(PC / x) for x in ("fbr002", "fbr001", "exp028")]
import dabc as d
from dabc import np, m, c, L, SHA, signature, read, require
import run_fbr002 as prev
import fbr_fit as fit
import fbr_gpu as gpu
import plan28 as p
import analysis002 as metrics
from fbr_fit import put, atomic
import torch
from functools import lru_cache
import importlib.metadata as md

BASE_COMMIT = "49660bc47ee6501db915b8392768134e7d8e9c98"
TARGETS = dict(p.TARGETS)
DEV = tuple(TARGETS)[:4]
NEW = tuple(TARGETS)[4:]
SEEDS = (1701, 1702, 1703)
CASES = tuple(f"{name}-{s}" for name in TARGETS for s in SEEDS)
REUSE = tuple(f"{n}-{s}" for n in DEV for s in SEEDS[:2])
STEPS = (2048, 4096, 9000)
BUDGET = {2048: 1024, 4096: 2048, 9000: 4904}
POOLS = {
    "diagnostic": (128, 33100),
    "val": (128, 33101),
    "holdA": (128, 33102),
    "holdB": (128, 33103),
    "refit": (256, 33104),
    "tail": (16, 33105),
}
MAIN = (
    "fast",
    "three",
    "five",
    "five_n2",
    "five_safe",
    "nine",
    "nine_n2",
    "nine_safe",
    "guard",
    "index12",
    "index_all",
    "ridge",
    "refit",
    "index_refit",
    "tail_open",
    "tail_lock",
    "tail_safe",
    "joint",
    "joint_refit",
    "qat",
    "qat_refit",
    "qat_cover",
    "qat_cover_refit",
)
# Index refinement and all WR-only refits use five_safe as a common parent.
ELIGIBLE = (
    "five",
    "five_n2",
    "five_safe",
    "nine",
    "nine_n2",
    "nine_safe",
    "guard",
    "index12",
    "index_all",
    "ridge",
    "refit",
    "index_refit",
    "joint",
    "joint_refit",
    "qat",
    "qat_refit",
    "qat_cover",
    "qat_cover_refit",
)
DIAG = ("float", "center", "clip", "u8", "fast")
MOBILE = ("float", "zero", "half", "full")
COLS = metrics.COLUMNS
GUARDS = dict(l0=0.20, q35=0.20, n0=0.10, interval=-0.10, tail=-0.10, tail_n=0.10)
REFIT = 128
PACKAGE = HERE / "data"
WORK = PC / "runs" / "fbr003"


def pool(key, smoke=False):
    side, seed = POOLS[key]
    return m.points(min(16, side) if smoke else side, seed)


@lru_cache(None)
def coverage(smoke=False):
    """One UV per 2x2 source cell per cycle, four strictly positive bilinear weights."""
    rng = np.random.default_rng(33106)
    chunks = []
    for _ in range(2):
        ids = rng.permutation(512**2)
        xy = np.stack([ids % 512, ids // 512], 1).astype("f4")
        q = (2 * xy + 1 + (rng.random(xy.shape, dtype="f4") - 0.5) * 0.75) / 1024
        chunks.append(q)
    points = np.concatenate(chunks)
    if smoke:
        points = points[: 4 * 4096]
    points.setflags(write=False)
    return points


def close_scores(actual, expected):
    """Tolerate libm rounding only in derived scores, never in files, UVs or identities."""
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(close_scores(actual[k], v) for k, v in expected.items())
        )
    if isinstance(expected, (list, tuple)):
        return (
            isinstance(actual, (list, tuple))
            and len(actual) == len(expected)
            and all(close_scores(a, b) for a, b in zip(actual, expected))
        )
    if isinstance(expected, (float, np.floating)):
        return isinstance(actual, (int, float, np.floating)) and abs(actual - expected) <= 1.0e-9
    return actual == expected


def normhash(path):
    return SHA(path.read_bytes().replace(b"\r\n", b"\n"))


@lru_cache(None)
def code():
    files = list(HERE.glob("*.py")) + list(HERE.glob("*.gd"))
    for folder in ("fbr001", "fbr002", "exp028", "exp027", "exp026", "exp025", "exp021b", "exp018"):
        for ext in ("*.py", "*.gd", "*.comp", "*.json"):
            files.extend((PC / folder).glob(ext))
    return signature([prev.old.code_id(), {v.relative_to(PC).as_posix(): normhash(v) for v in files}])


@lru_cache(None)
def archives():
    from bench002 import RAW28

    specs = [
        (PC / "exp028", RAW28),
        (PC / "fbr001", d.PLAN["upstream"]["raw"]),
        (PC / "fbr002", "e49b8d93959bfc35c93bc1b31b11e39af8ac31254cd3c148bb0aecee7722d29c"),
    ]
    result = []
    for root, expected in specs:
        f = root / "data/raw.json"
        require(normhash(f) == expected, "archive fingerprint " + str(f))
        result.append(read(f))
    require(
        result[-1]["decision"]["winner"] == "P.GT.1"
        and len(TARGETS) == 21
        and set(result[0]["materials"]) == set(TARGETS),
        "unexpected prior population",
    )
    return result


def matrix():
    lines = [
        "phase,material,slot,seed,steps,base_distance,export,source_2048,discovery_candidate,payload_bytes"
    ]
    for name, slot in TARGETS.items():
        for seed in SEEDS:
            old = f"{name}-{seed}" in REUSE
            src = "archive" if old else "fresh"
            for steps in STEPS:
                for tag in MAIN:
                    flag = int(old and steps == 2048 and tag in ELIGIBLE)
                    lines.append(f"quality,{name},{slot},{seed},{steps},6,{tag},{src},{flag},{d.BYTES}")
            for distance in (6, 2, 1):
                for steps in STEPS[1:]:
                    for tag in MOBILE[1:]:
                        lines.append(
                            f"mobility,{name},{slot},{seed},{steps},{distance},{tag},{src},0,{d.BYTES}"
                        )
    return ("\n".join(lines) + "\n").encode()


def describe():
    require(normhash(HERE / "matrix.csv") == SHA(matrix()), "deployment matrix mismatch")
    sets = {k: pool(k) for k in POOLS}
    prev.old.disjoint(
        {
            **sets,
            **{"old_" + k: d.pool(k) for k in d.PLAN["uv"]},
            "cover": coverage(),
            "lights": m.points(64, 33121),
            "motion": m.points(32, 33122),
        }
    )
    return dict(
        experiment="FBR-003",
        matrix=SHA(matrix()),
        origin=BASE_COMMIT,
        code=code(),
        targets=TARGETS,
        seeds=list(SEEDS),
        cases=list(CASES),
        old=list(REUSE),
        layout=L.describe(),
        steps=list(STEPS),
        coverage=SHA(coverage().tobytes()),
        refit_steps=REFIT,
        refit_batch=4096,
        main=list(MAIN),
        eligible=list(ELIGIBLE),
        mobile=list(MOBILE),
        distance=[6, 2, 1],
        columns=COLS,
        guards=GUARDS,
        pools={k: [*POOLS[k], SHA(v.tobytes())] for k, v in sets.items()},
    )


def source(name, assets, *, pinned=False):
    """Same preparation as EXP-028, including explicit float32 fallback used by FBR-001."""
    from PIL import Image

    assets = Path(assets).resolve()
    p.assets25.ASSETS = assets
    old = archives()[0]["materials"][name]
    dig = {n: (size, h) for n, size, h in read(PC / "exp025/assets.json")}

    def verified(n):
        f = assets / n
        require(
            f.is_file() and (f.stat().st_size, SHA(f.read_bytes())) == dig[n],
            "asset missing or different " + str(f),
        )
        return f

    data = read(verified("Sponza.gltf"))
    require(TARGETS[name] == old["slot"], "wrong material slot")
    mat = data["materials"][old["slot"]]
    ps = mat["pbrMetallicRoughness"]

    def uri(t):
        return data["images"][data["textures"][t["index"]]["source"]]["uri"]

    for tex in [ps["baseColorTexture"], ps["metallicRoughnessTexture"], mat["normalTexture"]]:
        verified(uri(tex))
    obj, levels = p.source(name, 1024)
    if SHA(obj.tensor.tobytes()) != old["source"]:
        with Image.open(assets / uri(mat["normalTexture"])) as image:
            v = np.array(image.convert("RGB"), dtype="f4") / 255 * 2 - 1
        obj.tensor[..., 3:6] = 0.5 + 0.5 * (v / np.sqrt(np.sum(v * v, -1, keepdims=True)).clip(1e-6))
        levels = [torch.from_numpy(obj.tensor)]
        while len(levels[-1]) > 1:
            levels.append(p.m.down(levels[-1], obj))
    require(
        SHA(obj.tensor.tobytes()) == old["source"] and tuple(map(len, levels)) == L.dims,
        "EXP-028 source mismatch " + name,
    )
    phys = [p.m.ref.raw_to_physical_tensor(v, obj).numpy() for v in levels]
    require(
        all(np.isfinite(q).all() and q.shape == (n, n, 9) for q, n in zip(phys, L.dims)), "physical chain"
    )
    if pinned and name in DEV:
        chain = SHA(b"".join(p.astype("<f4").tobytes() for p in phys))
        require(chain == archives()[1]["spec"]["sources"][name], "historical physical chain " + name)
    return phys


def prior(root, key):
    require(key in REUSE, "not a legacy P case")
    name = key + "/P"
    return prev.load_source(prev.locate(root) / name, d.SOURCES[name])


def environment():
    return dict(
        python=sys.version.split()[0],
        packages={
            k: md.version(k)
            for k in ("Pillow", "ispc_texcomp", "texture2ddecoder", "numpy", "zstandard", "torch")
        },
        cuda=torch.version.cuda,
        engine=gpu.ENGINE,
    )


def material_hash(phys):
    return [SHA(z.tobytes()) for z in phys]
