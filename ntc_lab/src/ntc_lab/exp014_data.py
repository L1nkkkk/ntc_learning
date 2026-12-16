"""Hash the protocol and independently check every expected model, probe and paired round."""

from __future__ import annotations

import hashlib
import json
import math
import re

from .exp009_infra import protocol_uv_seed
from .exp011b_inputs import MATERIALS
from .exp012_bench import check_error
from .exp012_data import FILES, _finite, _read, digest, source_hash as previous_hash
from .exp012_gl import FORMAT, SOFTWARE
from .exp014_bench import conditions, orders, protocol
from .exp014_gl import ASTC, LODS
from .exp014_models import BACKBONES, ROOT, STAGES, VARIANTS, budget


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_hash():
    src = ROOT / "src/ntc_lab"
    paths = [*sorted(src.glob("exp014*.py")), src / "exp014.comp", ROOT / "run_exp014.py",
             ROOT / "requirements-exp012.txt", ROOT / "configs/exp009_sca.yaml",
             src / "exp008_infra.py", src / "exp009_infra.py", src / "exp009_eval.py",
             src / "exp011b.py", src / "exp011b_inputs.py", src / "codecs/astc_codec.py"]
    return signature([previous_hash(), *(digest(path) for path in paths)])


def chain_bytes(side, fmt):
    block, unit = {"rgba8": (1, 4), "bc7_reencoded": (4, 16), ASTC: (6, 16)}[fmt]
    return sum(unit * (((side >> i) + block - 1) // block)**2 for i in range(side.bit_length()))


def _hash(value):
    if not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Invalid SHA-256")


def check_material(name, info, smoke):
    spec = info["settings"]
    _hash(spec["tensor_sha256"])
    if spec != dict(budget(smoke), material=name, tensor_sha256=spec["tensor_sha256"]):
        raise ValueError(f"Unexpected training budget: {name}")
    if (info["fit_uv"], info["test_uv"]) != ((128, 128) if smoke else (8192, 4096)):
        raise ValueError(f"Unexpected probe counts: {name}")
    if (info["fit_seed"] != protocol_uv_seed(name, 20260911, "exp011-fit")
            or info["test_seed"] != protocol_uv_seed(name, 20260915, "test")
            or info["fit_seed"] == info["test_seed"]):
        raise ValueError("Wrong fit/test UV streams")
    if set(info["backbones"]) != set(BACKBONES) or info["channels"] != (10 if name == MATERIALS[2] else 9):
        raise ValueError("Missing backbone or wrong channel count")
    for v, record in info["backbones"].items():
        _hash(record["sha256"])
        stages = record["stages"]
        expected = [spec["train"]["steps"]] + [spec["joint"]["refit_steps"]] * 2
        if ([s["stage"] for s in stages] != list(STAGES)
                or [s["steps"] for s in stages if "steps" in s] != expected
                or any(s["objective"] != "L3" or s["lambda_delta"] != .5 for s in stages if "steps" in s)
                or record["origin"] not in ("EXP-014", {"B0": "EXP-012", "G2": "EXP-010"}.get(v, "EXP-014"))):
            raise ValueError(f"Invalid stages: {name}/{v}")
        payload = chain_bytes(spec["size"], ASTC)
        if v == "B0":
            payload += chain_bytes(spec["size"] // 2, ASTC)
        if stages[1]["feature_bytes"] != payload:
            raise ValueError(f"Invalid ASTC stage size: {name}/{v}")


def verify(root, *, smoke=False):
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if meta["schema"] != 1 or meta["sha256"] != {f: digest(root / f) for f in FILES}:
        raise ValueError("EXP-014 checksum mismatch")
    run = json.loads((root / "run.json").read_text(encoding="utf-8"))
    if (run["experiment"] != "EXP-014" or run["smoke"] != smoke
            or run["protocol"] != protocol(smoke) or run["source_sha256"] != source_hash()):
        raise ValueError("Wrong experiment, smoke flag, source or protocol")
    gpu = run["gl"]
    if not smoke and (gpu["software"] or any(x in gpu["GL_RENDERER"].lower() for x in SOFTWARE)
                      or "nvidia" not in gpu["GL_VENDOR"].lower() or gpu["timestamp_bits"] < 32
                      or run["device"] != "cuda" or not run["cuda_gpu"]):
        raise ValueError("Formal data requires hardware GL and CUDA")
    native = gpu["formats"]
    if native not in (list(FORMAT), list(FORMAT)[:2]) or (ASTC not in native and not gpu.get("astc_skip")):
        raise ValueError("Missing native format or ASTC skip reason")
    mats = ("synthetic_mat",) if smoke else MATERIALS
    if set(run["materials"]) != set(mats):
        raise ValueError("Incomplete material set")
    segments = {(s["material"], s["format"]): s for s in run["segments"]}
    if len(segments) != len(run["segments"]) or set(segments) != {(m, f) for m in mats for f in FORMAT}:
        raise ValueError("Missing or duplicated segment")
    models, probes, times = set(), set(), {}
    opts = run["protocol"]
    for mat in mats:
        info = run["materials"][mat]
        check_material(mat, info, smoke)
        for fmt in FORMAT:
            backend = "gl" if fmt in native else "astcenc_reference"
            for label in VARIANTS:
                key = mat, fmt, label, backend
                models.add(key)
                probes.update((*key, lod) for lod in LODS)
            segment = segments[mat, fmt]
            _hash(segment["key"])
            if not segment["session"]:
                raise ValueError("Unidentified measurement session")
            sides = opts["sides"] if mat == mats[0] and fmt in native else []
            if [r["side"] for r in segment["working_sets"]] != sides:
                raise ValueError("Wrong synthetic coverage")
            for r in segment["working_sets"]:
                for chain, side in (("primary", r["side"]), ("secondary", r["side"]//2)):
                    _hash(r[chain + "_sha256"])
                    if r[chain + "_bytes"] != chain_bytes(side, fmt):
                        raise ValueError("Wrong synthetic chain size")
            if fmt not in native:
                continue
            for job in conditions(opts, mat):
                suite, w, h, scene, side = job
                for rep, order in enumerate(orders(mat, fmt, job)):
                    for pos, case in enumerate(order):
                        key = mat, fmt, suite, w, h, scene, side or info["settings"]["size"], rep, pos
                        times[key] = case

    counts = dict(models=len(models), quality=len(probes), timings=len(times))
    if meta["rows"] != counts:
        raise ValueError(f"Unexpected row counts, expected {counts}")

    def take(keys, key):
        if key not in keys:
            raise ValueError(f"Duplicate or unexpected row {key}")
        keys.remove(key)

    def tags(row):
        return row["material"], row["format"], row["variant"], row["backend"]

    shared = {}
    for row in _read(root, "models", counts["models"]):
        key = tags(row)
        take(models, key)
        mat, fmt, label, _ = key
        info = run["materials"][mat]
        side = info["settings"]["size"]
        bpp, a, b = _finite(row, "bpp beta12 beta34")
        if ([a, b] != (info["beta"] if label == "G2_beta" else [0., 0.])
                or max(abs(a), abs(b)) > 1):
            raise ValueError(f"Wrong beta: {key}")
        payload = chain_bytes(side, fmt) + (chain_bytes(side//2, fmt) if label == "B0" else 0)
        bias_rows = side.bit_length() if label == "D1_bias" else 1
        params = 2*info["channels"]*(8+bias_rows) + 4*int(label == "G2_beta")
        hashes = row["texture_sha256"].split("+")
        if (int(row["textures"]) != len(hashes) or len(hashes) != 1 + int(label == "B0")
                or int(row["feature_bytes"]) != payload or int(row["params_bytes"]) != params
                or not math.isclose(bpp, 8*(payload+params)/side**2)):
            raise ValueError(f"Payload mismatch: {key}")
        for value in hashes:
            _hash(value)
        if label in ("G2", "G2_beta") and shared.setdefault((mat, fmt), hashes) != hashes:
            raise ValueError("Mismatched G2 textures")

    for row in _read(root, "quality", counts["quality"]):
        key, lod = tags(row), float(row["lod"])
        take(probes, (*key, lod))
        if int(row["uv"]) != run["materials"][key[0]]["test_uv"]:
            raise ValueError("Wrong UV count")
        if key[-1] == "gl":
            mae, p99, worst = _finite(row, "mae p99 max_abs")
            check_error(mae, p99)
            if worst < max(mae, p99):
                raise ValueError("Invalid GL error bounds")
        elif any(row[k] for k in ("mae", "p99", "max_abs")):
            raise ValueError("Software ASTC has no GL validation errors")
        psnr, mse, ang, p95, *_ = _finite(row, "psnr mse normal_deg normal_p95 albedo_psnr roughness_psnr")
        if (not 0 <= mse <= 1 or not 0 <= ang <= 180 or not 0 <= p95 <= 180
                or not math.isclose(psnr, -10*math.log10(max(mse, 1e-12)), abs_tol=1e-8)):
            raise ValueError(f"Invalid quality: {key}")
        if lod == 0:
            if row["step_gt_mse"] or row["step_error_mse"]:
                raise ValueError("No preceding step at LOD 0")
        elif min(_finite(row, "step_gt_mse step_error_mse")) < 0:
            raise ValueError("Negative step error")
    for row in _read(root, "timings", counts["timings"]):
        key = (row["material"], row["format"], row["suite"], int(row["width"]), int(row["height"]),
               row["scene"], int(row["side"]), int(row["repeat"]), int(row["order"]))
        if times.pop(key, None) != (row["variant"], row["mode"]):
            raise ValueError(f"Unexpected timing case or order: {key}")
        if int(row["batch"]) != opts["batch"] or not 1 < int(row["gpu_ns"]) < 10**10:
            raise ValueError(f"Invalid timestamp duration: {key}")
    if models or probes or times:
        raise ValueError("Incomplete EXP-014 data")
    return counts
