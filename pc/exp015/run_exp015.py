"""EXP-015. Direct BC7 versus G2 sharing. Run in the pc checkout with ntc_lab's Python.

Only start/run collect real data. No git writes, uploads, ASTC stages or GPU timers.
"""
from __future__ import annotations

import argparse
import copy
import csv
from contextlib import ExitStack
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

HERE = Path(__file__).resolve()
ROOT = next((p for p in (Path.cwd(), *HERE.parents, Path(os.environ.get("EXP015_PC_ROOT", ".")))
             if (p / "pc/exp015/README.md").is_file() and (p / "ntc_lab/run_exp011b.py").is_file()), None)
if ROOT is None:
    raise SystemExit("Start from the ntc_learning root on branch pc.")
os.environ["EXP015_PC_ROOT"] = str(ROOT)
LAB = ROOT / "ntc_lab"
WORK = ROOT / "pc/runs/exp015"
DEST = ROOT / "pc/exp015/data"
sys.path[:0] = [str(LAB / "src"), str(LAB)]
import run_exp011b as jobs

# Reuse the project's OS lock, heartbeat log, pause and detached Windows worker.
jobs.ROOT = HERE.parent
jobs.EXPERIMENT, jobs.LABEL = "exp015", "PC EXP-015"
jobs.JOBS = WORK / "job"
jobs.CURRENT = jobs.JOBS / "current.json"
if __name__ == "__main__" and sys.argv[1:2] in (["start"], ["status"], ["pause"]):
    if sys.argv[1] == "start":
        if HERE.name != "run_exp015.py":
            raise SystemExit("Keep the filename run_exp015.py for background launch.")
        raise SystemExit(jobs.start(sys.argv[2:]))
    raise SystemExit(jobs.status(pause=sys.argv[1] == "pause"))

def add_arguments(parser):
    parser.add_argument("--smoke", action="store_true", help="synthetic only, never export")
    parser.add_argument("--prepare-missing", action="store_true", help="restore missing source images by hash")
    parser.add_argument("--pbr-root", type=Path)


if __name__ == "__main__" and sys.argv[1:2] == ["_worker"]:
    # Register immediately. Slow imports then occur under the job lock, in the log.
    def run(args):
        import run_exp015 as experiment
        return experiment.run(args)

    sys.modules["ntc_lab.exp015"] = sys.modules[__name__]
    raise SystemExit(jobs.worker(sys.argv[2], sys.argv[3:]))

import numpy as np
import torch
from ntc_lab.codecs.pbr_baselines import _encode_bcn_map, _decode_bcn_map
from ntc_lab.exp008_infra import (apply_decoder_postprocess, build_physical_gt_mip_chain,
    physical_to_raw_tensor, raw_to_physical_tensor, sample_bilinear_repeat_fast)
from ntc_lab.exp009_engine import train_sca_joint
from ntc_lab.exp009_eval import get_property_slices, metrics_from_preds, sample_gt_lod
from ntc_lab.exp009_infra import EXP009Config, make_random_uv, protocol_uv_seed
from ntc_lab.exp010 import _save
from ntc_lab.exp011b_inputs import MATERIALS, progress, report_waits
from ntc_lab.exp012_bench import check_error
from ntc_lab.exp012_gl import Texture, encode
from ntc_lab.exp012_models import fingerprint, pyramids
from ntc_lab.exp014_gl import Device, LODS, probes
from ntc_lab.exp014_models import Candidate, _material, make_model
from ntc_lab.models.fntc import uint8_to_feature_np

TABLES = ("models", "quality", "decomposition", "beta")
FILES = ["run.json", *(k + ".csv" for k in TABLES)]
ARCHES = ("B0", "G2")
STAGES = ("float", "u8", "bc7", "bc7_refit")
PAIRS = (0, 2, 4)
CROSS = (1, 3)
BETAS = tuple(k / 32 for k in range(-32, 33))
BASE = "5f02a98081dfdaeca42bdcd325949ebe6505fb1a"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def checksum(path):
    # Stable across LF and CRLF checkouts.
    return sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def tensor_hash(x):
    return sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def historical():
    d = LAB / "reports/exp014/data"
    require(checksum(d / "run.json") == json_read(d / "manifest.json")["sha256"]["run.json"],
            "EXP-014 reference run.json has changed")
    return json_read(d / "run.json")["materials"]


def train_stage(model, mat, folder, stage, spec, opts):
    """Resume the optimizer and both UV/LOD generators at the last safe step."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (stage + ".pt")
    resume = None
    tag = f"{mat.name}/{folder.name}/{stage}"
    if path.exists():
        old = torch.load(path, map_location="cpu", weights_only=True)
        require(old["spec"] == spec, f"{tag} cache does not match inputs, software or training options")
        model.load_state_dict(old["weights"], strict=True)
        if old["complete"]:
            progress(tag + " restored")
            return old["trace"]
        resume = old["optimizer"]
        progress(f"{tag} resuming step {resume['step']}")

    def checkpoint(state):
        _save(path, dict(spec=spec, complete=False, optimizer=state, weights=model.state_dict()))
        left = state["elapsed"] * (opts["steps"] - state["step"]) / state["step"]
        progress(f"{tag} saved {state['step']}/{opts['steps']} loss={state['loss']:.6g} ETA~{left:.0f}s")

    progress(f"{tag} {opts['steps']} steps")
    trace = train_sca_joint(model, mat, **opts, checkpoint=checkpoint, resume=resume)
    _save(path, dict(spec=spec, complete=True, trace=trace, weights=model.state_dict()))
    progress(tag + " complete")
    return trace


def rounded(model):
    m = copy.deepcopy(model).eval().requires_grad_(False)
    for param in (m.W, m.b):
        param.copy_(param.half().float())
    return m


def grids(model, arch):
    return model.export_pyrs_np() if arch == "B0" else (model.export_grids_np(),)


def grid_hash(model, arch):
    return sha256(b"".join(g.tobytes() for chain in grids(model, arch) for g in chain)).hexdigest()


def level_record(chain, level, side, fmt, data):
    sizes = {"float": side * side * 16, "u8": side * side * 4}
    size = sizes.get(fmt, ((side + 3) // 4)**2 * (8 if fmt == "BC4" else 16))
    require(len(data) == size, f"Invalid {fmt} payload {len(data)} != {size}")
    return dict(chain=chain, level=level, side=side, format=fmt, size=size, sha256=sha256(data).hexdigest())


def upload_features(model, arch, kind, gpu, stack):
    """Decode identical blocks independently and compare against the GL texel readback."""
    glformat = {"bc7": "bc7_reencoded", "u8": "rgba8"}[kind]  # GL enum alias only
    blocks, textures, decoded = [], [], []
    for j, chain in enumerate(pyramids(model)):
        tex = Texture(gpu, chain, glformat)
        stack.callback(tex.close)
        textures.append(tex)
        h = sha256()
        result = []
        for level, u8 in enumerate(chain):
            n = len(u8)
            payload = encode(u8, glformat)
            h.update(payload)
            blocks.append(level_record(str(j), level, n, kind, payload))
            if kind == "bc7":
                rgb = _decode_bcn_map(payload, n, n, "BC7")
                u8 = np.rint(rgb * 255).astype(np.uint8)
            arr = uint8_to_feature_np(u8)
            require(np.array_equal(arr, tex.decoded[level]), f"GL versus software texels {arch}/{kind}/{j}/{level}")
            result.append(arr)
        require(h.hexdigest() == tex.digest, "Compressed bytes differ between GL and software")
        decoded.append(result)
    m = copy.deepcopy(model)
    if arch == "B0":
        m.load_pyrs_np(*decoded)
    else:
        m.load_grids_np(decoded[0])
    return m, textures, blocks


def conventional(mat, raw, uv):
    """BC7 color + BC5 normal XY + BC7 three scalars + BC4 remaining scalars."""
    props = get_property_slices(mat)
    require(props["albedo"] == (0, 3) and props["normal"] == (3, 6), "Unexpected PBR layout")
    n = mat.num_channels
    plan = [(0, 3, "BC7"), (3, 5, "BC5"), (6, 9, "BC7")] + [(j, j+1, "BC4") for j in range(9, n)]
    sampled, blocks = [], []
    for i, layer in enumerate(raw):
        src = layer.cpu().numpy()
        side = len(src)
        dst = np.zeros_like(src)
        for lo, hi, fmt in plan:
            payload, _, _ = _encode_bcn_map(src[..., lo:hi], fmt)
            blocks.append(level_record(f"ch{lo}-{hi-1}", i, side, fmt, payload))
            dst[..., lo:hi] = _decode_bcn_map(payload, side, side, fmt)[..., :hi-lo]
        physical = raw_to_physical_tensor(torch.from_numpy(dst).to(uv.device), mat)
        sampled.append(sample_bilinear_repeat_fast(physical, uv))
    out = []
    for lod in LODS:
        i = int(lod)
        p = torch.lerp(sampled[i], sampled[min(i+1, len(sampled)-1)], lod-i)
        # BC5 is filtered on XY first, then reconstruct +Z and normalize.
        p[:, 5] = (1.0 - p[:, 3:5].square().sum(-1)).clamp_min(0).sqrt()
        out.append(physical_to_raw_tensor(p, mat))
    return out, blocks


def decompose(rows, tag, props, pred, truth):
    for start in PAIRS:
        first, last = 8 * start, 8 * (start + 1)
        require(torch.equal(pred[first], pred[last]), f"Different G2 predictions at {start} and {start+1}")
        for name, (lo, hi) in props.items():
            a, b, f = (v[:, lo:hi].double() for v in (truth[first], truth[last], pred[first]))
            error = ((f - a).square().mean() + (f - b).square().mean()).item() / 2
            lower = (a - b).square().mean().item() / 4
            extra = (f - (a + b) / 2).square().mean().item()
            require(abs(error - lower - extra) <= 1.e-11, "MSE identity failed")
            rows.append(dict(**tag, start=start, attribute=name, endpoint_mse=error, floor_mse=lower,
                             extra_mse=extra, residual=error-lower-extra))


@torch.no_grad()
def measure(data, info, mat, arch, stage, pred, truth, blocks, m=None, tex=None, gpu=None, uv=None):
    tag = dict(material=mat.name, arch=arch, stage=stage)
    progress(f"{mat.name}/{arch}/{stage} checking 41 LODs")
    key = arch + "/" + stage
    info["levels"][key] = blocks
    net = sum(r["size"] for r in blocks)
    params = 0 if m is None else Candidate(arch, m).params_bytes
    props = get_property_slices(mat)
    gl = None
    if tex is not None:
        arr = gpu.check(Candidate(arch, m), tex, probes(uv))
        gl = torch.from_numpy(arr).to(uv.device).reshape(len(LODS), len(uv), mat.num_channels)
        require(torch.isfinite(gl).all().item(), "Nonfinite GL output")
    if pred is None:
        pred = [m.forward_lod(uv, lod, mat) for lod in LODS]
    data["models"].append(dict(**tag, feature_bytes=net, params_bytes=params, bpp=8*(net+params)/mat.width**2,
        payload_hash=sha256("".join(r["sha256"] for r in blocks).encode()).hexdigest(),
        decoder_hash="" if m is None else tensor_hash(torch.cat((m.W, m.b[:, None]), dim=1).half()),
        model_hash="" if m is None else fingerprint(m), gl_verified=int(gl is not None)))
    for j, (lod, p, y) in enumerate(zip(LODS, pred, truth, strict=True)):
        require(torch.isfinite(p).all().item(), "Nonfinite reference output")
        scores = metrics_from_preds(p, y, mat, props)
        ref = scores.pop("mse_channel")
        psnr = scores.pop("psnr_channel")
        gl_mae = gl_p99 = gl_psnr = step_gt = step_error = None
        if gl is not None:
            diff = (gl[j] - p).abs()
            gl_mae, gl_p99 = diff.mean().item(), diff.quantile(.99).item()
            check_error(gl_mae, gl_p99)
            gl_psnr = -10 * math.log10(max(1e-12, (gl[j] - y).square().mean().item()))
        if j:
            dy = y - truth[j-1]
            step_gt = dy.square().mean().item()
            step_error = (p - pred[j-1] - dy).square().mean().item()
        data["quality"].append(dict(**tag, lod=lod, mse=ref, psnr=psnr, step_gt_mse=step_gt,
                                    step_error_mse=step_error, gl_mae=gl_mae, gl_p99=gl_p99,
                                    gl_psnr=gl_psnr, **scores))
    if arch == "G2":
        decompose(data["decomposition"], tag, {"all": (0, mat.num_channels), **props}, pred, truth)


@torch.no_grad()
def sweep(m, mat, uv, physical, start, choices):
    """Return inner PSNR and 8-step energies. Truth never follows the fitted warp."""
    l, r = (m.decode_integer_lod_raw(uv, i) for i in (start, start+1))
    y = [sample_gt_lod(physical, uv, start + j/8, mat) for j in range(9)]
    denom = sum((b-a).square().mean().item() for a, b in zip(y, y[1:]))
    out = {}
    for k in range(0, len(choices), 8):
        part = choices[k:k+8]
        beta = uv.new_tensor(part)[:, None, None]
        scores, energy = [], []
        prev = None
        for j in range(9):
            t = j/8
            z = torch.lerp(l, r, t + beta*t*(1-t))
            err = apply_decoder_postprocess(z, mat) - y[j]
            if j:
                energy.append((err-prev).square().mean((1,2)))
            if 0 < j < 8:
                scores.append(-10 * err.square().mean((1,2)).clamp_min(1e-12).log10())
            prev = err
        psnr = torch.stack(scores).mean(0).tolist()
        numer = torch.stack(energy).sum(0).tolist()
        for b, score, num in zip(part, psnr, numer):
            out[b] = dict(inner_psnr=score, step_error_sum=num, step_gt_sum=denom,
                          step_ratio=num / denom if denom else None)
    return out


def select(fitted, old):
    def best(pool):
        return min(pool, key=lambda b: (-fitted[b]["inner_psnr"], abs(b), b))
    base = fitted[0.]["step_ratio"]
    eligible = [b for b in fitted if base in (None, "") or fitted[b]["step_ratio"] <= 1.05*base]
    require(old in fitted, "Unknown EXP-014 beta value")
    return dict(zero=0., legacy=old, fit_best=best(fitted), fit_cap105=best(eligible))


def beta_data(rows, mat, m, physical, fit, test, old):
    for i, start in enumerate(CROSS):
        progress(f"{mat.name}/G2/bc7_refit beta fit at {start}->{start+1}")
        fitted = sweep(m, mat, fit, physical, start, BETAS)
        chosen = select(fitted, old[i])
        held = sweep(m, mat, test, physical, start, sorted(set(chosen.values())))
        tag = dict(material=mat.name, start=start)
        for b, record in fitted.items():
            rows.append(dict(**tag, split="fit", policy="grid", beta=b, **record))
        for policy, b in chosen.items():
            rows.append(dict(**tag, split="test", policy=policy, beta=b, **held[b]))


def collect_material(mat, opts, gpu, spec, work, data, old):
    n = mat.width
    name = mat.name
    dev = torch.device(opts["device"])
    raw = build_physical_gt_mip_chain(mat, device=dev)
    physical = [raw_to_physical_tensor(x, mat) for x in raw]
    fit_seed = protocol_uv_seed(name, 20260911, "exp011-fit")
    test_seed = protocol_uv_seed(name, 20260915, "test")
    fit = make_random_uv(opts["fit_count"], fit_seed, dev.type)
    uv = make_random_uv(opts["test_draw"], test_seed, dev.type)[:opts["test_count"]]
    truth = [sample_gt_lod(physical, uv, lod, mat) for lod in LODS]
    info = dict(material=name, tensor_sha256=sha256(mat.tensor.tobytes()).hexdigest(),
                channels=mat.num_channels, maps=get_property_slices(mat), fit_seed=fit_seed,
                test_seed=test_seed, fit_sha256=tensor_hash(fit), test_sha256=tensor_hash(uv),
                levels={}, training={}, legacy_beta=[0.,0.] if old is None else old["beta"])
    if old is not None:
        require(info["tensor_sha256"] == old["settings"]["tensor_sha256"] and
                fit_seed == old["fit_seed"] and test_seed == old["test_seed"]
                and mat.num_channels == old["channels"], "EXP-014 input mismatch: " + name)
    classic, bcn = conventional(mat, raw, uv)
    measure(data, info, mat, "BCn", "packed", classic, truth, bcn)
    for arch in ARCHES:
        folder = work / "checkpoints" / name / arch
        key = dict(spec, material=name, tensor=info["tensor_sha256"], arch=arch)
        model = make_model(arch, n, mat.num_channels).to(dev)
        trace = train_stage(model, mat, folder, "float", key, opts["train"])
        base = rounded(model)
        blocks = [level_record(str(i), j, len(g), "float", g.tobytes())
                  for i, chain in enumerate(grids(base, arch)) for j, g in enumerate(chain)]
        measure(data, info, mat, arch, "float", None, truth, blocks, base, uv=uv)
        for stage in ("u8", "bc7"):
            with ExitStack() as stack:
                m, tex, blocks = upload_features(base, arch, stage, gpu, stack)
                measure(data, info, mat, arch, stage, None, truth, blocks, m, tex, gpu, uv)
                if stage == "u8":
                    continue
                signature = grid_hash(m, arch)
                m.requires_grad_(False)
                m.W.requires_grad_(True)
                m.b.requires_grad_(True)
                key = dict(key, direct_model=fingerprint(m), immutable_grid=signature)
                refit = train_stage(m, mat, folder, "refit", key, opts["refit"])
                require(signature == grid_hash(m, arch), "Refit changed frozen BC7 grids")
                tuned = rounded(m)
                measure(data, info, mat, arch, "bc7_refit", None, truth, blocks, tuned, tex, gpu, uv)
                info["training"][arch] = dict(float=trace, refit=refit, grid_sha256=signature)
                if arch == "G2":
                    beta_data(data["beta"], mat, tuned, physical, fit, uv, info["legacy_beta"])
    return info


def options(smoke):
    dev = "cpu" if smoke else "cuda"
    t = dict(steps=4 if smoke else 1500, samples_per_step=512 if smoke else 8192,
             seed=0, device=dev, objective="L3", lambda_delta=.5, enable_qat=False,
             lr_grid=.008, lr_decoder=.005, lr_min_ratio=.04)
    return dict(device=dev, size=32 if smoke else 256, train=t,
                refit=dict(t, seed=91, lr_decoder=.004, steps=2 if smoke else 250),
                lods=LODS, fit_count=128 if smoke else 8192,
                test_count=128 if smoke else 4096, test_draw=128 if smoke else 131072)


def store_data(folder, run_info, tables):
    folder.mkdir(exist_ok=True, parents=True)
    _save(folder / "run.json", run_info)
    for name, rows in tables.items():
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with (folder / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    manifest = dict(experiment="EXP-015", smoke=run_info["smoke"],
                    rows={k:len(v) for k,v in tables.items()},
                    sha256={f:checksum(folder/f) for f in FILES})
    _save(folder / "manifest.json", manifest)


def unique(rows, key, expected, name):
    index = {key(r): r for r in rows}
    require(len(index) == len(rows) and set(index) == set(expected), f"Bad or duplicate keys in {name}")
    return index


def verify(folder, smoke=False):
    manifest = json_read(folder / "manifest.json")
    require(manifest["experiment"] == "EXP-015" and manifest["smoke"] is smoke, "Wrong manifest")
    require(manifest["sha256"] == {f:checksum(folder/f) for f in FILES}, "File hash mismatch")
    run_info = json_read(folder / "run.json")
    opts = options(smoke)
    require(run_info["experiment"] == "EXP-015" and run_info["smoke"] is smoke and
            run_info["protocol"] == opts and run_info["runner_sha256"] == checksum(HERE),
            "Runner, protocol or smoke marker mismatch")
    if not smoke:
        require(not run_info["gl"]["software"] and run_info["cuda_gpu"], "Expected native GL and CUDA")
    names = ["synthetic_mat"] if smoke else MATERIALS
    require(set(run_info["materials"]) == set(names), "Incomplete materials")
    d = {}
    numeric = set(TABLES) - {"models"}
    for tag in TABLES:
        with (folder / (tag + ".csv")).open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        require(len(rows) == manifest["rows"][tag] and set(r["material"] for r in rows) == set(names),
                "Incomplete table " + tag)
        if tag in numeric:
            for row in rows:
                for k in row:
                    if k not in ("material","arch","stage","attribute","split","policy") and row[k] != "":
                        row[k] = float(row[k])
                        require(math.isfinite(row[k]), f"Invalid {tag} value in {k}")
        d[tag] = rows
    stages = [("BCn", "packed"), *((a, s) for a in ARCHES for s in STAGES)]
    old = historical()
    for name in names:
        info = run_info["materials"][name]
        if not smoke:
            ref = old[name]
            require(info["tensor_sha256"] == ref["settings"]["tensor_sha256"] and
                    info["channels"] == ref["channels"] and info["fit_seed"] == ref["fit_seed"] and
                    info["test_seed"] == ref["test_seed"] and info["legacy_beta"] == ref["beta"],
                    f"{name} differs from EXP-014")
        require(info["fit_sha256"] != info["test_sha256"], "Repeated UV split")
        for a in ARCHES:
            for stage in ("float", "refit"):
                actual = info["training"][a][stage]
                spec = opts["train" if stage == "float" else "refit"]
                require(actual["steps"] == spec["steps"] and actual["objective"] == "L3"
                        and math.isfinite(actual["final_loss"]), "Unfinished training")
        part = {k:[r for r in v if r["material"] == name] for k,v in d.items()}
        models = unique(part["models"], lambda r:(r["arch"],r["stage"]), stages, "models")
        q = unique(part["quality"], lambda r:(r["arch"],r["stage"],r["lod"]),
                   ((a,s,l) for a,s in stages for l in LODS), "quality")
        for (a,s), row in models.items():
            blocks = info["levels"][a+"/"+s]
            net = sum(b["size"] for b in blocks)
            if a == "BCn":
                channels = ["ch0-2","ch3-4","ch6-8"] + [f"ch{j}-{j}" for j in range(9, info["channels"])]
            else:
                channels = ["0","1"] if a == "B0" else ["0"]
            expected = [(c,j,sz>>j) for c in channels
                        for sz in [opts["size"] >> int(c == "1")] for j in range(sz.bit_length())]
            unique(blocks, lambda b:(b["chain"],b["level"],b["side"]), expected, "texture levels")
            for b in blocks:
                side, fmt = b["side"], b["format"]
                size = {"float":16*side*side, "u8":4*side*side}.get(fmt,
                       ((side+3)//4)**2 * (8 if fmt == "BC4" else 16))
                require(b["size"] == size, "Format byte count mismatch")
            params = 0 if a == "BCn" else 18*info["channels"]
            require(net == int(row["feature_bytes"]) and int(row["params_bytes"]) == params
                    and float(row["bpp"]) == 8*(net+params)/opts["size"]**2, "Byte count mismatch")
            require(row["payload_hash"] == sha256("".join(b["sha256"] for b in blocks).encode()).hexdigest(),
                    "Payload hash mismatch")
            gl = s in ("u8","bc7","bc7_refit")
            require(int(row["gl_verified"]) == int(gl), "Missing GL verification")
            if a in ARCHES and s in ("u8", "bc7"):
                require(row["decoder_hash"] == models[a,"float"]["decoder_hash"], "Decoder changed")
            if s == "bc7_refit":
                require(row["payload_hash"] == models[a,"bc7"]["payload_hash"], "BC7 refit changed blocks")
            for lod in LODS:
                r = q[a,s,lod]
                require(0 <= r["mse"] <= 1 and abs(r["psnr"] + 10*math.log10(max(1e-12,r["mse"]))) < 1e-7,
                        "Bad PSNR")
                for prop in info["maps"]:
                    require(0 <= r[prop+"_mse"] <= 1, "Missing property")
                if gl:
                    check_error(r["gl_mae"],r["gl_p99"])
                    require(0 <= r["gl_psnr"] <= 120.0001, "Invalid GL PSNR")
                if lod:
                    require(min(r["step_gt_mse"],r["step_error_mse"]) >= 0, "Missing step energy")
                else:
                    require(r["step_gt_mse"] == r["step_error_mse"] == "", "Bad first step")
        attrs = ["all", *info["maps"]]
        dec = unique(part["decomposition"], lambda r:(r["arch"],r["stage"],r["start"],r["attribute"]),
                     (("G2",s,i,p) for s in STAGES for i in PAIRS for p in attrs), "decomposition")
        for (a,s,i,p), r in dec.items():
            k = "mse" if p=="all" else p+"_mse"
            mse = (q[a,s,i][k]+q[a,s,i+1][k])/2
            require(min(r["floor_mse"],r["extra_mse"]) >= 0 and abs(r["endpoint_mse"]-mse)<2.e-6
                    and abs(r["residual"])<1.e-11
                    and abs(r["endpoint_mse"]-r["floor_mse"]-r["extra_mse"]) < 1.e-11, "Bad identity")
        for idx,i in enumerate(CROSS):
            span = [r for r in part["beta"] if r["start"] == i]
            fit = unique([r for r in span if r["split"] == "fit"], lambda r:r["beta"], BETAS, "beta fit")
            chosen = select(fit, info["legacy_beta"][idx])
            test = unique([r for r in span if r["split"] == "test"], lambda r:r["policy"], chosen, "beta test")
            require(all(test[k]["beta"] == b for k,b in chosen.items()), "Fit/test candidate mismatch")
            for r in span:
                total = r["step_gt_sum"]
                require(total >= 0 and r["step_error_sum"] >= 0, "Negative energy")
                if total:
                    require(math.isclose(r["step_ratio"], r["step_error_sum"]/total), "Bad step ratio")
                else:
                    require(r["step_ratio"] == "", "Nonempty zero-denominator ratio")
            psnr = sum(q["G2","bc7_refit",i+j/8]["psnr"] for j in range(1,8))/7
            require(abs(psnr-test["zero"]["inner_psnr"]) < .001, "Beta zero changed baseline")
        require(len(part["beta"])==2*(len(BETAS)+4), "Unexpected beta rows")
    return {k:len(rows) for k,rows in d.items()}


def run(args):
    smoke = args.smoke or getattr(args, "action", "") == "smoke"
    opts = options(smoke)
    work = WORK / ("smoke" if smoke else "full")
    if smoke:
        work = work / checksum(HERE)[:10]
    target = DEST
    args.smoke = smoke
    args.pbr_root = (args.pbr_root or EXP009Config.load().pbr_root).resolve()
    if smoke:
        torch.set_num_threads(1)
    else:
        require(git("branch", "--show-current") == "pc", "Select the pc branch first")
        require(git("merge-base", BASE, "HEAD") == BASE, "Expected the PC research checkout")
        require(torch.cuda.is_available(), "CUDA unavailable. Check ntc_lab's CUDA PyTorch environment.")
        torch.zeros(1, device="cuda").add_(1)
        torch.cuda.synchronize()
        if DEST.exists() and any(DEST.iterdir()):
            progress(f"Existing data, verifying without overwriting: {verify(DEST)}")
            return 0
    start = time.monotonic()
    old = historical()
    names = ("synthetic_mat",) if smoke else MATERIALS
    packages = {k:version(k) for k in ("torch","numpy","moderngl","PyOpenGL","ispc-texcomp","texture2ddecoder")}
    source = {str(p.relative_to(ROOT).as_posix()):checksum(p) for p in
              [LAB/"run_exp011b.py", LAB/"src/ntc_lab/exp014.comp",
               LAB/"configs/exp009_sca.yaml", LAB/"configs/exp011b_assets.json",
               *sorted((LAB/"src/ntc_lab").rglob("*.py"))]}
    with report_waits():
        progress("Checking OpenGL 4.3 and BC7 texture support")
        gpu = Device(smoke=smoke)
        try:
            if not smoke:
                require("nvidia" in gpu.info["GL_VENDOR"].lower(), "Select the discrete NVIDIA GPU for OpenGL")
            progress(gpu.info["GL_RENDERER"])
            for fmt in ("rgba8","bc7_reencoded"):
                tex = Texture(gpu, [np.zeros((4,4,4),dtype=np.uint8)], fmt)
                tex.close()
            materials = []
            for name in names:
                progress("Checking inputs " + name)
                mat = _material(args, name)
                require(mat.name == name and mat.width == mat.height == opts["size"], "Unexpected material")
                if not smoke:
                    require(sha256(mat.tensor.tobytes()).hexdigest() == old[name]["settings"]["tensor_sha256"],
                            f"Input differs from EXP-014: {name}. Inspect the processed tensor and its source.")
                materials.append(mat)
            if getattr(args, "action", "") == "check":
                progress("CHECK PASSED")
                return 0
            spec = dict(experiment="EXP-015", smoke=smoke, runner_sha256=checksum(HERE),
                        protocol=opts, versions=packages, source_sha256=source,
                        cuda_gpu=None if smoke else torch.cuda.get_device_name(),
                        gl={k:v for k,v in gpu.info.items() if k.startswith("GL_") or k=="software"})
            info = dict(**spec, started_utc=now(), revision="synthetic" if smoke else git("rev-parse","HEAD"),
                        platform=platform.system(), python=platform.python_version(), materials={},
                        features="fp32 to official U8 to BC7 alpha_fast, no ASTC, no QAT",
                        decoder="FP16 rounded weights and bias, FP32 arithmetic, only W and b refitted",
                        bcn="BC7 basic RGB, BC5 XY, BC7 first three scalars, extra BC4 per remaining scalar",
                        quality="PyTorch reference. GL metrics only for U8 and BC7 neural variants.",
                        beta="G2 bc7_refit. 65 fit candidates per span, inner-PSNR max, optional 105% R cap.",
                        legacy="EXP-014 frozen beta transferred without using historic model weights")
            data = {k:[] for k in TABLES}
            for mat in materials:
                info["materials"][mat.name] = collect_material(mat, opts, gpu, spec, work, data, old.get(mat.name))
            info.update(finished_utc=now(), invocation_seconds=round(time.monotonic()-start,3))
            folder = work / "validated"
            store_data(folder, info, data)
            counts = verify(folder, smoke=smoke)
            if smoke:
                progress(f"SMOKE PASSED {counts} in {folder}. Do not upload smoke data.")
            else:
                progress(f"Validated {counts}, publishing six local files")
                if target.exists():
                    # Never replace existing results, including files created while we worked.
                    require(not any(target.iterdir()), "Destination changed while collecting")
                    for file in [*FILES, "manifest.json"]:
                        with (target/file).open("xb") as f:
                            f.write((folder/file).read_bytes())
                else:
                    folder.rename(target)
                progress(f"VERIFIED {verify(target)} at {target}")
            return 0
        finally:
            gpu.close()


def main():
    argv = sys.argv[1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check","smoke","run","verify","start","status","pause"))
    add_arguments(parser)
    args = parser.parse_args(argv)
    if args.action == "verify":
        require(not args.smoke, "verify is for formal data only")
        print("VERIFIED", verify(DEST))
        return 0
    with jobs.job_lock() as free:
        require(free, "Another job is running. Use status.")
        return run(args)


if __name__ == "__main__":
    raise SystemExit(main())

