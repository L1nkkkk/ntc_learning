"""Protocol and independent checks for local raw records. No GPU needed for verify."""
from __future__ import annotations

import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import run_exp015 as ref
from gl016 import CHANNELS, SCENES, SLOTS
from models016 import HEADS, SVD_MIN_RMS, expected_params, variants

HERE = Path(__file__).resolve().parent
DEST = HERE/"data"
WORK = ref.ROOT/"pc/runs/exp016"
TABLES = ("models", "quality", "pairs", "boundary", "timings")
FILES = ("run.json", *(k+".csv" for k in TABLES))
check = ref.require


def digest(value):
    return sha256(value).hexdigest()


def key_id(value):
    return digest(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def grid_id(blocks):
    return digest("".join(r["sha256"] for r in blocks).encode())


def input_hash(mat):
    return digest(mat.tensor.tobytes())


def source_hashes():
    paths = [ref.HERE, ref.LAB/"run_exp011b.py", ref.LAB/"configs/exp011b_assets.json",
             ref.LAB/"configs/exp009_sca.yaml", ref.DEST/"manifest.json",
             *sorted((ref.LAB/"src/ntc_lab").rglob("*.py")), HERE/"decoder016.comp",
             *(HERE/f"{n}.py" for n in ("run_exp016","models016","gl016","records016","collect016"))]
    # Do not include any local, untracked Python files in the run metadata.
    known = ref.json_read(ref.DEST/"run.json")["source_sha256"]
    return {p.relative_to(ref.ROOT).as_posix():ref.checksum(p) for p in paths
            if not p.is_relative_to(ref.LAB/"src") or p.relative_to(ref.ROOT).as_posix() in known}


def previous():
    file = ref.DEST/"run.json"
    check(ref.checksum(file) == ref.json_read(ref.DEST/"manifest.json")["sha256"]["run.json"],
          "EXP-015 run.json hash mismatch")
    return ref.json_read(file)["materials"]


def protocol(smoke):
    base = ref.options(smoke)
    if smoke:
        # Tiny feature grids still need a meaningful dynamic range before BC7.
        base["train"]["steps"] = 96
        base["fit_count"] = 512
    settings = dict(base["train"], steps=3 if smoke else 240, samples_per_step=512 if smoke else 4096,
                    seed=16, max_train_mip=5, lr_grid=.001, lr_decoder=.001)
    return {**{k:base[k] for k in ("device","size","train","fit_count","test_count","test_draw","lods")},
            "heads": {a:list(names) for a,names in HEADS.items()},
            "variants": [list(t) for t in variants()],
            "mlp": dict(steps=5 if smoke else 600, batch=128 if smoke else 4096, lr=.003, seed=16),
            "adapt": settings, "refit": dict(settings, steps=2 if smoke else 100, seed=91),
            "timing": dict(size=[64,32] if smoke else [2560,1440], warmup=1 if smoke else 3,
                           repeats=2 if smoke else 11, batch=2 if smoke else 6, scenes=list(SCENES)),
            "shader_parameters": "std140 UBO, FP32 vec4, one binding per timed variant",
            "svd_min_rms": SVD_MIN_RMS, "encoding": "U8/BC7 alpha_fast, FP16 parameters, FP32 arithmetic",
            "interpolation": "raw endpoint lerp before clamp and normal normalization"}


def store(folder, info, tables):
    folder.mkdir(exist_ok=True, parents=True)
    ref._save(folder/"run.json", info)
    for name in TABLES:
        rows = tables[name]
        with (folder/(name+".csv")).open("w",encoding="utf-8",newline="") as f:
            columns = list(dict.fromkeys(k for row in rows for k in row))
            w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    ref._save(folder/"manifest.json", dict(experiment="EXP-016", smoke=info["smoke"],
              rows={k:len(tables[k]) for k in TABLES}, sha256={f:ref.checksum(folder/f) for f in FILES}))


def publish(work, info, tables):
    draft = work/"validated"
    store(draft, info, tables)
    counts = verify(draft, info["smoke"])
    if info["smoke"]:
        ref.progress(f"SMOKE PASSED {counts} at {draft}. No formal data written.")
        return
    check(not DEST.exists() or not any(DEST.iterdir()), "Destination changed while running")
    if DEST.exists():
        # Only remove an empty directory. Do not overwrite an existing collection.
        DEST.rmdir()
    draft.rename(DEST)
    ref.progress(f"VERIFIED {verify(DEST,False)} at {DEST}")


def valid_hash(s):
    return isinstance(s,str) and re.fullmatch("[a-f0-9]{64}",s) is not None


def number(row, key, low=0., high=math.inf):
    x = float(row[key])
    check(math.isfinite(x) and low <= x <= high, f"Invalid {key}: {x}")
    return x


def unique(rows, key, expected, label):
    return ref.unique(rows, key, expected, label)


def check_levels(levels, arch, size, kind):
    expected = []
    for chain in range(2 if arch=="B0" else 1):
        for j in range(size.bit_length()-chain):
            n = size >> (chain+j)
            expected.append((str(chain), j, n, kind, 16*(n*n if kind=="float" else ((n+3)//4)**2)))
    actual = [(l["chain"],l["level"],l["side"],l["format"],l["size"]) for l in levels]
    check(actual == expected and all(valid_hash(l["sha256"]) for l in levels), "Invalid mip chain")
    return sum(x[-1] for x in expected)


def verify(folder, smoke=False):
    manifest = ref.json_read(folder/"manifest.json")
    info = ref.json_read(folder/"run.json")
    opts = protocol(smoke)
    for item in (manifest, info):
        check(item["experiment"] == "EXP-016" and item["smoke"] is smoke, "Wrong experiment or smoke flag")
    check(manifest["sha256"] == {f:ref.checksum(folder/f) for f in FILES}, "File hash mismatch")
    check(info["protocol"] == opts and info["source_sha256"] == source_hashes(), "Source or protocol changed")
    check(info["gl"]["shader_preflight"] == len(CHANNELS)*2*len(SLOTS), "Incomplete shader preflight")
    if not smoke:
        check(info["cuda_gpu"] and not info["gl"]["software"] and info["gl"]["timestamp_bits"] >= 32
              and "nvidia" in info["gl"]["GL_VENDOR"].lower()
              and re.fullmatch("[0-9a-f]{40}", info["revision"]), "Missing formal GPU/revision")
    prior = previous() if not smoke else {}
    names = ("synthetic_mat",) if smoke else ref.MATERIALS
    check(set(info["materials"]) == set(names), "Bad material set")
    d = {}
    for k in TABLES:
        with (folder/(k+".csv")).open(encoding="utf-8",newline="") as f:
            d[k] = list(csv.DictReader(f))
        check(all(r["material"] in names for r in d[k]), "Unknown material")
    counts = {k:len(rows) for k,rows in d.items()}
    check(counts == manifest["rows"], "Bad row counts")
    for name in names:
        m = info["materials"][name]
        for k in ("fit_sha256","test_sha256","tensor_sha256"):
            check(valid_hash(m[k]), "Invalid "+k)
        check(m["fit_sha256"] != m["test_sha256"], "UV split mismatch")
        if not smoke:
            for k in ("channels","maps","tensor_sha256","fit_seed","test_seed"):
                check(m[k] == prior[name][k], "Different EXP-015 input: "+k)
        part = {k:[r for r in rows if r["material"]==name] for k,rows in d.items()}
        verify_material(part, m, opts, prior.get(name))
    return counts


def verify_material(part, m, opts, prior):
    size = opts["size"]
    c = m["channels"]
    attrs = ["all", *m["maps"]]
    def tag(row):
        return row["arch"],row["head"],row["stage"]
    models = unique(part["models"], tag, variants(), "models")
    quality = unique(part["quality"], lambda r:(tag(r),float(r["lod"])),
                     ((v,l) for v in models for l in opts["lods"]), "quality")
    pairs = unique(part["pairs"], lambda r:(tag(r),int(r["start"]),r["attribute"]),
                   ((v,i,a) for v in models for i in (0,2,4) for a in attrs), "pairs")
    unique(part["boundary"], lambda r:(tag(r),int(r["lod"])),
           ((v,j) for v in models for j in range(1,5)), "boundary")
    for r in part["boundary"]:
        check(float(r["epsilon"]) == 1/1024, "Bad boundary step")
        ref.check_error(number(r,"mae"), number(r,"p99"))
        number(r,"left_mse",0,1)
        number(r,"right_mse",0,1)
    for arch in HEADS:
        b = m["backbones"][arch]
        check_levels(b["float_levels"], arch, size, "float")
        check(grid_id(b["float_levels"]) == b["float_id"], "Invalid base hash")
        check(b["source"] in ("exp015","reconstructed"), "Unknown checkpoint source")
        if b["source"] == "exp015":
            check(prior and b["float_levels"] == prior["levels"][arch+"/float"], "Bad reuse provenance")
    check({r["payload_hash"] for r in models.values()} == set(m["payloads"]), "Unexpected payload")
    for v, row in models.items():
        arch, h, stage = v
        b = m["backbones"][arch]
        ph = row["payload_hash"]
        blocks = m["payloads"][ph]
        net = check_levels(blocks,arch,size,"bc7")
        params = 2*expected_params(h,c)
        check(ph == grid_id(blocks) and int(row["feature_bytes"]) == net and
              int(row["params_bytes"]) == params and
              float(row["bpp"]) == 8*(net+params)/size**2, "Byte accounting mismatch")
        check(valid_hash(row["decoder_hash"]) and valid_hash(row["pre_grid"]), "Invalid model hash")
        check(row["initial_head"] == models[arch,h,"frozen"]["decoder_hash"], "Different initial decoder")
        check((row["pre_grid"] != b["float_id"]) == (stage=="joint"), "Grid training mismatch")
        if stage != "joint":
            check(ph == b["frozen_payload"], "Frozen BC7 payload changed")
        for key in ("train_s","refit_s"):
            check((number(row,key)==0) == (stage=="frozen"), "Training stage mismatch")
        for l in opts["lods"]:
            q = quality[v,l]
            ref.check_error(number(q,"gl_mae"),number(q,"gl_p99"))
            number(q,"gl_psnr",0,120.001)
            for k in ("normal_ang_mean","normal_ang_p95"):
                number(q,k,0,180)
            for prefix in ("", "albedo_linear_", *(a+"_" for a in m["maps"])):
                mse = number(q,prefix+"mse",0,1.00001)
                check(abs(number(q,prefix+"psnr") + 10*math.log10(max(mse,1.e-12))) < .0001, "Bad PSNR")
            if l:
                number(q,"step_error_mse",0,4)
                check(number(q,"step_gt_mse",0,1) == float(quality[("B0","shared","frozen"),l]["step_gt_mse"]),
                      "Ground truth changed between candidates")
            else:
                check(q["step_error_mse"] == q["step_gt_mse"] == "", "Unexpected initial step")
        for i in (0,2,4):
            for a in attrs:
                r = pairs[v,i,a]
                e, mean, err, gt = (number(r,k) for k in ("endpoint_mse","mean_mse","delta_error","delta_gt"))
                check(abs(e-mean-.25*err)<1e-10 and abs(float(r["residual"]))<1e-10, "Pair identity failed")
                key = "mse" if a=="all" else a+"_mse"
                expected = .5*(float(quality[v,i][key])+float(quality[v,i+1][key]))
                check(math.isclose(expected,e,rel_tol=1e-5,abs_tol=1e-10), "Endpoint mismatch")
                check(gt == float(pairs[("B0","shared","frozen"),i,a]["delta_gt"]), "Different scale target")
                if arch=="G2" and (h in ("shared","group_mean") or
                                  h.startswith("mlp") and not h.endswith("_lod")):
                    check(abs(gt-err)<1e-12, "LOD-blind G2 outputs differ")
    t = opts["timing"]
    labels = [a+"/"+h for a in HEADS for h in HEADS[a]]
    table = unique(part["timings"], lambda r:(r["scene"],int(r["repeat"]),r["variant"]),
                   ((s,i,k) for s in SCENES for i in range(t["repeats"]) for k in labels), "timings")
    for s in SCENES:
        for i in range(t["repeats"]):
            order = set()
            for k in labels:
                r = table[s,i,k]
                check(r["mode"]=="full" and r["format"]=="bc7" and r["suite"]=="frozen"
                      and [int(r["width"]),int(r["height"])] == t["size"] and int(r["side"])==size
                      and int(r["batch"])==t["batch"] and 1<int(r["gpu_ns"])<10**10, "Bad GPU timing")
                order.add(int(r["order"]))
            check(order == set(range(len(labels))), "Invalid paired order")
