"""FBR-005, AF1. Use the original Godot queues and the same read_head in both shaders.

Vulkan timestamps cover one full-screen pass, no readbacks/CPU transfers. A
separate, un-timed raw kernel validates the affine result before postprocessing.
Only genuine Windows captures are eligible for the formal report.
"""
from functools import lru_cache
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from common5 import ARMS, L, PC, SHA, atomic, c, endpoints5, m, np, p, require, signature, unpack5
import fbr_history
import native3 as n

PURE, RAMP = ARMS
FIXED, DUP = "f6", "repeat"
DIRECT, B0, REF = n.DIRECT, n.B, "reference"
UBO = {PURE: 192, RAMP: 336, FIXED: 336, B0: n.UNIFORM[B0], DIRECT: 0, REF: 0}
FBR4_MANIFEST = "bb8371427ea5362d34cb1598879a61dc82f7f3d0d08dcef68b6acd2deabd35a3"
BENCH = PC / "fbr004/data/benchmark"
RD_QUEUE = PC / "exp027/measure27.gd"
SCENE_QUEUE = PC / "fbr002/perf002.gd"


def actual(tag):
    return PURE if tag == DUP else tag


def pack(blob, arm):
    """FP16 disk head -> padded FP32 vec4 UBO. No placeholder second input for Pure."""
    cols = 5 if arm == PURE else 9
    require(arm in (*ARMS, FIXED) and len(blob) == L.chain + 18 * cols, "wrong FBR head")
    a = np.frombuffer(blob[L.chain:], "<f2").astype("<f4").reshape(9, cols)
    require(np.isfinite(a).all(), "nonfinite UBO")
    result = a[:, :-1].tobytes() + np.pad(a[:, -1], (0, 3)).tobytes()
    require(len(result) == UBO[arm], "uniform layout")
    return result


def decoder(arm, raw=False):
    require(arm in ARMS, "wrong single chain")
    if arm == PURE:
        body = """
    vec4 z=(textureLod(atlas,p,l)-0.5)*(255.0/256.0);
    for(int j=0;j<9;j++){
        y[j]=dot(weights[j],z)+weights[9+j/4][j%4];
    }
"""
    else:
        body = """
    float low=max(l,clamp(l+1.0,4.0,6.0));
    vec4 b4=(textureLod(atlas,p,low)-0.5)*(255.0/256.0);
    if(l<6.0){
        vec4 m4=(textureLod(atlas,p,min(l,5.0))-0.5)*(255.0/256.0);
        vec4 h4=(m4-clamp((l-1.0)*0.5,0.0,1.0)*b4)*clamp(6.0-l,0.0,1.0);
        for(int j=0;j<9;j++){
            y[j]=dot(weights[2*j],h4)+dot(weights[2*j+1],b4)+weights[18+j/4][j%4];
        }
    }else{
        for(int j=0;j<9;j++){
            y[j]=dot(weights[2*j+1],b4)+weights[18+j/4][j%4];
        }
    }
"""
    tail = """
    a=vec3(y[0],y[1],y[2]);
    b=vec3(y[3],y[4],y[5]);
    c=vec3(y[6],y[7],y[8]);
}
""" if raw else n.bench.CORE[n.bench.CORE.index("    a=clamp"):]
    return """
void read_head(vec2 p,float lod,out vec3 a,out vec3 b,out vec3 c){
    float l=clamp(lod,0.0,10.0);
    float y[9];
""" + body + tail


def shader(arm, count=None, far=False, raw=False):
    """No count selects the scene shader. Probe-only kernels never enter measured orders."""
    template = n.NEW if arm in (*ARMS, FIXED) else arm
    src = n.bench.spatial(template) if count is None else n.bench.kernel(template, count, far)
    if arm not in ARMS:
        require(not raw, "raw kernel only for new decoders")
        return src
    require(src.count(n.bench.CORE) == src.count("weights[21]") == 1, "template drift")
    return src.replace(n.bench.CORE, decoder(arm, raw)).replace("weights[21]", f"weights[{UBO[arm]//16}]")


def orders(tags):
    """Balanced Williams rows; add the reverses for an odd number of arms."""
    count = len(tags)
    indices = [((i+1)//2 if i % 2 else -i//2) for i in range(count)]
    seq = [[tags[(i+j) % count] for j in indices] for i in range(count)]
    return seq + [q[::-1] for q in seq] if count % 2 else seq


@lru_cache(None)
def f6_refs():
    data = (BENCH / "manifest.json").read_bytes().replace(b"\r\n", b"\n")
    require(SHA(data) == FBR4_MANIFEST, "changed FBR-004 timing manifest")
    pins = json.loads(data)["parts"]
    out = {}
    for name in n.NAMES:
        k = "rd-" + name
        raw = (BENCH / (k + ".json.gz")).read_bytes()
        require(SHA(raw) == pins[k], "changed FBR-004 readback " + k)
        row = json.loads(gzip.decompress(raw))
        out[name] = (row["payloads"][n.NEW], row["arms"][n.NEW]["packed_sha"])
    return out


def f6_files(root):
    """An absent, incomplete or foreign cohort is never mixed with a valid one."""
    if root is not None:
        path = Path(root).resolve()
        for base in (path, path/"cases", *sorted(path.glob("*/cases")), *sorted(path.glob("full/*/cases"))):
            files = {k: base / (k+"-1701") / "float/dual_adj_refit.bin" for k in n.NAMES}
            if all(f.is_file() and n.pl.file_hash(f) == f6_refs()[k][0] for k, f in files.items()):
                return files
    return {}


def staged(folder, name, arm, blob):
    atomic(folder/"atlas.bc7", blob[:L.chain])
    if arm == FIXED:
        atomic(folder/"weights.fp16", blob[L.chain:])
    atomic(folder/"uniform.f32", pack(blob, arm))
    return dict(name=name, index=p.TARGETS[name], resolution=1024, normal_scale=1, roughness=1,
                metallic=1, packed=(folder/"uniform.f32").as_posix(), images=[],
                chains=[dict(file=(folder/"atlas.bc7").as_posix(), side=1024, mips=11)])


def images(folder, tag, pins):
    suffix = ".bc7" if tag == DIRECT else ".half"
    files = [folder / tag / (key + suffix) for key in n.CHANNELS]
    if not all(f.is_file() and n.pl.file_hash(f) == h for f, h in zip(files, pins, strict=True)):
        return None
    return [dict(file=f.as_posix(), name=k, sha256=h, side=16 if tag == "tail" else 1024)
            for k, h, f in zip(n.CHANNELS, pins, files)]


def _source(name, assets, expected):
    """Same EXP-028 raw source and explicit FP32 normal fallback as plan3.source."""
    from PIL import Image

    n.pl.assets25.ASSETS = assets
    mat, levels = n.pl.source(name, 1024)
    if SHA(mat.tensor.tobytes()) != expected:
        g = p.read(assets/"Sponza.gltf")
        index = g["materials"][p.TARGETS[name]]["normalTexture"]["index"]
        fn = g["images"][g["textures"][index]["source"]]["uri"]
        with Image.open(assets/fn) as im:
            v = np.array(im.convert("RGB"), dtype="f4") / 255 * 2 - 1
        mat.tensor[..., 3:6] = 0.5 + 0.5 * (v / np.sqrt(np.sum(v*v,-1,keepdims=True)).clip(1e-6))
        levels = [p.torch.from_numpy(mat.tensor)]
        while len(levels[-1]) > 1:
            levels.append(n.pl.m.down(levels[-1], mat))
    require(SHA(mat.tensor.tobytes()) == expected, "unmatched source " + name)
    return mat, levels


def _old(name, root, dest, assets):
    # Never train old controls. Rebuilt controls have independent fingerprints.
    old = n._archive()["materials"][name]
    base = dict(name=name, index=p.TARGETS[name], resolution=1024, normal_scale=1, roughness=1, metallic=1)
    items, rebuilt = {}, {}
    levels = None
    for tag, pins in ((REF, old["reference"]), (DIRECT, [q[0] for q in old["models"][DIRECT]["chains"]])):
        imgs = images(root, tag, pins) if root is not None else None
        if imgs is None:
            if levels is None:
                mat, levels = _source(name, assets, old["source"])
            generated = (n.pl.encode25.direct(dest / tag, levels) if tag == DIRECT
                         else n.pl.m.reference_files(dest / tag, mat, levels, 0))
            actual_hashes = [i["sha256"] for i in generated]
            imgs = images(dest, tag, actual_hashes)
            require(imgs is not None, f"bad {name}/{tag} reconstruction")
            rebuilt[tag] = dict(chains=actual_hashes, identical=actual_hashes == pins)
        items[tag] = dict(base, images=imgs)
    if root is not None:
        b = root / B0
        tail = images(root, "tail", [q[0] for q in old["tail_files"]])
        pins = old["models"][B0]
        files = [b/"chain0.bc7", b/"chain1.bc7", b/"weights.fp16", b/"uniform.f32"]
        hashes = [*[q[0] for q in pins["chains"]], pins["weights"], pins["ubo"]]
        if tail and all(f.is_file() and n.pl.file_hash(f) == h for f, h in zip(files, hashes, strict=True)):
            items[B0] = dict(base, images=tail, chains=n.pl.m.model_files(b,"B0",1024)["chains"],
                             packed=files[-1].as_posix())
    return items, rebuilt


def prepare(folder, blobs, assets, models28, fbr4, smoke, emit):
    root = None
    if not smoke and models28 is not None:
        try:
            root = n._models(models28)
        except ValueError:
            pass
    fixed = {} if smoke else f6_files(fbr4)
    bank, rebuilt = {}, {}
    for name, row in blobs.items():
        dest = folder/name
        items = {}
        if not smoke:
            items, rebuilt[name] = _old(name, root/name if root else None, dest, assets)
            if fixed:
                items[FIXED] = staged(dest/FIXED, name, FIXED, fixed[name].read_bytes())
        for tag, blob in row.items():
            items[tag] = staged(dest/tag, name, tag, blob)
        bank[name] = items
    skipped = {}
    if not smoke:
        for arm in (B0,FIXED):
            absent = [k for k in n.NAMES if arm not in bank[k]]
            if absent:
                skipped[arm] = absent
                emit(f"Skip {arm}: {len(absent)} missing or unverified models, no historical training.")
                for row in bank.values():
                    row.pop(arm, None)
    return bank, dict(rebuilt=rebuilt, skipped=skipped)


@lru_cache(None)
def probes(far, smoke):
    # Identical historical points for the full workload. Include negative and >1 wrapped UVs.
    u = m.points(16, 9711) if smoke else fbr_history.probes()["exp028"]
    uv = np.vstack((u, n.fbr_gpu.inputs(L)[0][256:]))
    lods = np.arange(81 if far else 41) / 8
    if far:
        lods = np.r_[lods, [j + h/4096 for j in (1, 3, 4, 5, 6) for h in (-1,1)]]
    mix = np.resize([0, 16, 24, 35, 44, 48, 52, 80] if far else [4,12,20,28,36,40,24,0], len(uv))
    pts = np.zeros((len(lods)+1, len(uv), 4), "<f4")
    pts[:, :, :2] = uv
    pts[:-1, :, 2] = lods[:, None]
    pts[-1, :, 2] = lods[mix]
    return uv, lods, mix, pts.reshape(-1, 4)


def _plan(arms, far, smoke):
    _, lods, _, pts = probes(far, smoke)
    w, h = (192,104) if smoke else n.MASK_SIZE
    tags = [a for a in arms if a not in (B0,DIRECT) or not far]
    rows = orders(tags)
    return dict(width=w, height=h, warm=0 if smoke else 4, count=len(pts),
                probes_sha=SHA(pts.tobytes()), levels=lods.tolist(),
                patterns=n.bench.TRANS if far else n.bench.FRAMES,
                orders=rows[:1] if smoke else rows + rows[::-1])


def _raw_errors(v, ref, mix):
    err = abs(v[:-1] - ref)
    def summary(x):
        return np.column_stack((x.mean((1,2)), np.percentile(x,99,axis=(1,2)), x.max((1,2)))).tolist()
    return dict(mixed=float(abs(v[-1]-v[mix, np.arange(len(mix))]).max()), values_sha=SHA(v.tobytes()),
                errors=summary(err[:,:-128]), wrap=summary(err[:,-128:]))


def _historical(name, assets, uv):
    """Identical CPU target, color convention and normal statistic to EXP-028/FBR-004."""
    mat, levels = _source(name, assets, n._archive()["materials"][name]["source"])
    ref = n.pl.m.ref
    phys = [ref.raw_to_physical_tensor(q, mat) for q in levels[:6]]
    require(SHA(uv.tobytes()) == m.REFS["uv"]["exp028"], "historical UV mismatch")
    points = m.tensor(uv, "cpu")
    truth = p.torch.stack([ref.sample_gt_lod(phys, points, i/8, mat) for i in range(41)])

    def score(values):
        # Drop the last mixed dispatch and the 128 period-wrap UVs.
        pred = m.tensor(values[:-1, :4096], "cpu")
        mse = ((pred.numpy()-truth.numpy()).astype(float)**2).mean((1,2)).tolist()
        n0 = ref.metrics_from_preds(pred[0],truth[0],mat,ref.get_property_slices(mat))["normal_ang_p95"]
        return dict(mse=mse, n0=float(n0), uv=m.REFS["uv"]["exp028"])
    return score


def _rd(folder, godot, items, row, plan, far, smoke, name, assets):
    uv, lods, mix, pts = probes(far, smoke)
    folder.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=folder, ignore_cleanup_errors=True) as scratch:
        path = Path(scratch)/"points.f32"
        rand = n._random_uv(plan["width"], plan["height"])
        atomic(path, pts.tobytes() + rand)
        cfg = {k: plan[k] for k in ("count","width","height","warm","orders")}
        cfg.update(points=path.as_posix(), patterns=len(plan["patterns"]), arms={}, chains={})
        for label in plan["orders"][0]:
            arm = actual(label)
            item = items[arm]
            cfg["chains"][arm] = ([dict(f,mips=11) for f in item["images"]]
                                  if arm == DIRECT else item["chains"])
            cfg["arms"][label] = dict(arch=arm, packed=item.get("packed",""),
                                      shader=shader(arm,len(pts),far))
            if far and label in ARMS:
                cfg["arms"][label+"_raw"] = dict(cfg["arms"][label], shader=shader(arm,len(pts),far,True))
        rec = n._run(folder,godot,RD_QUEUE,cfg,smoke)
    rec.update(**plan, random_uv_sha=SHA(rand))
    refs = {}
    score = None if far or smoke else _historical(name, assets, uv[:-128])
    for label, spec in cfg["arms"].items():
        arm = spec["arch"]
        meta = rec["arms"][label]
        fp = SHA(Path(spec["packed"]).read_bytes()) if spec["packed"] else ""
        require(meta["spirv"] == n.pl.file_hash(folder/(label+".spv")) and meta["packed_sha"] == fp,
                "compute upload " + label)
        if arm not in refs:
            if arm in ARMS:
                raw = endpoints5(*unpack5(row[arm], arm), uv, arm)
            elif arm == FIXED:
                raw = n.bench.reference(n.NEW,items[arm],uv)
            else:
                raw = n.bench.reference(arm,items[arm],uv)
            refs[arm] = c.interpolate(raw, lods)
        values = np.fromfile(folder/(label+".f32"),"<f4").reshape(len(lods)+1,len(uv),9)
        if label.endswith("_raw"):
            meta.update(_raw_errors(values, refs[arm], mix))
        else:
            meta.update(n._check_readback(values,m.post(refs[arm]),mix))
            if score is not None:
                meta["historical"] = score(values)
    return rec


def verify_rd(rec, tags, name, far, smoke):
    n._device(rec, smoke)
    plan = _plan(tags, far, smoke)
    seq = plan["orders"]
    labels = set(seq[0])
    if far:
        labels.update(a+"_raw" for a in ARMS)
    require(not rec["skipped"] and set(rec["arms"]) == labels and
            all(rec[k] == v for k,v in plan.items()) and rec["random_uv_sha"] == _noise(smoke),
            "compute probes or queue changed")
    expected = [[i,j,arm] for i,row in enumerate(seq)
                for j in range(1,len(plan["patterns"])+1) for arm in row]
    require([r[:3] for r in rec["timings"]] == expected and
            all(len(r) == 4 and type(r[3]) is int and r[3]>0 for r in rec["timings"]),
            "invalid GPU timestamp sequence")
    for label, meta in rec["arms"].items():
        is_raw = label.endswith("_raw")
        arm = actual(label.removesuffix("_raw"))
        require(meta["shader_sha"] == SHA(shader(arm,plan["count"],far,is_raw).encode()) and
                n._hash(meta["spirv"]) and n._hash(meta["values_sha"]) and
                meta["uniform_bytes"] == UBO[arm] and 0 <= meta["mixed"] < 1e-4,
                "shader, UBO or mixed-lane mismatch " + label)
        packed = meta["packed_sha"]
        if arm in ARMS:
            require(n._hash(packed) and packed == rec["arms"][arm]["packed_sha"], "new UBO")
        elif arm == FIXED:
            require(packed == f6_refs()[name][1], "fixed F6 upload")
        else:
            require(packed == n._ubo(name,arm), "historical UBO")
        if not far and not smoke:
            z = meta["historical"]
            mse = np.asarray(z["mse"])
            require(mse.shape == (41,) and np.isfinite(mse).all() and 0 <= mse.min() <= mse.max() <= 1.00001
                    and z["uv"] == m.REFS["uv"]["exp028"] and 0 <= z["n0"] <= 180,
                    "historical UV readback metrics")
        if not is_raw:
            lo,hi = meta["normal"]
            require(.999 < lo <= hi < 1.001, "GPU normal length")
        for key in ("errors","wrap"):
            a = np.asarray(meta[key])
            require(a.shape == (len(plan["levels"]),3) and np.isfinite(a).all() and a.min() >= 0
                    and a[:,0].max() <= .005 and a[:,1].max() <= .025
                    and np.all(a[:,:2] <= a[:,2:] + 1e-12), "readback " + label + " " + key)
    require(rec["arms"][PURE] == rec["arms"][DUP], "A/A divergence")


@lru_cache(None)
def _noise(smoke):
    return SHA(n._random_uv(*((192,104) if smoke else n.MASK_SIZE)))


def _scene_plan(tags, step, smoke=False):
    if smoke:
        require(step == 0, "smoke scene has no screenshots")
        plan, paths, fov = n._scene_plan(256,144,0,True)
        return dict(plan, order=list(ARMS)), paths, fov
    screenshot = step == "images"
    w,h = n.IMAGE_SIZE if screenshot else n.MASK_SIZE
    # FBR-003's 180-frame camera path and 60-frame warmup are invariant to the arm list.
    plan, paths, fov = n._scene_plan(w,h,"images" if screenshot else 0,False)
    seq = [REF,*tags[:-1]] if screenshot else orders(tags)[step]
    return dict(plan, order=seq, step=step), paths, fov


def _scene(folder, godot, bank, gltf, tags, step, smoke=False):
    plan, paths, fov = _scene_plan(tags,step,smoke)
    names = ("floor",) if smoke else n.NAMES
    timed = step != "images"
    folder.mkdir(parents=True,exist_ok=True)
    specs, jobs = {}, []
    for label in plan["order"]:
        arm = actual(label)
        specs[arm] = dict(items=[bank[k][arm] for k in names], shader=shader(arm), bytes=UBO[arm])
        jobs.append(dict(label=label, arm=arm, prefix=len(names)))
        if not timed:
            (folder/label).mkdir(exist_ok=True)
    initial = jobs[0]["arm"]
    cfg = dict(bank=specs,jobs=jobs,mode=initial,arm=initial,materials=specs[initial]["items"],
               shader=specs[initial]["shader"],gltf=gltf,timing=timed,warm=plan["warm"],
               width=plan["size"][0],height=plan["size"][1],paths=paths,fov=fov)
    r = n._run(folder,godot,SCENE_QUEUE,cfg,smoke)
    require(r["size"] == plan["size"], "viewport dimensions")
    r.update(**plan, cameras={}, samples={}, changed={})
    if not timed:
        r["sse_rgb8"] = {}
    for label, run in r.pop("runs").items():
        r["changed"][label] = run["changed"]
        samples = r["samples"][label] = {}
        if not timed:
            r["sse_rgb8"][label] = {}
        for track in n.TRACKS:
            q = run["tracks"][track]
            key = signature(q["views"])
            require(q["effective_count"] == len(q["views"]) == plan["count"] and
                    r["cameras"].setdefault(track,key) == key, "effective cameras")
            if timed:
                samples[track] = q["times"]
            else:
                samples[track], r["sse_rgb8"][label][track] = n._screens(
                    folder,label,track,plan["size"],plan["count"])
    return r


def verify_scene(r, tags, step, computes, smoke=False):
    n._device(r,smoke)
    names = ("floor",) if smoke else n.NAMES
    plan = _scene_plan(tags,step,smoke)[0]
    labels = plan["order"]
    capture = step == "images"
    require(all(r[k] == v for k,v in plan.items()) and r["surfaces"] == 103 and not r["taa"]
            and r["scale"] == 1 and not r["vsync"] and not r["fps_limit"]
            and r["camera_lock"] == dict(camera=False,tree=False)
            and set(r["cameras"]) == set(n.TRACKS) and all(map(n._hash,r["cameras"].values()))
            and (smoke or r["cameras"] == (n.IMAGE_CAMERAS if capture else n._archive()["timing"]))
            and r["changed"] == dict.fromkeys(labels,sum(n._archive()["counts"][k] for k in names)) and set(r["samples"]) == set(labels)
            and set(r["bindings"]) == set(map(actual, labels)), "scene protocol")
    require(len(r["memory"]) == len(labels) * len(n.TRACKS) and
            all(set(x) == {"texture_bytes","buffer_bytes","video_bytes","engine_peak"} and
                all(np.isfinite(v) and v >= 0 for v in x.values()) for x in r["memory"]),
            "scene memory counters")
    for arm, row in r["bindings"].items():
        require(row["shader"] == SHA(shader(arm).encode()) and
                set(row["materials"]) == set(names), "scene shader/materials")
        for name, record in row["materials"].items():
            if arm in (*ARMS,FIXED):
                require(record["bound"] == {"atlas":[1024,1024,11,144]} and
                        record["index"] == p.TARGETS[name] and
                        record["surfaces"] == n._archive()["counts"][name] and
                        record["uniform_bytes"] == UBO[arm], "single BC7 scene descriptor")
            else:
                n._check_bound(name,arm,record)
            if arm not in (REF,DIRECT):
                require(record["packed_sha"] == computes[name]["main"]["arms"][arm]["packed_sha"],
                        "compute/spatial UBO mismatch")
    images_sha = {}
    for label, tracks in r["samples"].items():
        require(set(tracks) == set(n.TRACKS), "Sponza tracks")
        for key, data in tracks.items():
            if capture:
                sse = np.asarray(r["sse_rgb8"][label][key])
                require(len(set(data)) == len(data) == plan["count"] and all(map(n._hash,data)) and
                        sse.shape == (plan["count"],) and sse.dtype.kind in "iu" and
                        0 <= sse.min() <= sse.max() <= np.prod(plan["size"]) * 3 * 255**2 and
                        (sse.max() == 0 if label == REF else sse.min() > 0), "PNG/SSE mismatch")
                for i,h in enumerate(data):
                    images_sha[f"{label}-{key}-{i}.png"] = h
            else:
                q = np.asarray(data)
                require(q.shape == (plan["count"],3) and np.isfinite(q).all() and q.min() >= 0
                        and q[:,1].min() > 0, "invalid viewport GPU times")
    return images_sha


def _tags(controls, smoke):
    skip = controls["skipped"]
    if smoke:
        require(controls == dict(skipped={},rebuilt={}), "smoke has external model controls")
        return [*ARMS,DUP]
    require(set(skip) <= {B0,FIXED} and all(v and set(v) <= set(n.NAMES) for v in skip.values())
            and set(controls["rebuilt"]) == set(n.NAMES), "historical control list")
    for name, generated in controls["rebuilt"].items():
        require(set(generated) <= {REF,DIRECT}, "unexpected rebuilt control")
        old = n._archive()["materials"][name]
        for arm, item in generated.items():
            pins = old["reference"] if arm == REF else [r[0] for r in old["models"][DIRECT]["chains"]]
            require(len(item["chains"]) == 3 and all(map(n._hash,item["chains"])) and
                    item["identical"] is (item["chains"] == pins), "reconstructed image record")
    return [a for a in (DIRECT,B0,FIXED,*ARMS,DUP) if a not in skip]


def verify_log(log, blobs_sha, smoke):
    names = ("floor",) if smoke else n.NAMES
    require(log["smoke"] is smoke and set(log["compute"]) == set(blobs_sha) == set(names)
            and log["payloads"] == blobs_sha and log["assets"] == n.ASSETS_SHA
            and log["archive28"] == n.bench.RAW28 and log["archive4"] == FBR4_MANIFEST,
            "native population or archives")
    tags = _tags(log["controls"], smoke)
    require(log["arms"] == tags and log["fixed"] == (
        {k:t[0] for k,t in f6_refs().items()} if FIXED in tags else {}), "native arm order")
    gpu = log["compute"]["floor"]["main"]["gpu"]
    if not smoke or n.platform.system() == "Windows":
        require(isinstance(gpu,str) and "5060 ti" in gpu.lower(), "select the RTX 5060 Ti for Godot Vulkan")
    for name, pair in log["compute"].items():
        require(set(pair) == {"main","far"} and set(blobs_sha[name]) == set(ARMS)
                and all(map(n._hash,blobs_sha[name].values())), "paired native controls")
        for key, rec in pair.items():
            require(rec["gpu"] == gpu and rec["name"] == name and rec["models"] == blobs_sha[name],
                    "wrong timed model")
            verify_rd(rec,tags,name,key=="far",smoke)
        for arm in ARMS:
            require(pair["main"]["arms"][arm]["packed_sha"] == pair["far"]["arms"][arm]["packed_sha"],
                    "wrong far upload")
    steps = [0] if smoke else ["images",*range(len(orders(tags)))]
    require(len(log["scenes"]) == len(steps), "missing replays")
    images_sha = {}
    for step,r in zip(steps,log["scenes"]):
        require(r["gpu"] == gpu, "scene device")
        images_sha.update(verify_scene(r,tags,step,log["compute"],smoke))
    return images_sha


def run(folder, blobs, assets, godot, models28, fbr4, smoke, emit=print):
    """Resume by completed Godot process. Images live outside the transient staging tree."""
    names = ("floor",) if smoke else n.NAMES
    require(set(blobs) == set(names) and all(set(x) == set(ARMS) for x in blobs.values()),
            "missing model pairs")
    payloads = {k:{a:SHA(v) for a,v in row.items()} for k,row in blobs.items()}
    folder, assets = Path(folder).resolve(), Path(assets).resolve()
    godot = n.fbr_gpu.executable(godot)
    gltf = n._assets(assets)
    folder.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=folder,ignore_cleanup_errors=True) as temp:
        bank, controls = prepare(Path(temp),blobs,assets,models28,fbr4,smoke,emit)
        tags = _tags(controls,smoke)
        log = dict(smoke=smoke, payloads=payloads, arms=tags, controls=controls, assets=n.ASSETS_SHA,
                   archive28=n.bench.RAW28, archive4=FBR4_MANIFEST, compute={}, scenes=[],
                   fixed={k:t[0] for k,t in f6_refs().items()} if FIXED in tags else {})
        identity = signature([log,p.code(),p.normhash(Path(__file__)),p.normhash(PC/"fbr005/common5.py")])
        # Changed optional baseline availability must never reuse mismatched queues.
        folder = folder / identity[:16]
        def cached(k, make):
            return p.prev.old.cached(folder/(k+".json"),signature([identity,k]),make)

        for i,name in enumerate(names,1):
            emit(f"Vulkan {i}/{len(names)} {name} {' '.join(tags)}")
            pair = log["compute"][name] = {}
            for key in ("main","far"):
                far = key == "far"
                task = f"{key}-{name}"
                plan = _plan(tags,far,smoke)
                def probe():
                    z = _rd(folder/task,godot,bank[name],blobs[name],plan,far,smoke,name,assets)
                    z.update(name=name,models=payloads[name])
                    verify_rd(z,tags,name,far,smoke)
                    return z
                rec = pair[key] = cached(task,probe)
                verify_rd(rec,tags,name,far,smoke)
                for arm in ARMS:
                    require(rec["arms"][arm]["packed_sha"] == SHA(pack(blobs[name][arm],arm)),
                            "wrong staged head")
        steps = [0] if smoke else ["images",*range(len(orders(tags)))]
        for step in steps:
            emit("Spatial shader smoke: floor" if smoke else f"Sponza {step} 21 materials, 88 surfaces")
            task = "scene-"+str(step)
            def replay():
                r = _scene(folder/task,godot,bank,gltf,tags,step,smoke)
                verify_scene(r,tags,step,log["compute"],smoke)
                return r
            log["scenes"].append(cached(task,replay))
    checks = verify_log(log,payloads,smoke)
    screens = {}
    for filename,digest in checks.items():
        arm, leaf = filename.split("-",1)
        path = folder/"scene-images"/arm/leaf
        require(n.pl.file_hash(path) == digest, "image cache " + filename)
        screens[filename] = path
    return log, screens
