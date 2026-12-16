"""Collect paired EXP-016 measurements. No commits, plots or uploads."""
from __future__ import annotations

from contextlib import ExitStack
from importlib.metadata import version
import math
import pickle
import platform
import time

import numpy as np
import torch

import run_exp015 as ref
from ntc_lab.exp011b_inputs import progress, report_waits
from models016 import HEADS, PAIRED, Trainable, chains, features, fit_head, variants as plan
from gl016 import Device, Variant, bench
from records016 import (WORK, DEST, TABLES, protocol, source_hashes, check, publish,
                        verify, previous, input_hash, grid_id, key_id)


def backbone(mat, arch, opts, prior, work, key):
    """Reuse only float grids matching the archived per-mip bytes, never ASTC or an old refit."""
    model = ref.make_model(arch, mat.width, mat.num_channels)
    path = ref.WORK / "full/checkpoints" / mat.name / arch / "float.pt"
    orig = "reconstructed"
    if prior and path.is_file():
        try:
            old = torch.load(path, map_location="cpu", weights_only=True)
            if old["complete"] and old["spec"]["material"] == mat.name and old["spec"]["arch"] == arch:
                model.load_state_dict(old["weights"], strict=True)
                if float_levels(model, arch) == prior["levels"][arch+"/float"]:
                    orig = "exp015"
        except (KeyError, RuntimeError, ValueError, EOFError, OSError, pickle.UnpicklingError) as err:
            progress(f"Cannot reuse {path.name}: {err}")
    if orig == "reconstructed":
        model = ref.make_model(arch, mat.width, mat.num_channels)
        progress(f"{mat.name}/{arch}: no matching EXP-015 grids, using local reconstruction")
        ref.train_stage(model, mat, work/"base", "float", key, opts["train"])
    else:
        progress(f"{mat.name}/{arch}: EXP-015 float grid hashes matched")
    return model.to(opts["device"]).eval().requires_grad_(False), orig


def float_levels(model, arch):
    return [ref.level_record(str(i), j, len(g), "float", g.tobytes())
            for i, chain in enumerate(ref.grids(model, arch)) for j, g in enumerate(chain)]


def samples(mat, opts, prior):
    dev = opts["device"]
    phys = [ref.raw_to_physical_tensor(g, mat)
            for g in ref.build_physical_gt_mip_chain(mat, device=torch.device(dev))]
    a = ref.protocol_uv_seed(mat.name, 20260911, "exp011-fit")
    b = ref.protocol_uv_seed(mat.name, 20260915, "test")
    fit = ref.make_random_uv(opts["fit_count"], a, dev)
    uv = ref.make_random_uv(opts["test_draw"], b, dev)[:opts["test_count"]]
    info = dict(tensor_sha256=input_hash(mat), channels=mat.num_channels, maps=ref.get_property_slices(mat),
                fit_seed=a, test_seed=b, fit_sha256=ref.tensor_hash(fit), test_sha256=ref.tensor_hash(uv),
                backbones={}, payloads={})
    if prior:
        for name in ("tensor_sha256", "fit_seed", "test_seed", "channels"):
            check(info[name] == prior[name], "Changed EXP-015 input "+name)
    # Verify disjoint coordinate pairs without depending on CUDA sort order.
    check(not set(map(tuple, fit.cpu().tolist())).intersection(map(tuple, uv.cpu().tolist())), "UV overlap")
    target = torch.stack([ref.sample_gt_lod(phys, fit, float(i), mat) for i in range(6)])
    truth = torch.stack([ref.sample_gt_lod(phys, uv, lod, mat) for lod in ref.LODS])
    return info, fit, target, uv, truth


def endpoints(model, arch, uv):
    return torch.stack([features(arch, chains(model, arch), uv, j) for j in range(6)])


@torch.no_grad()
def evaluate(gpu, mat, v, textures, blocks, stage, uv, truth, data, info, training=None):
    head = v.head
    tag = dict(material=mat.name, arch=v.arch, head=head.name, stage=stage)
    total = len(list(plan())) * (len(ref.MATERIALS) if mat.name in ref.MATERIALS else 1)
    progress(f"Model {len(data['models'])+1}/{total} {mat.name}/{v.label}/{stage}: checking 41 LODs")
    x = endpoints(v.model, v.arch, uv)
    raw = torch.stack([head(z, i) for i, z in enumerate(x)])
    arr = gpu.check(v, textures, ref.probes(uv))
    gl = torch.from_numpy(arr).to(uv.device).reshape_as(truth)
    pred = torch.stack([ref.apply_decoder_postprocess(
        torch.lerp(raw[i//8], raw[min(5, i//8+1)], (i%8)/8), mat) for i in range(41)])
    check(torch.isfinite(pred).all() and torch.isfinite(gl).all(), "Non-finite output")
    packed = head.packed()
    net, size = sum(b["size"] for b in blocks), packed.numel()*2
    ph = grid_id(blocks)
    info["payloads"][ph] = blocks
    data["models"].append(dict(**tag, feature_bytes=net, params_bytes=size,
        bpp=8*(net+size)/mat.width**2, payload_hash=ph, decoder_hash=ref.tensor_hash(packed),
        initial_head=ref.tensor_hash(packed) if training is None else training["initial_head"],
        pre_grid=info["backbones"][v.arch]["float_id"] if training is None else training["pre_grid"],
        train_s=0 if training is None else training["train_s"],
        refit_s=0 if training is None else training["refit_s"]))
    # All endpoint comparisons use the same UV. Keep per-LOD step energies for R.
    props = ref.get_property_slices(mat)
    for j, lod in enumerate(ref.LODS):
        target, p = truth[j], pred[j]
        err = (gl[j]-p).abs()
        mae, p99 = err.mean().item(), err.quantile(.99).item()
        ref.check_error(mae, p99)
        m = ref.metrics_from_preds(p, target, mat, props)
        a, b = None, None
        if j:
            dy = target - truth[j-1]
            a = dy.square().mean().item()
            b = (p - pred[j-1] - dy).square().mean().item()
        data["quality"].append(dict(**tag, lod=lod, mse=m.pop("mse_channel"), psnr=m.pop("psnr_channel"),
            gl_mae=mae, gl_p99=p99, gl_psnr=-10*math.log10(max(1e-12,(gl[j]-target).square().mean().item())),
            step_gt_mse=a, step_error_mse=b, **m))
    for j in (0, 2, 4):
        for attr, (lo, hi) in {"all":(0, mat.num_channels), **props}.items():
            p, q, a, b = [t[:, lo:hi].double() for t in
                          (pred[8*j], pred[8*j+8], truth[8*j], truth[8*j+8])]
            m = (.5*((p-a)+(q-b))).square().mean().item()
            d = ((q-p)-(b-a)).square().mean().item()
            gt = (b-a).square().mean().item()
            e = .5*((p-a).square().mean()+(q-b).square().mean()).item()
            data["pairs"].append(dict(**tag, start=j, attribute=attr, endpoint_mse=e,
                mean_mse=m, delta_gt=gt, delta_error=d, residual=e-m-.25*d))
    # Independent GL probes immediately on either side of every interior integer.
    epsilon = 1/1024
    n = min(128, len(uv))
    probes = np.zeros((4, 3, n, 4), dtype=np.float32)
    probes[..., :2] = uv[:n].cpu().numpy()
    probes[..., 2] = np.arange(1,5)[:,None,None] + np.array([-epsilon,0,epsilon])[None,:,None]
    near = gpu.check(v, textures, probes.reshape(-1,4)).reshape(4,3,n,-1)
    for j, (left, center, right) in enumerate(near, 1):
        local = torch.stack([raw[j,:n].lerp(raw[k,:n], epsilon) for k in (j-1,j,j+1)])
        ref_near = ref.apply_decoder_postprocess(local, mat).cpu().numpy()
        error = np.abs(near[j-1]-ref_near)
        mae, p99 = float(error.mean()), float(np.quantile(error, .99))
        ref.check_error(mae,p99)
        data["boundary"].append(dict(**tag, lod=j, epsilon=epsilon, mae=mae, p99=p99,
            left_mse=float(np.square(left-center).mean()), right_mse=float(np.square(right-center).mean())))


def paired(mat, arch, head, base, key, opts, work, gpu, info, data, uv, truth):
    for stage in ("locked", "joint"):
        progress(f"{mat.name}/{arch}/{head.name}/{stage}: adapt then refit BC7")
        is_joint = stage == "joint"
        folder = work/stage
        candidate = Trainable(base, arch, head, is_joint)
        spec = dict(key, stage=stage, initial_head=ref.tensor_hash(head.packed()))
        tr = ref.train_stage(candidate, mat, folder, "adapt", spec, opts["adapt"])
        adapted = candidate.copy_into(base)
        pre = grid_id(float_levels(adapted, arch))
        check((pre != key["base_id"]) == is_joint, "Grid update mismatch")
        with ExitStack() as stack:
            decoded, tex, blocks = ref.upload_features(adapted, arch, "bc7", gpu, stack)
            final = Trainable(decoded, arch, candidate.head, False)
            expected = grid_id(blocks)
            frozen = ref.grid_hash(decoded, arch)
            tune = ref.train_stage(final, mat, folder, "refit", dict(spec, payload=expected,
                                   before=ref.tensor_hash(candidate.head.packed())), opts["refit"])
            check(ref.grid_hash(final.copy_into(decoded), arch) == frozen, "BC7 refit modified grids")
            variant = Variant(arch, decoded, final.head.deployed())
            record = dict(initial_head=spec["initial_head"], pre_grid=pre,
                          train_s=tr["train_s"], refit_s=tune["train_s"])
            evaluate(gpu, mat, variant, tex, blocks, stage, uv, truth, data, info, record)


def collect(mat, gpu, opts, prior, work, session, data):
    info, fit, y, uv, truth = samples(mat, opts, prior)
    variants, bindings = {}, {}
    with ExitStack() as frozen:
        for arch, names in HEADS.items():
            folder = work/mat.name/arch
            spec = dict(session=session, material=mat.name, arch=arch, tensor=info["tensor_sha256"])
            base, src = backbone(mat, arch, opts, prior, folder, spec)
            levels = float_levels(base, arch)
            decoded, tex, blocks = ref.upload_features(base, arch, "bc7", gpu, frozen)
            base_id = grid_id(levels)
            info["backbones"][arch] = dict(source=src, float_id=base_id,
                float_levels=levels, frozen_payload=grid_id(blocks))
            x = endpoints(decoded, arch, fit).detach()
            for name in names:
                key = dict(spec, head=name, base_id=base_id, bc7=grid_id(blocks),
                           fit=info["fit_sha256"])
                head = fit_head(name, x, y, opts["mlp"], folder/name/"fit.pt", key)
                v = Variant(arch, decoded, head.deployed())
                variants[v.label], bindings[v.label] = v, tex
                evaluate(gpu, mat, v, tex, blocks, "frozen", uv, truth, data, info)
                if name in PAIRED[arch]:
                    paired(mat, arch, head, base, key, opts, folder/name, gpu, info, data, uv, truth)
        if uv.is_cuda:
            torch.cuda.synchronize()
        data["timings"].extend(bench(gpu, mat, opts["timing"], variants, bindings))
    return info


def run(args):
    smoke = args.smoke or getattr(args, "action", "") == "smoke"
    args.smoke = smoke
    args.pbr_root = (args.pbr_root or ref.EXP009Config.load().pbr_root).resolve()
    if not smoke and DEST.exists() and any(DEST.iterdir()):
        progress(f"Existing data, verifying without overwriting: {verify(DEST, False)}")
        return 0
    if smoke:
        torch.set_num_threads(1)
    else:
        check(ref.git("branch","--show-current") == "pc", "Use the pc branch")
        check(torch.cuda.is_available(), "CUDA PyTorch required for formal runs")
        torch.cuda.init()
    opts = protocol(smoke)
    start = time.monotonic()
    prior = previous() if not smoke else {}
    meta = dict(experiment="EXP-016", smoke=smoke, protocol=opts, source_sha256=source_hashes(),
                versions={k:version(k) for k in ("torch","numpy","moderngl","PyOpenGL",
                                                "ispc-texcomp","texture2ddecoder")},
                cuda_gpu=None if smoke else torch.cuda.get_device_name())
    session = key_id(meta)
    work = WORK/("smoke" if smoke else "full")/session[:16]
    with report_waits():
        progress("Checking GL 4.3, BC7 and source materials")
        gpu = Device(smoke)
        try:
            progress(f"OpenGL {gpu.info['GL_RENDERER']} | CUDA {meta['cuda_gpu'] or 'off (smoke)'}")
            if not smoke:
                check("nvidia" in gpu.info["GL_VENDOR"].lower(), "Select NVIDIA OpenGL")
            with ExitStack() as tmp:
                tex = ref.Texture(gpu, [np.zeros((4,4,4), dtype=np.uint8)], "bc7_reencoded")
                tmp.callback(tex.close)
                gpu.info["shader_preflight"] = gpu.preflight(tex)
            materials = []
            for name in (("synthetic_mat",) if smoke else ref.MATERIALS):
                mat = ref._material(args, name)
                check(mat.width == mat.height == opts["size"] and mat.name == name, "Bad material")
                if not smoke:
                    check(input_hash(mat) == prior[name]["tensor_sha256"], "Source differs from EXP-015: "+name)
                materials.append(mat)
            if getattr(args, "action", "") == "check":
                progress("CHECK PASSED")
                return 0
            info = dict(**meta, started_utc=ref.now(), revision="smoke" if smoke else ref.git("rev-parse","HEAD"),
                        platform=platform.system(), python=platform.python_version(), materials={},
                        gl={k:v for k,v in gpu.info.items() if k.startswith("GL_")
                            or k in ("software", "timestamp_bits", "shader_preflight")})
            data = {k:[] for k in TABLES}
            progress(f"Local cache {work}")
            for mat in materials:
                info["materials"][mat.name] = collect(mat, gpu, opts, prior.get(mat.name),
                                                      work, session, data)
            info.update(finished_utc=ref.now(), invocation_seconds=round(time.monotonic()-start,3))
            publish(work, info, data)
        finally:
            gpu.close()
    return 0
