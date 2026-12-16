"""OpenGL programs and deployment checks for the EXP-014 fixed-role experiment."""

from __future__ import annotations

from contextlib import ExitStack
import copy
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .codecs.astc_codec import OfficialASTCCodec
from .exp009_eval import get_property_slices, metrics_from_preds, sample_gt_lod
from .exp011b_inputs import progress
from .exp012_bench import check_error
from .exp012_gl import GL, Texture
from .exp012_models import pyramids
from .exp014_models import Candidate, make_model
from .models.fntc import uint8_to_feature_np

SHADER = Path(__file__).with_name("exp014.comp")
ASTC = "astc6x6_reencoded"
LODS = [i / 8 for i in range(41)]


class Device(GL):
    def __init__(self, *, smoke):
        super().__init__(smoke=smoke)
        self.source = SHADER.read_text(encoding="utf-8")

    def program(self, variant, mode="full"):
        m = variant.model
        flags = [f"CHANNELS {m.W.shape[0]}"]
        if variant.name == "B0":
            flags.append("DUAL")
        elif variant.name in ("D1", "D1_bias"):
            flags.append("FIXED_ROLE")
            if variant.name == "D1_bias":
                flags.extend(["PER_LOD", f"LEVELS {len(m.b_indep)}"])
        elif variant.name == "G2_beta":
            flags.append("BETA")
        elif variant.name != "G2":
            raise ValueError(variant.name)
        if mode in ("check", "sample_only"):
            flags.append(mode.upper())
        elif mode != "full":
            raise ValueError(mode)
        key = tuple(flags)
        if key not in self.programs:
            header = "\n".join("#define " + f for f in flags)
            src = self.source.replace("#version 430", "#version 430\n" + header, 1)
            self.programs[key] = self.ctx.compute_shader(src)
        p = self.programs[key]
        if mode != "sample_only":
            values = {"wa": m.W[:, :4], "wb": m.W[:, 4:]}
            if "PER_LOD" in flags:
                values["perLevel"] = m.b_indep
            else:
                values["bias"] = m.b
            for name, tensor in values.items():
                p[name].write(tensor.detach().contiguous().cpu().numpy().tobytes())
        if "BETA" in flags:
            p["beta"].value = variant.beta
        return p


class SoftwareASTC:
    """Complete ASTC file round trip for quality only. No GL binding or timing."""

    def __init__(self, chain):
        codec = OfficialASTCCodec(block="6x6", quality="medium")
        self.decoded, self.size = [], 0
        digest = sha256()
        for grid in chain:
            blob = codec.encode_rgba_to_bytes(grid)
            self.size += len(blob) - 16
            digest.update(blob[16:])
            self.decoded.append(uint8_to_feature_np(codec.decode_bytes_to_rgba(blob)))
        self.digest = digest.hexdigest()


def bind_models(gpu, stack, variants, fmt, software):
    result = {}
    for label, v in variants.items():
        if label == "G2_beta":
            result[label] = result["G2"]
            continue
        result[label] = []
        for chain in pyramids(v.model):
            if software:
                if fmt != ASTC:
                    raise ValueError("Only ASTC has a software fallback")
                tex = SoftwareASTC(chain)
            else:
                tex = Texture(gpu, chain, fmt)
                stack.callback(tex.close)
            result[label].append(tex)
    return result


def probes(uv):
    p = np.zeros((len(LODS), len(uv), 4), dtype=np.float32)
    p[:, :, :2] = uv.cpu().numpy()
    p[:, :, 2] = np.asarray(LODS)[:, None]
    return p.reshape(-1, 4)


@torch.no_grad()
def check_d1(gpu):
    """Catch wrong parity, per-LOD uniforms and tail handling before training."""
    uv = torch.rand((64, 2), generator=torch.Generator().manual_seed(18))
    from .exp009_tasks0_1 import _make_tiny_material
    mat = _make_tiny_material(32)
    for name in ("D1", "D1_bias"):
        m = make_model(name, 32, mat.num_channels)
        if name == "D1_bias":
            m.b_indep.copy_(torch.linspace(.15, .85, m.b_indep.numel()).view_as(m.b_indep))
            # Avoid near-zero normals amplifying filtering roundoff in this synthetic probe.
            m.b_indep[:, 5] = .9
        else:
            m.b.fill_(.35)
        v = Candidate(name, m)
        with ExitStack() as stack:
            tex = bind_models(gpu, stack, {name: v}, "rgba8", False)[name]
            m.load_grids_np(tex[0].decoded)
            result = gpu.check(v, tex, probes(uv)).reshape(len(LODS), len(uv), -1)
            for lod, predicted in zip(LODS, result):
                # Independent reference explicitly decodes both integer endpoints.
                target = m.forward_lod(uv, lod, mat, use_merged_fast_path=False)
                err = np.abs(predicted - target.numpy())
                check_error(float(err.mean()), float(np.quantile(err, .99)))
            gpu.program(v)
            if name == "D1":
                gpu.program(v, "sample_only")
        progress(f"{name} 41-LOD shader check passed")


@torch.no_grad()
def quality(gpu, prepared, bindings, fmt, software):
    mat, physical, uv, variants, _ = prepared
    coords = probes(uv)
    slices = get_property_slices(mat)
    gt = [sample_gt_lod(physical, uv, lod, mat) for lod in LODS]
    rows, models = [], []
    for label, v in variants.items():
        tex = bindings[label]
        tags = dict(material=mat.name, format=fmt, variant=label,
                    backend="astcenc_reference" if software else "gl")
        progress(f"{mat.name}/{fmt}/{label} {tags['backend']} quality: {len(LODS)} x {len(uv)}")
        ref = copy.deepcopy(v.model)
        if label == "B0":
            ref.load_pyrs_np(*(t.decoded for t in tex))
        else:
            ref.load_grids_np(tex[0].decoded)
        if not software:
            out = gpu.check(v, tex, coords).reshape(len(LODS), len(uv), mat.num_channels)
            if not np.isfinite(out).all():
                raise FloatingPointError(f"GL returned non-finite output for {tags}")
        payload = sum(t.size for t in tex)
        models.append(dict(**tags, textures=len(tex), feature_bytes=payload,
                           params_bytes=v.params_bytes, bpp=8*(payload+v.params_bytes)/mat.width**2,
                           beta12=v.beta[0], beta34=v.beta[1],
                           texture_sha256="+".join(t.digest for t in tex)))
        for i, lod in enumerate(LODS):
            if label.startswith("D1"):
                expected = ref.forward_lod(uv, lod, mat, use_merged_fast_path=False)
            else:
                expected = ref.forward_lod(uv, v.adjusted_lod(lod), mat)
            mae = p99 = worst = None
            pred = expected
            if not software:
                pred = torch.from_numpy(out[i]).to(uv.device)
                err = (pred - expected).abs().cpu().numpy()
                mae, p99, worst = float(err.mean()), float(np.quantile(err, .99)), float(err.max())
                check_error(mae, p99)
            score = metrics_from_preds(pred, gt[i], mat, slices)
            change = error = None
            if i:
                target_step = gt[i] - gt[i-1]
                change = target_step.square().mean().item()
                error = (pred - last - target_step).square().mean().item()
            last = pred
            rows.append(dict(**tags, lod=lod, uv=len(uv), mae=mae, p99=p99, max_abs=worst,
                             psnr=score["psnr_channel"], mse=score["mse_channel"],
                             normal_deg=score["normal_ang_mean"], normal_p95=score["normal_ang_p95"],
                             albedo_psnr=score["albedo_psnr"], roughness_psnr=score["roughness_psnr"],
                             step_gt_mse=change, step_error_mse=error))
    if uv.is_cuda:
        torch.cuda.synchronize()
    return rows, models
