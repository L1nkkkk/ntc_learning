"""All BC7 quality probes use real GL textures. Timers cover compute dispatch only."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from ntc_lab.exp011b_inputs import progress
from ntc_lab.exp012_bench import _timings
from ntc_lab.exp012_gl import GL
from models016 import Head, expected_params

SHADER = Path(__file__).with_name("decoder016.comp")
SCENES = ("lod_0.0", "lod_0.5", "lod_1.5", "ramp", "mixed_50", "random_uv")


@dataclass
class Variant:
    arch: str
    model: object  # EXP-012.check uses the original channel count
    head: Head

    @property
    def label(self):
        return self.arch + "/" + self.head.name


class Device(GL):
    def __init__(self, smoke):
        super().__init__(smoke=smoke)
        self.source = SHADER.read_text(encoding="utf-8")

    def program(self, variant, mode="full"):
        h = variant.head
        key = variant.label, h.channels, mode
        p = h.packed().float().numpy()
        if len(p) != expected_params(h.name, h.channels) or not np.isfinite(p).all():
            raise ValueError(f"Bad parameter buffer {key}")
        if key not in self.programs:
            flags = [f"C {h.channels}", f"NP {len(p)}", f"H {h.hidden}", f"R {h.rank}",
                     f"GROUPS {h.groups}", f"IN_DIM {h.input_dim}", h.name.upper()]
            if variant.arch == "B0":
                flags.append("DUAL")
            if h.name.endswith("_lod"):
                flags.append("LOD_INPUT")
            if mode == "check":
                flags.append("CHECK")
            header = "\n".join("#define " + s for s in flags)
            self.programs[key] = self.ctx.compute_shader(
                self.source.replace("#version 430", "#version 430\n" + header, 1))
        shader = self.programs[key]
        shader["P"].write(p.tobytes())
        return shader


def bench(gpu, mat, opts, variants, bindings):
    rows = []
    w, h = opts["size"]
    if len(variants) > len(gpu.queries)//2:
        raise ValueError("Too many variants for the paired timestamp pool")
    y = gpu.ctx.buffer(reserve=w*h*4)
    try:
        cases = [(key, "full") for key in variants]
        for scene in SCENES:
            progress(f"{mat.name} frozen BC7 timers {scene} {w}x{h}")
            job = ("frozen", w, h, scene, mat.width, cases)
            rows.extend(_timings(gpu, opts, mat, "bc7", variants, bindings, y, job))
    finally:
        y.release()
    return rows
