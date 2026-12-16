"""All BC7 quality probes use real GL textures. Timers cover compute dispatch only."""
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch

from ntc_lab.exp011b_inputs import progress
from ntc_lab.exp012_bench import _timings
from ntc_lab.exp012_gl import GL
from models016 import HEADS, Head, expected_params

SHADER = Path(__file__).with_name("decoder016.comp")
SCENES = ("lod_0.0", "lod_0.5", "lod_1.5", "ramp", "mixed_50", "random_uv")
# _timings prepares every program before dispatching in random order. UBO
# bindings are context state, so simultaneously timed variants need unique slots.
SLOTS = {label: i for i, label in enumerate(f"{arch}/{name}" for arch in HEADS for name in HEADS[arch])}
CHANNELS = (9, 10)


def parameter_block(head):
    """FP16 deployment values expanded to dense FP32 vec4s for the shader."""
    p = head.packed().float().numpy()
    if len(p) != expected_params(head.name, head.channels) or not np.isfinite(p).all():
        raise ValueError(f"Bad parameter buffer {head.name}/{head.channels}")
    return p.tobytes() + bytes(-p.nbytes % 16)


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
        self.buffers = {}

    def program(self, variant, mode="full"):
        h = variant.head
        key = variant.label, h.channels, mode
        slot = SLOTS[variant.label]
        data = parameter_block(h)
        if key not in self.programs:
            count = expected_params(h.name, h.channels)
            flags = [f"C {h.channels}", f"NP {count}", f"H {h.hidden}", f"R {h.rank}",
                     f"PARAM_SLOT {slot}",
                     f"GROUPS {h.groups}", f"IN_DIM {h.input_dim}", h.name.upper()]
            if variant.arch == "B0":
                flags.append("DUAL")
            if h.name.endswith("_lod"):
                flags.append("LOD_INPUT")
            if mode == "check":
                flags.append("CHECK")
            header = "\n".join("#define " + s for s in flags)
            try:
                self.programs[key] = self.ctx.compute_shader(
                    self.source.replace("#version 430", "#version 430\n" + header, 1))
            except Exception as exc:
                raise RuntimeError(f"GLSL compile/link failed for {key}, NP={count}, UBO slot={slot}") from exc
            self.buffers[key] = self.ctx.buffer(reserve=len(data))
        buf = self.buffers[key]
        buf.write(data)
        buf.bind_to_uniform_block(slot)
        return self.programs[key]

    @torch.no_grad()
    def preflight(self, texture):
        """Compile and dispatch every program before training, including 10-channel Metal."""
        if len(SLOTS) > self.ctx.info["GL_MAX_UNIFORM_BUFFER_BINDINGS"]:
            raise RuntimeError("Not enough UBO binding points for paired timings")
        total = 0
        with ExitStack() as stack:
            probe = self.ctx.buffer(np.array([.5, .5, 1.5, 0], dtype=np.float32).tobytes())
            stack.callback(probe.release)
            probe.bind_to_storage_buffer(1)
            output = self.ctx.buffer(reserve=4 * max(CHANNELS))
            stack.callback(output.release)
            output.bind_to_storage_buffer(0)
            for c in CHANNELS:
                for mode in ("check", "full"):
                    progress(f"GLSL preflight {mode}, {c} channels, {len(SLOTS)} programs")
                    pending = []
                    for label, slot in SLOTS.items():
                        arch, name = label.split("/")
                        head = Head(name, c)
                        bias = head.out if head.hidden else head.b
                        bias[..., 3:5] = .5
                        bias[..., 5] = 1.
                        # Distinct, exactly representable output near the end of each UBO.
                        bias[..., -1] = (slot + 1) / 32
                        shader = self.program(Variant(arch, None, head), mode)
                        shader["width"].value = shader["count"].value = 1
                        if mode == "full":
                            shader["fixedLod"].value = 1.5
                            shader["pattern"].value = 0
                        target = bias.detach().reshape(-1, c)[0].numpy()
                        if mode == "full":
                            target = np.array([target @ np.arange(1, c + 1)])
                        pending.append((label, shader, target))
                    # Match the timer's prepare-all, dispatch-later order. A shared
                    # binding would now give every program the last model's weights.
                    for label, shader, target in reversed(pending):
                        self.bind([texture, texture] if label.startswith("B0/") else [texture], mode)
                        shader.run(1, 1)
                        self.ctx.memory_barrier()
                        y = np.frombuffer(output.read(size=4*len(target)), np.float32)
                        if not np.allclose(y, target, rtol=0, atol=1e-5):
                            raise ValueError(f"UBO check failed {label}/{c}/{mode}: {y} vs {target}")
                        total += 1
        progress(f"GLSL PREFLIGHT PASSED: {total} programs (std140 vec4)")
        return total

    def close(self):
        for buf in self.buffers.values():
            buf.release()
        super().close()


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
