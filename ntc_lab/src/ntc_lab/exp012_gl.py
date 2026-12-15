"""Desktop OpenGL 4.3 compute, explicit texture formats and GPU timestamp pairs."""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import sys

import numpy as np

from .codecs.astc_codec import OfficialASTCCodec
from .models.fntc import uint8_to_feature_np

SHADER = Path(__file__).with_name("exp012.comp")
FORMAT = {"rgba8": 0x8058, "bc7_reencoded": 0x8E8C, "astc6x6_reencoded": 0x93B4}
SOFTWARE = ("llvmpipe", "swiftshader", "softpipe", "software", "gdi generic", "basic render")


def encode(rgba, fmt):
    if fmt == "rgba8":
        return rgba.tobytes()
    if fmt == "bc7_reencoded":
        import ispc_texcomp as bc
        h, w = rgba.shape[:2]
        # ISPC requires whole blocks, including at the 1x1/2x2 mip tail.
        pad = np.pad(rgba, ((0, -h % 4), (0, -w % 4), (0, 0)), mode="edge")
        surface = bc.RGBASurface(pad.tobytes(), pad.shape[1], pad.shape[0])
        return bc.compress_blocks_bc7(surface, bc.BC7EncSettings.from_profile("alpha_fast"))
    if fmt == "astc6x6_reencoded":
        blob = OfficialASTCCodec(block="6x6", quality="medium").encode_rgba_to_bytes(rgba)
        return blob[16:]
    raise ValueError(fmt)


class Texture:
    def __init__(self, gpu, chain, fmt, *, readback=True):
        g = gpu.gl
        self.gl = g
        self.handle = int(g.glGenTextures(1))
        self.decoded, self.size = [], 0
        self.side = len(chain[0])
        sha = hashlib.sha256()
        target = g.GL_TEXTURE_2D
        self.bind(0)
        for key, val in [(g.GL_TEXTURE_MIN_FILTER, g.GL_LINEAR_MIPMAP_NEAREST),
                         (g.GL_TEXTURE_MAG_FILTER, g.GL_LINEAR),
                         (g.GL_TEXTURE_WRAP_S, g.GL_REPEAT), (g.GL_TEXTURE_WRAP_T, g.GL_REPEAT),
                         (g.GL_TEXTURE_MAX_LEVEL, len(chain) - 1)]:
            g.glTexParameteri(target, key, val)
        for j, rgba in enumerate(chain):
            h, w = rgba.shape[:2]
            buf = encode(rgba, fmt)
            self.size += len(buf)
            sha.update(buf)
            if fmt == "rgba8":
                g.glTexImage2D(target, j, FORMAT[fmt], w, h, 0, g.GL_RGBA, g.GL_UNSIGNED_BYTE, buf)
            else:
                block = 4 if fmt == "bc7_reencoded" else 6
                if len(buf) != 16 * ((w + block - 1) // block) * ((h + block - 1) // block):
                    raise ValueError(f"Unexpected {fmt} byte count at mip {j}")
                gpu.compressed(target, j, FORMAT[fmt], w, h, 0, len(buf), buf)
            if (int(g.glGetTexLevelParameteriv(target, j, g.GL_TEXTURE_INTERNAL_FORMAT)) != FORMAT[fmt]
                    or bool(g.glGetTexLevelParameteriv(target, j, g.GL_TEXTURE_COMPRESSED)) != (fmt != "rgba8")):
                raise RuntimeError(f"GL rejected {fmt} mip {j}")
            if readback:
                pixels = np.empty((h, w, 4), dtype=np.uint8)
                g.glGetTexImage(target, j, g.GL_RGBA, g.GL_UNSIGNED_BYTE, pixels)
                if fmt == "rgba8" and not np.array_equal(pixels, rgba):
                    raise ValueError(f"RGBA8 readback mismatch at mip {j}")
                self.decoded.append(uint8_to_feature_np(pixels))
        self.digest = sha.hexdigest()

    def bind(self, unit):
        g = self.gl
        g.glActiveTexture(g.GL_TEXTURE0 + unit)
        g.glBindTexture(g.GL_TEXTURE_2D, self.handle)

    def close(self):
        self.gl.glDeleteTextures([self.handle])


class GL:
    def __init__(self, *, smoke):
        linux = sys.platform.startswith("linux")
        if linux:
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        import moderngl
        self.ctx = moderngl.create_standalone_context(require=430, **({"backend": "egl"} if linux else {}))
        from OpenGL import GL as g
        from OpenGL.raw.GL.VERSION.GL_1_3 import glCompressedTexImage2D
        from OpenGL.raw.GL.VERSION.GL_3_3 import glGetQueryObjectui64v
        self.gl = g
        self.compressed = glCompressedTexImage2D
        self.result64 = glGetQueryObjectui64v
        self.info = {k: self.ctx.info[k] for k in ("GL_RENDERER", "GL_VENDOR", "GL_VERSION")}
        renderer = self.info["GL_RENDERER"]
        self.info["software"] = any(tag in renderer.lower() for tag in SOFTWARE)
        if self.info["software"] and not smoke:
            raise RuntimeError(f"Software GL ({renderer}) is only allowed for smoke")
        self.info["timestamp_bits"] = int(g.glGetQueryiv(g.GL_TIMESTAMP, g.GL_QUERY_COUNTER_BITS))
        if self.info["timestamp_bits"] < 32:
            raise RuntimeError("GPU timestamp counter unavailable")
        self.info["formats"] = ["rgba8", "bc7_reencoded"]  # BC7 core since GL 4.2
        if "GL_KHR_texture_compression_astc_ldr" in self.ctx.extensions:
            self.info["formats"].append("astc6x6_reencoded")
        else:
            self.info["astc_skip"] = "GL_KHR_texture_compression_astc_ldr not advertised"
        self.samplers = [self.ctx.sampler(filter=(mode, g.GL_LINEAR), repeat_x=True, repeat_y=True)
                         for mode in (g.GL_LINEAR_MIPMAP_NEAREST, g.GL_LINEAR_MIPMAP_LINEAR)]
        self.queries = [int(q) for q in g.glGenQueries(64)]
        self.programs = {}
        self.source = SHADER.read_text(encoding="utf-8")

    def program(self, variant, mode="full"):
        m = variant.model
        channels = m.W.shape[0]
        flags = [f"CHANNELS {channels}"]
        if variant.name == "B0":
            flags.append("DUAL")
        if variant.name.startswith("CSCA8"):
            flags.append("CENTERED")
        if variant.name.endswith("_beta"):
            flags.append("BETA")
        if mode in ("check", "sample_only", "alu_only", "write_only"):
            flags.append(mode.upper())
        key = tuple(flags)
        if key not in self.programs:
            header = "\n".join("#define " + f for f in flags)
            src = self.source.replace("#version 430", "#version 430\n" + header, 1)
            self.programs[key] = self.ctx.compute_shader(src)
        p = self.programs[key]
        values = {"wa": m.W[:, :4], "wb": m.W[:, 4:], "bias": m.b}
        if "CENTERED" in flags:
            gain, shift = m.get_sca_vector(1) - 1., m.center_at(0)
            values.update(gainA=gain[:4], gainB=gain[4:], shiftA=shift[:4], shiftB=shift[4:])
        for k, v in values.items():
            if k in p:
                p[k].write(v.detach().contiguous().cpu().numpy().tobytes())
        if "beta" in p:
            p["beta"].value = variant.beta
        return p

    def bind(self, textures, mode):
        sampler = self.samplers[int(len(textures) == 2 and mode != "nearest_mip")]
        for unit, tex in enumerate(textures):
            tex.bind(unit)
            sampler.use(location=unit)

    def check(self, v, textures, probes):
        p = self.program(v, "check")
        self.bind(textures, "check")
        width = 64
        count = len(probes)
        p["width"].value, p["count"].value = width, count
        x = self.ctx.buffer(probes.tobytes())
        y = self.ctx.buffer(reserve=count * v.model.W.shape[0] * 4)
        try:
            x.bind_to_storage_buffer(1)
            y.bind_to_storage_buffer(0)
            p.run(width // 8, (count + 8 * width - 1) // (8 * width))
            self.ctx.memory_barrier()
            return np.frombuffer(y.read(), dtype=np.float32).copy().reshape(count, -1)
        finally:
            x.release()
            y.release()

    def mark(self, i):
        self.gl.glQueryCounter(self.queries[i], self.gl.GL_TIMESTAMP)

    def timestamp(self, i):
        value = ctypes.c_uint64()
        self.result64(self.queries[i], self.gl.GL_QUERY_RESULT, ctypes.byref(value))
        return value.value

    def elapsed(self, i):
        end = self.timestamp(i + 1)
        ns = (end - self.timestamp(i)) % (1 << self.info["timestamp_bits"])
        if not 1 < ns < 10_000_000_000:
            raise RuntimeError(f"Invalid GPU timestamp interval {ns} ns")
        return ns

    def close(self):
        for obj in [*self.programs.values(), *self.samplers]:
            obj.release()
        self.gl.glDeleteQueries(len(self.queries), self.queries)
        self.ctx.release()
