"""SBR-P correctness only. Each 83-half head fits the 84-float padded probe buffer."""

import subprocess
from plan3 import L, c, gpu, require, atomic, put, read, SHA, np
import native002
import sbr4


def shader():
    src = gpu.shader(L)
    a, b = src.index("    vec4 b="), src.index("    float v[9]")
    return (
        src[:a]
        + """
    float low=max(lod,max(4.0+min(lod,3.0)*0.125,1.875+0.625*lod));
    vec4 b=read4(uv,low);
    vec4 r=vec4(0.0);
    if(lod<6.0){
        float t=mix(1.0,w[81],clamp(lod-3.0,0.0,1.0));
        t=mix(t,w[82],clamp(lod-4.0,0.0,1.0));
        r=read4(uv,min(lod,3.0))*t*clamp(6.0-lod,0.0,1.0);
    }
"""
        + src[b:]
    )


def inputs():
    uv, levels, pts, ix = gpu.inputs(L)
    # Retain the 81 eighths, wrap, F6 limits and last mixed dispatch.
    z = np.array([k + s / 4096 for k in (3, 4, 5) for s in (-1, 1)])
    edges = np.tile(pts[: len(uv)], (len(z), 1))
    edges[:, 2] = np.repeat(z, len(uv))
    return uv, np.r_[levels, z], np.vstack((pts[: -len(ix)], edges, pts[-len(ix) :])), ix


def run(folder, exe, blob, dev=False):
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    uv, levels, pts, ix = inputs()
    ref = c.interpolate(sbr4.endpoints(blob, uv), levels)
    other = pts.copy()
    other[:, 3] = 1
    atomic(folder / "project.godot", b'config_version=5\n[application]\nconfig/name="SplitBase"\n')
    atomic(folder / "chain.bc7", blob[: L.chain])
    atomic(folder / "head.f16", blob[L.chain :])
    atomic(folder / "pts.f32", pts.tobytes() + other.tobytes())
    for name in ("result.json", "values.f32"):
        (folder / name).unlink(missing_ok=True)
    src = shader()
    put(
        folder / "req.json",
        dict(
            out=folder.as_posix(),
            shader=src,
            chains=[dict(file=(folder / "chain.bc7").as_posix(), side=L.side, mips=len(L.dims))],
            weights=(folder / "head.f16").as_posix(),
            points=(folder / "pts.f32").as_posix(),
        ),
    )
    log = folder / "godot.log"
    cmd = [
        str(exe),
        "--path",
        str(folder),
        "--rendering-driver",
        "vulkan",
        "--rendering-method",
        "forward_plus",
        "--audio-driver",
        "Dummy",
        "--script",
        str(gpu.PROBE),
        "--",
        str(folder / "req.json"),
    ]
    with log.open("wb") as fp:
        cp = subprocess.run(cmd, stdout=fp, stderr=subprocess.STDOUT, timeout=180)
    require(
        cp.returncode == 0
        and (folder / "result.json").is_file()
        and "ERROR:" not in log.read_text("utf8", errors="replace"),
        "SBR readback failed " + str(log),
    )
    device = read(folder / "result.json")
    values = np.fromfile(folder / "values.f32", "<f4").astype(float)
    require(len(values) == 18 * len(pts), "incomplete readback")
    raw, post = np.split(values, 2)
    rec = dict(
        payload=SHA(blob),
        shader=SHA(src.encode()),
        device=device,
        lods=levels.tolist(),
        normal=native002.lengths(post),
        **gpu.check(raw, ref, ix),
        **native002.check_post(post, ref, ix)
    )
    verify(rec, SHA(blob), dev)
    return rec


def verify(r, digest, dev=False):
    _, levels, pts, _ = inputs()
    info = r["device"]
    require(
        r["payload"] == digest
        and r["shader"] == SHA(shader().encode())
        and info["driver"].lower() == "vulkan"
        and info["method"] == "forward_plus"
        and info["layout"] == [[L.side, len(L.dims), L.chain]]
        and info["probes"] == 2 * len(pts)
        and info["fp32_bytes"] == 336
        and r["lods"] == levels.tolist()
        and (dev or "5060 ti" in info["gpu"].lower()),
        "SBR Vulkan fingerprint",
    )
    lo, hi = r["normal"]
    require(
        0.999 < lo <= hi < 1.001 and 0 <= r["mixed_max"] < 1e-4 and 0 <= r["native_mixed"] < 1e-4,
        "SBR normals/mixed lanes",
    )
    for prefix in ("raw", "post", "native"):
        for tag in ("regular", "wrap"):
            a = np.asarray(r[prefix + "_" + tag])
            require(
                a.shape == (len(levels), 3)
                and np.isfinite(a).all()
                and a.min() >= 0
                and a[:, 0].max() <= 0.005
                and a[:, 1].max() <= 0.025,
                "SBR parity bounds",
            )
