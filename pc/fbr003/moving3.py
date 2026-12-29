"""Real Vulkan correctness for the base lookup at max(lod,min(lod+d,6))."""

import subprocess
from plan3 import L, c, gpu, require, atomic, put, read, SHA, np
import native002
import measures3 as me


def shader(distance):
    require(distance in (1, 2, 6), "unsupported base spacing")
    template = gpu.shader(L)
    expr = "max(lod,6.0)"
    require(template.count(expr) == 1, "unexpected FBR shader")
    if distance == 6:
        return template
    return template.replace(expr, f"max(lod,min(lod+{distance}.0,6.0))")


def run(folder, exe, blob, distance, dev=False):
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    uv, levels, pts, ix = gpu.inputs(L)
    g, w = c.from_payload(blob, L)
    # The CPU side mixes integer endpoints. GPU hardware performs both trilinear reads.
    ref = c.interpolate(me.endpoints(g, w, uv, distance), levels)
    other = pts.copy()
    other[:, 3] = 1
    atomic(folder / "project.godot", b'config_version=5\n[application]\nconfig/name="MovingBase"\n')
    atomic(folder / "chain.bc7", blob[: L.chain])
    atomic(folder / "head.f16", blob[L.chain :])
    atomic(folder / "pts.f32", pts.tobytes() + other.tobytes())
    for name in ("result.json", "values.f32"):
        (folder / name).unlink(missing_ok=True)
    src = shader(distance)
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
    with log.open("wb") as file:
        cp = subprocess.run(cmd, stdout=file, stderr=subprocess.STDOUT, timeout=180)
    require(
        cp.returncode == 0
        and (folder / "result.json").is_file()
        and "ERROR:" not in log.read_text("utf8", errors="replace"),
        "Vulkan failed " + str(log),
    )
    device = read(folder / "result.json")
    values = np.fromfile(folder / "values.f32", "<f4").astype(float)
    require(len(values) == 18 * len(pts), "incomplete moving readback")
    raw, post = np.split(values, 2)
    record = dict(
        distance=distance,
        payload=SHA(blob),
        shader=SHA(src.encode()),
        device=device,
        lods=levels.tolist(),
        normal=native002.lengths(post),
        **gpu.check(raw, ref, ix),
        **native002.check_post(post, ref, ix),
    )
    verify(record, distance, SHA(blob), dev)
    return record


def verify(r, distance, digest, dev=False):
    _, levels, pts, _ = gpu.inputs(L)
    info = r["device"]
    require(
        r["distance"] == distance
        and r["payload"] == digest
        and r["shader"] == SHA(shader(distance).encode())
        and info["driver"].lower() == "vulkan"
        and info["method"] == "forward_plus"
        and info["layout"] == [[L.side, len(L.dims), L.chain]]
        and info["probes"] == 2 * len(pts)
        and info["fp32_bytes"] == 336
        and r["lods"] == levels.tolist()
        and (dev or "5060 ti" in info["gpu"].lower()),
        "moving Vulkan fingerprint",
    )
    lo, hi = r["normal"]
    require(
        0.999 < lo <= hi < 1.001 and 0 <= r["mixed_max"] < 1.0e-4 and 0 <= r["native_mixed"] < 1.0e-4,
        "moving normals or mixed lanes",
    )
    for prefix in ("raw", "post", "native"):
        for group in ("regular", "wrap"):
            z = np.asarray(r[prefix + "_" + group])
            require(
                z.shape == (len(levels), 3)
                and np.isfinite(z).all()
                and z.min() >= 0
                and z[:, 0].max() <= 0.005
                and z[:, 1].max() <= 0.025,
                "moving parity bounds",
            )


def verify_cell(cell):
    for dist, budgets in cell["distances"].items():
        for row in budgets.values():
            require(set(row["native"]) == set(row["exports"]), "missing native moving deployment")
            for tag, z in row["native"].items():
                verify(z, int(dist), row["exports"][tag]["fp"]["sha"])
