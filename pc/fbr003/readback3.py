"""Both raw and GPU-post controls on all 83 levels incl. seam probes; old evaluation points are read-only."""

from plan3 import gpu, require, m, c, d, np, L, SHA, signature, DEV, prev, p, torch, close_scores
import native002
import fbr_history as history


class Extras:
    def __init__(self, phys, mat):
        uv, levels, pts, indices = gpu.inputs(L)
        pts[:, 3] = 1
        self.uv = history.probes()["exp028"]
        old = np.ones((41, len(self.uv), 4), "<f4")
        old[:, :, 2] = np.arange(41)[:, None] / 8
        old[:, :, :2] = self.uv
        self.pts = np.vstack((pts, old.reshape(-1, 4)))
        from models21 import ref

        self.ref, self.mat = ref, mat
        levels = [m.tensor(x, "cpu") for x in phys[:6]]
        uv = m.tensor(self.uv, "cpu")
        self.truth = torch.stack([ref.sample_gt_lod(levels, uv, j / 8, mat) for j in range(41)])

    def measure(self, out, g, w, layout):
        uv, levels, pts, indices = gpu.inputs(L)
        raw = c.endpoints(g, w, uv, L)
        stats = native002.check_post(out[: len(pts) * 9], c.interpolate(raw, levels), indices)
        old = out[len(pts) * 9 :].reshape(41, -1, 9)
        ref = m.post(c.interpolate(c.endpoints(g, w, self.uv, L), np.arange(41) / 8))
        e = np.abs(old - ref)
        errors = np.stack((e.mean((1, 2)), np.percentile(e, 99, axis=(1, 2))), 1)
        pred = m.tensor(old, "cpu")
        mse = ((pred.numpy() - self.truth.numpy()).astype(float) ** 2).mean((1, 2)).tolist()
        p95 = self.ref.metrics_from_preds(
            pred[0], self.truth[0], self.mat, self.ref.get_property_slices(self.mat)
        )["normal_ang_p95"]
        return dict(
            **stats,
            normal_range=native002.lengths(out),
            history=dict(
                uv=SHA(self.uv.tobytes()), errors=errors.tolist(), mse=mse, scores=history.compact(mse, p95)
            ),
        )


def run(exe, folder, payload, name, phys, assets, smoke=False):
    p.assets25.ASSETS = assets
    mat, _ = p.source(name, 1024)
    if name in DEV:
        # The original LF2 comparison uses the CUDA reference on formal hardware.
        hist = history.History(name, mat, phys, "cpu" if smoke else "cuda")
        result = native002.run(exe, folder, payload, not smoke, hist)
    else:
        result = gpu.run(exe, folder, payload, not smoke, L, Extras(phys, mat))
        result.update(result.pop("historical"))
    verify(result, name, SHA(payload), smoke)
    return result


def verify(rec, name, digest, smoke=False):
    if name in DEV:
        native002.verify(name, rec, digest, not smoke)
        return
    _, levels, p0, _ = gpu.inputs(L)
    dev = rec["device"]
    require(
        rec["lods"] == levels.tolist()
        and rec["byte_sha"] == digest
        and rec["shader"] == SHA(gpu.shader(L).encode())
        and dev["layout"] == [[1024, 11, L.chain]]
        and dev["fp32_bytes"] == 336
        and dev["probes"] == 2 * len(p0) + 41 * 4096
        and dev["driver"].lower() == "vulkan"
        and dev["method"] == "forward_plus"
        and (smoke or "5060 ti" in dev["gpu"].lower()),
        "Vulkan target",
    )
    require(0 <= rec["mixed_max"] < 1e-4 and 0 <= rec["native_mixed"] < 1e-4, "mixed lanes")
    lo, hi = rec["normal_range"]
    require(0.999 < lo <= hi < 1.001, "normal length")
    for k in ("regular", "wrap"):
        for tag in ("raw", "post", "native"):
            v = np.asarray(rec[tag + "_" + k])
            require(
                v.shape == (len(levels), 3)
                and np.isfinite(v).all()
                and v.min() >= 0
                and v[:, 0].max() <= 0.005
                and v[:, 1].max() <= 0.025,
                "GPU vs independent " + tag,
            )
    h = rec["history"]
    v = np.asarray(h["errors"])
    require(
        v.shape == (41, 2)
        and v.min() >= 0
        and v[:, 0].max() <= 0.005
        and v[:, 1].max() <= 0.025
        and h["uv"] == m.REFS["uv"]["exp028"]
        and close_scores(h["scores"], history.compact(h["mse"], h["scores"]["n0"])),
        "historical UV readback",
    )
