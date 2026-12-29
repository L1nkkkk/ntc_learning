"""Post-lock CPU probes of one deployed K=6 payload. No selection or fitting.

The caller binds the material, seed and recipe to each result. For the 21
opaque Sponza slots with color, normal and MR maps, validate the common glTF
factors at source load. transition002.shade applies the linear color factor.

The 2:1 major axis is along U. At minor-axis LOD l its width is 2*2**l/1024.
Both deployments see the same footprint and sources. The 8-point references
approximate the long-axis integral at that LOD, without undoing mip filtering.
Only the fixed UV tracks follow a surface point. Screen differences describe
an analytical pullback, without reprojection, scene visibility, TAA or HW AF.
"""

import numpy as np

from dabc import L, SHA, c, m, require, signature
import transition002 as tr


LODS = (
    0.0,
    0.5,
    1.0,
    1.25,
    1.5,
    1.75,
    2.0,
    2.5,
    3.0,
    3.5,
    4.0,
    4.5,
    5.0,
    5.5,
    6.0,
    6.5,
    7.0,
    7.5,
    8.0,
    8.5,
    9.0,
    9.5,
    10.0,
)
LEGACY = ((-0.2, 0.3, 1.0), (-1.0, 0.3, 0.22), (-0.75, 0.0, 0.7))
REFS = ("matched", "physical8", "radiance8")
DOMAINS = ("linear", "mapped")
TRACKS = ("uv_fixed", "uv_moving", "screen_moving")
MSE_NAMES = [r + "_" + d for r in REFS for d in DOMAINS]
OFFSETS = [0.0, -0.5, 0.5] + [(j + 0.5) / 4 - 1 for j in range(8)]
EPS = 1e-10
FLOOR = 1e-24


def _lights():
    # Same hemisphere distribution and separate three historical sentinels.
    lights = []
    for j in range(24):
        phi = 2 * np.pi * ((j + 0.5) * 0.6180339887498949 % 1)
        z = 0.05 + 0.95 * (j + 0.5) / 24
        r = np.sqrt(1 - z * z)
        lights.append([float(r * np.cos(phi)), float(r * np.sin(phi)), z])
    return lights + [list(x) for x in LEGACY]


def _design(smoke):
    side = 4 if smoke else 64
    motion_side = 4 if smoke else 32
    uv, anchor = m.points(side, 33121), m.points(motion_side, 33122)
    plan = dict(
        protocol="FBR003_cpu_ggx_v1",
        smoke=smoke,
        static_uv=dict(seed=33121, side=side, sha=SHA(uv.tobytes())),
        motion_uv=dict(seed=33122, side=motion_side, sha=SHA(anchor.tobytes())),
        lods=list(LODS),
        taps=[1, 2],
        u_offsets_in_lod_texels=OFFSETS.copy(),
        lights=_lights(),
        hemisphere_count=24,
        failure_light=26,
        color_factor=0.5879999995231628,
        view=[0.6, 0.0, 0.8],
        tone="x/(1+x) after linear averaging",
        db_floor=FLOOR,
        static_columns=["lod", "taps", "light"]
        + [s + "_mse" for s in MSE_NAMES]
        + [s + "_ref_ms" for s in MSE_NAMES],
        material_columns=[
            "lod",
            "taps",
            "mse9",
            "normal_p95_deg",
            "rough_rmse",
            "physical8_mse9",
            "physical8_normal_p95_deg",
            "physical8_rough_rmse",
            "raw_lod_max",
            "raw_af_max",
            "post_af_gap_max",
        ],
        spans={"near": [1.0, 2.0, 13 if smoke else 121], "boundary": [5.0, 7.0, 25 if smoke else 241]},
        fixed_light=list(LEGACY[2]),
        tracks=list(TRACKS),
        references=list(REFS),
        frame_columns=["frame", "lod", "light_x", "light_y", "light_z", "raw_af_max", "post_af_gap_max"],
        curve_columns=[
            "linear_mse",
            "mapped_mse",
            "linear_delta_mse",
            "mapped_delta_mse",
            "linear_ref_delta_mse",
            "mapped_ref_delta_mse",
        ],
        first_delta="zero sentinel excluded from summaries",
        window=12,
    )
    return plan, uv.astype(float), anchor.astype(float)


def _sample(levels, uv, lod):
    # transition002.sample addresses k+1 unconditionally, even at the last mip.
    if lod == int(lod):
        return m.sample(levels[int(lod)], uv)
    return tr.sample(levels, uv, lod)


def _features(chain, uv, lod):
    base = _sample(chain, uv, max(lod, 6.0))
    detail = _sample(chain, uv, min(lod, 5.0)) * min(1.0, 6.0 - lod) if lod < 6.0 else np.zeros_like(base)
    return np.concatenate((detail, base), -1)


def _inputs(phys, model, uv, lod, check_lod=False):
    """Build predictions and physical references once per UV/LOD for all lights."""
    grid, chain, head = model
    n = len(uv)
    at = uv + np.asarray(OFFSETS)[:, None, None] * np.array([2.0**lod / L.side, 0.0])
    ref = _sample(phys, at.reshape(-1, 2), lod).reshape(11, n, 9)
    taps = at[:3].reshape(-1, 2)
    f = _features(chain, taps, lod).reshape(3, n, 8)
    raw = tr.affine(f, head)
    avg = tr.affine(f[1:].mean(axis=0), head)
    af_err = float(np.max(np.abs(avg - raw[1:].mean(axis=0))))
    require(af_err < EPS, "affine tap average mismatch")
    pred = m.post(np.stack((raw[0], avg)))
    post_gap = float(np.max(np.abs(pred[1] - m.post(raw[1:]).mean(axis=0))))
    lod_err = [0.0, 0.0]
    if check_lod:
        # Independent all-mip endpoint path, including the 5→6 fade and F10.
        ends = c.endpoints(grid, head, taps, L)
        check = c.interpolate(ends, np.array([lod])).reshape(3, n, 9)
        diff = np.abs(check - raw)
        lod_err = [float(diff[0].max()), float(diff[1:].max())]
        require(max(lod_err) < EPS, "affine LOD interpolation mismatch")
    targets = np.stack((ref[0], ref[1:3].mean(axis=0), ref[3:].mean(axis=0)))
    # [two predictions, two matched GT, one physical8 GT, eight individual GT]
    stack = np.concatenate((tr.physical(pred), targets, ref[3:]))
    return stack, pred, lod_err, af_err, post_gap


def _material(out, truth):
    gt = m.encode(truth)
    error = (out - gt) ** 2
    dot = np.sum(4 * (out[:, 3:6] - 0.5) * (gt[:, 3:6] - 0.5), axis=-1)
    angles = np.degrees(np.arccos(np.clip(dot, -1, 1)))
    return [float(error.mean()), float(np.percentile(angles, 95)), float(np.sqrt(error[:, 6].mean()))]


def _lit(stack, light):
    """Return error and reference, both [tap, reference, domain, UV, RGB]."""
    rgb = tr.shade(stack.reshape(-1, 9), light).reshape(13, -1, 3)
    match = rgb[2:4]
    physical8 = np.broadcast_to(rgb[4], match.shape)
    radiance8 = np.broadcast_to(rgb[5:].mean(axis=0), match.shape)

    def domains(a):
        return np.stack((a, a / (1 + a)), axis=2)

    target = domains(np.stack((match, physical8, radiance8), axis=1))
    return domains(rgb[:2, None]) - target, target


def _ms(x):
    return np.mean(x * x, axis=(-2, -1))


def _static(phys, model, uv, plan, emit):
    rows, materials = [], []
    for lod in plan["lods"]:
        stack, pred, lod_err, af_err, post_gap = _inputs(phys, model, uv, lod, True)
        for t in range(2):
            materials.append(
                [lod, t + 1]
                + _material(pred[t], stack[2 + t])
                + _material(pred[t], stack[4])
                + [lod_err[t], af_err if t else 0.0, post_gap if t else 0.0]
            )
        for j, light in enumerate(plan["lights"]):
            error, target = _lit(stack, light)
            measures = np.concatenate((_ms(error).reshape(2, -1), _ms(target).reshape(2, -1)), axis=1)
            for t in range(2):
                rows.append([lod, t + 1, j] + measures[t].tolist())
        if lod in (0.0, 1.5, 5.0, 7.0, 10.0):
            emit(f"GGX hemisphere and long-axis references at LOD {lod:g}")
    return rows, materials


def _frame(span, i):
    lo, hi, count = span
    p = i / (count - 1)
    y = 0.0 if 2 * i == count - 1 else float(0.8 * np.cos(np.pi * p))
    return [i, lo + (hi - lo) * p, -0.75, y, 0.7]


def _keys():
    return [f"{track}/tap{t}/{ref}" for track in TRACKS for t in (1, 2) for ref in REFS]


def _summary(rows):
    summary = {}
    data = np.asarray(rows, float)[1:]
    for j, d in enumerate(DOMAINS):
        delta, truth = data[:, 2 + j], data[:, 4 + j]
        rms = np.sqrt(delta)
        average = np.convolve(rms, np.ones(12) / 12, mode="valid")
        summary[d] = dict(
            rms=float(np.sqrt(delta.mean())),
            p95=float(np.percentile(rms, 95)),
            worst12_start=int(np.argmax(average)) + 1,
            worst12_mean=float(average.max()),
            R=float(delta.sum() / truth.sum()) if truth.sum() else None,
        )
    return summary


def _motion(phys, model, anchor, plan, span, emit):
    """Keep fixed-UV scale, fixed-UV moving-light and screen trajectories separate."""
    side = plan["motion_uv"]["side"]
    yy, xx = np.mgrid[:side, :side]
    screen = np.column_stack((xx.ravel(), yy.ravel())) - (side - 1) / 2
    curves = {k: [] for k in _keys()}
    frames, prev = [], {}
    for i in range(span[2]):
        frame = _frame(span, i)
        lod = frame[1]
        uv = np.vstack((anchor, 0.5 + screen * (2.0**lod / L.side)))
        stack, _, _, af_err, post_gap = _inputs(phys, model, uv, lod)
        frames.append(frame + [af_err, post_gap])
        fixed = _lit(stack[:, : len(anchor)], plan["fixed_light"])
        err, ref = _lit(stack, frame[2:])
        moving = zip(np.split(err, 2, axis=3), np.split(ref, 2, axis=3))
        for track, pair in zip(TRACKS, (fixed, *moving), strict=True):
            err, ref = pair
            pe, pr = prev.get(track, pair)
            vals = np.concatenate((_ms(err), _ms(err - pe), _ms(ref - pr)), axis=-1)
            prev[track] = pair
            for t in range(2):
                for r, name in enumerate(REFS):
                    curves[f"{track}/tap{t+1}/{name}"].append(vals[t, r].tolist())
        if i in (0, span[2] // 2, span[2] - 1):
            emit(f"GGX trajectories at LOD {lod:g}")
    return dict(frames=frames, curves=curves, summary={k: _summary(v) for k, v in curves.items()})


def run(phys, payload, emit, smoke=False):
    """One real BC7 chain + little-endian FP16 head. Only call after locking."""
    plan, uv, anchor = _design(smoke)
    require(len(phys) == len(L.dims), "physical mip count")
    for p, n in zip(phys, L.dims):
        require(
            p.shape == (n, n, 9) and p.dtype.kind == "f" and np.isfinite(p).all(), "invalid physical source"
        )
    require(
        len(payload) == L.chain + c.HEAD and all(payload[: L.chain : 16]),
        "invalid BC7 payload or reserved mode",
    )
    grid, head = c.from_payload(payload, L)
    model = grid, m.split(grid, L), head
    rows, materials = _static(phys, model, uv, plan, emit)
    motion = {k: _motion(phys, model, anchor, plan, span, emit) for k, span in plan["spans"].items()}
    result = dict(
        plan=plan,
        payload_sha=SHA(payload),
        source_sha=signature([SHA(p.tobytes()) for p in phys]),
        static=rows,
        materials=materials,
        temporal=motion,
    )
    result["digest"] = signature(result)
    verify(result, smoke)
    return result


def _table(rows, count, width, name):
    a = np.asarray(rows)
    require(
        a.shape == (count, width) and a.dtype.kind in "fiu" and np.isfinite(a).all(),
        name + " invalid shape or value",
    )
    return a


def _verify_motion(record, span):
    require(set(record) == {"frames", "curves", "summary"}, "motion fields")
    frames = _table(record["frames"], span[2], 7, "motion frame")
    expected = [_frame(span, i) for i in range(span[2])]
    require(
        np.allclose(frames[:, :5], expected, rtol=0, atol=1e-14)
        and np.all(frames[:, 5:] >= 0)
        and frames[:, 5].max() < EPS
        and frames[:, 6].max() <= 1 + EPS,
        "motion path or AF",
    )
    curves = record["curves"]
    require(set(curves) == set(record["summary"]) == set(_keys()), "motion tracks")
    for key, rows in curves.items():
        a = _table(rows, span[2], 6, key)
        require(
            np.all(a >= 0)
            and np.all(a[0, 2:] == 0)
            and np.all(a[:, 1] <= np.minimum(a[:, 0], 1.0) + EPS)
            and a[:, 3::2].max() <= 4 + EPS,
            "motion MSE",
        )
        # Triangle bounds couple each residual change to both recorded frames.
        level, delta = np.sqrt(a[:, :2]), np.sqrt(a[1:, 2:4])
        require(
            np.all(delta + EPS >= np.abs(np.diff(level, axis=0)))
            and np.all(delta <= level[1:] + level[:-1] + EPS),
            "motion residual bounds",
        )
        if key.startswith("uv_fixed/"):
            mid = span[2] // 2
            other = curves[key.replace("uv_fixed/", "uv_moving/")]
            # The two calls to shade have different batch lengths and can
            # dispatch different BLAS kernels for exactly the same light.
            require(
                np.allclose(rows[mid][:2], other[mid][:2], rtol=1e-10, atol=1e-20),
                "moving light did not cross sentinel",
            )
        if not key.endswith("/matched") and "/tap1/" in key:
            b = np.asarray(curves[key.replace("/tap1/", "/tap2/")])
            require(np.array_equal(a[:, 4:], b[:, 4:]), "long-axis reference mismatch")
        actual = record["summary"][key]
        require(set(actual) == set(DOMAINS), "summary domains")
        for domain, expected in _summary(rows).items():
            q = actual[domain]
            require(set(q) == set(expected), "summary metrics")
            for field, value in expected.items():
                v = q[field]
                ok = (
                    v is None
                    if value is None
                    else type(v) in (float, int) and np.isclose(v, value, rtol=1e-12, atol=1e-20)
                )
                require(ok, "temporal summary " + field)


def verify(result, smoke=False):
    """Check the archive and rebuild temporal summaries without any inputs."""
    fields = {"plan", "payload_sha", "source_sha", "static", "materials", "temporal", "digest"}
    require(set(result) == fields, "probe fields")
    require(
        result["digest"] == signature({k: v for k, v in result.items() if k != "digest"}), "probe digest"
    )
    for k in ("payload_sha", "source_sha"):
        h = result[k]
        require(isinstance(h, str) and len(h) == 64 and set(h) <= set("0123456789abcdef"), "invalid " + k)
    design, _, _ = _design(smoke)
    plan = result["plan"]
    lights = _table(plan["lights"], 27, 3, "lights")
    require(
        dict(plan, lights=design["lights"]) == design
        and np.allclose(lights, design["lights"], rtol=0, atol=1e-14),
        "probe design",
    )
    expected = [[lod, t, j] for lod in LODS for j in range(27) for t in (1, 2)]
    rows = _table(result["static"], len(expected), len(design["static_columns"]), "static")
    require(np.array_equal(rows[:, :3], expected), "missing or reordered light cell")
    values = rows[:, 3:]
    require(
        np.all(values >= 0) and np.all(values[:, 1::2] <= np.minimum(values[:, ::2], 1.0) + EPS),
        "static MSE",
    )
    require(np.array_equal(rows[::2, 11:], rows[1::2, 11:]), "static long-axis reference")
    expected = [[lod, t] for lod in LODS for t in (1, 2)]
    mat = _table(result["materials"], len(expected), len(design["material_columns"]), "material")
    require(
        np.array_equal(mat[:, :2], expected)
        and np.all(mat >= 0)
        and mat[:, [3, 6]].max() <= 180
        and mat[:, [2, 4, 5, 7, 10]].max() <= 1 + EPS,
        "material cells",
    )
    require(mat[:, 8:10].max() < EPS and np.all(mat[::2, 9:] == 0), "raw interpolation")
    require(set(result["temporal"]) == set(design["spans"]), "motion spans")
    for name, span in design["spans"].items():
        _verify_motion(result["temporal"][name], span)
    return True


def compare(baseline, selected, smoke=False):
    """Descriptive paired changes for a single material and training seed.

    Positive dB means lower error. Temporal deltas are selected minus baseline.
    Keep hemisphere and legacy diagnostics separate when averaging materials.
    """
    for item in (baseline, selected):
        verify(item, smoke)
    require(baseline["source_sha"] == selected["source_sha"], "different physical inputs")
    a, b = (np.asarray(x["static"]) for x in (baseline, selected))
    require(np.allclose(a[:, 9:], b[:, 9:], rtol=1e-10, atol=1e-20), "different static references")
    lod, taps, light = a[:, :3].T
    hemi = light < 24
    groups = dict(
        hemisphere=hemi,
        lod0=hemi & (lod == 0),
        interval12=hemi & (lod > 1) & (lod < 2),
        transfer=hemi & np.isin(lod, [0.5, 1.25, 1.5, 1.75, 2.5]),
        near=hemi & (lod < 5),
        fade=hemi & (lod == 5.5),
        coarse=hemi & (lod == 6.5),
        far=hemi & (lod >= 6),
        historical=(light >= 24) & np.isin(lod, [0.0, 1.5]),
        failure=(light == 26) & (lod == 1.5),
    )
    static, temporal = {}, {}
    for group, mask in groups.items():
        stats = static[group] = {}
        for t in (1, 2):
            ids = np.flatnonzero(mask & (taps == t))
            for j, metric in enumerate(MSE_NAMES, 3):
                x, y = a[ids, j], b[ids, j]
                db = 10 * np.log10(np.maximum(x, FLOOR) / np.maximum(y, FLOOR))
                worst = a[ids[db.argmin()], :3]
                stats[f"tap{t}/{metric}"] = dict(
                    cells=len(ids),
                    wins=int((x > y).sum()),
                    losses=int((x < y).sum()),
                    floored=int(((x < FLOOR) | (y < FLOOR)).sum()),
                    mean_db=float(db.mean()),
                    worst_db=float(db.min()),
                    worst_cell=[float(worst[0]), t, int(worst[2])],
                )
    for span in baseline["temporal"]:
        x, y = (z["temporal"][span] for z in (baseline, selected))
        differences = temporal[span] = {}
        for k in _keys():
            require(
                np.allclose(
                    np.asarray(x["curves"][k])[:, 4:],
                    np.asarray(y["curves"][k])[:, 4:],
                    rtol=1e-10,
                    atol=1e-20,
                ),
                "different motion reference",
            )
            for domain in DOMAINS:
                p, q = x["summary"][k][domain], y["summary"][k][domain]
                differences[k + "/" + domain] = {
                    f: q[f] - p[f] if p[f] is not None and q[f] is not None else None
                    for f in ("rms", "p95", "worst12_mean", "R")
                }
    return dict(baseline=baseline["digest"], selected=selected["digest"], static=static, temporal=temporal)
