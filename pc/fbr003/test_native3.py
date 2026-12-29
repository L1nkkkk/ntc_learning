"""CPU-only tests of FBR-003 bindings and receipt rejection. No training or model cache."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

PC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PC / p) for p in ("fbr003", "fbr002", "fbr001", "exp028")]
import native3 as n


def test_targets_and_schedule():
    old = n._archive()
    assert [sum(old["counts"][a] for a in n.NAMES[:k]) for k in (4, 8, 12, 18, 21)] == [11, 44, 69, 83, 88]
    assert n.NAMES[-3:] == ("slot11", "slot22", "slot24")
    seq = [n.order(i) for i in range(n.ROUNDS)]
    assert all(set(row) == set(n.ARMS) for row in seq)
    assert all(set(row) == set(n.ARMS) for row in zip(*seq))
    directed = Counter((a, b) for row in seq for a, b in zip(row, row[1:]))
    assert len(directed) == 56 and set(directed.values()) == {1}
    assert n._rd_plan(False)["orders"] == seq + seq[::-1]
    assert len(n._rd_plan(False)["orders"]) == n.RD_ROUNDS == 16
    assert n._rd_plan(False)["count"] == (4096 + 128) * 42
    with pytest.raises(ValueError):
        n._scene_plan(1440, 810, "mask", False)
    with pytest.raises(ValueError):
        n._scene_plan(2560, 1440, True, False)
    with pytest.raises(ValueError):
        n._scene_plan(2560, 1440, n.ROUNDS, False)


def test_absolute_bias_layout_and_spatial_template():
    raw = np.arange(126, dtype="<f2").tobytes()
    buf = n._fr1(raw)
    assert len(buf) == 576 and buf != n.pl.buffer(n.FR3, raw)
    vec = np.frombuffer(buf, "<f4").reshape(-1, 4)
    assert np.array_equal(vec[:18].ravel(), np.arange(72))
    assert np.array_equal(vec[18:, :3].ravel(), np.arange(72, 126))
    assert not vec[18:, 3].any()
    src = n._spatial(n.FR1)
    for token in (
        "weights[36]",
        "18+3*i+j/3",
        "min(i+1,5)",
        "filtered(p,l-6.0",
        "a=linear_color(a)",
        "ALBEDO=a*0.5879999995231628",
    ):
        assert token in src
    assert "fma(" not in src and "fma(" in n._spatial(n.FR3)
    assert "tex_c : source_color" in n._spatial(n.DIRECT)
    assert "tex_c" not in n._spatial(n.BASE)
    assert n._spatial(n.BASE) == n._spatial(n.NEW)
    with pytest.raises(ValueError):
        n._fr1(raw[:-2])


def test_missing_controls(tmp_path):
    with pytest.raises(ValueError):
        n.preflight(tmp_path)
    saved = tmp_path / "full" / n.MODELS_KEY / "models"
    (saved / "weave").mkdir(parents=True)
    for folder in (tmp_path, saved.parent, saved.parent.parent, saved):
        assert n._models(folder) == saved
    with pytest.raises(FileNotFoundError):
        n.preflight(tmp_path)


def _fixture(tmp_path, monkeypatch):
    """Private, temporary fixture for exercising file checks with valid BC7 blocks."""
    name = "weave"
    root = tmp_path / name
    old = deepcopy(n._archive())
    row = old["materials"][name]
    code = n.d.c.compress(np.full((4, 4, 4), (128, 128, 255, 255), "u1"))
    chain = code * (n.L.chain // 16)
    tail = np.full((341, 4), 0.5, "<f2").tobytes()
    for channel in n.CHANNELS:
        n.pl.atomic(root / "tail" / (channel + ".half"), tail)
        n.pl.atomic(root / n.DIRECT / (channel + ".bc7"), chain)
    row["tail"], row["tail_files"] = n.SHA(tail * 3), [[n.SHA(tail), len(tail)]] * 3
    row["models"][n.DIRECT].update(chains=[[n.SHA(chain), len(chain)]] * 3, id=n.SHA(chain * 3))
    for arm in (n.B, n.X, n.FR3):
        fp = np.full(n.pl.FP[arm] // 2, 0.12, "<f2").tobytes()
        buf = n.pl.buffer(arm, fp)
        parts = [chain, chain[1024**2 :]] if arm == n.B else [chain]
        for i, part in enumerate(parts):
            n.pl.atomic(root / arm / f"chain{i}.bc7", part)
        n.pl.atomic(root / arm / "weights.fp16", fp)
        n.pl.atomic(root / arm / "uniform.f32", buf)
        raw = b"".join(parts) + fp
        row["models"][arm].update(
            chains=[[n.SHA(v), len(v)] for v in parts],
            id=n.SHA(raw),
            weights=n.SHA(fp),
            ubo=n.SHA(buf),
            storage=dict(sha=n.SHA(raw + tail * 3)),
        )
    old["fr1"][name] = n.SHA(n._fr1(fp))
    monkeypatch.setattr(n, "_archive", lambda: old)
    return chain + np.full(81, 0.12, "<f2").tobytes()


def test_export_bytes_are_checked_before_upload(tmp_path, monkeypatch):
    blob = _fixture(tmp_path, monkeypatch)
    out = tmp_path / "temporary"
    items = n._items(tmp_path, out, "weave", (blob, blob))
    assert items[n.FR1]["chains"] == items[n.FR3]["chains"]
    assert items[n.FR1]["images"] == items[n.FR3]["images"]
    assert items[n.FR1]["packed"] != items[n.FR3]["packed"]
    assert items[n.B]["chains"][1]["mips"] == 10
    assert items[n.BASE]["images"] == [] and n._fbr((blob, blob))[n.NEW] == n.SHA(blob)
    (tmp_path / "weave" / n.FR3 / "uniform.f32").write_bytes(Path(items[n.FR1]["packed"]).read_bytes())
    with pytest.raises(ValueError, match="deployment"):
        n._controls(tmp_path, "weave", out)
    with pytest.raises(ValueError):
        n._fbr((blob, blob[:-2]))


def test_streaming_mask_all_slots_and_bins(tmp_path):
    # Include a partial 96-row chunk and background outside target surfaces.
    codes = np.array([99, 137, 165, 188, 207, 225, 240], "u1")
    labels = np.array([[codes[i % 5], codes[j], codes[i // 5]] for i in range(21) for j in range(7)])
    im = np.zeros((2, 101, 148, 3), "u1")
    im[0, :, 1:] = labels
    im[1, -1, 1:] = labels
    raw = tmp_path / "mask.rgb"
    im.tofile(raw)
    got = np.asarray(n._mask(raw, 148, 101, 2))
    assert got.shape == (2, 21, 7) and (got[0] == 101).all() and (got[1] == 1).all()
    im[0, 0, 1] = (10, 10, 10)
    im.tofile(raw)
    with pytest.raises(ValueError, match="mask"):
        n._mask(raw, 148, 101, 2)


def _device():
    return dict(
        archive=n.bench.RAW28,
        gpu="test RTX 5060 Ti",
        system="Windows",
        driver="vulkan",
        method="forward_plus",
        engine=n.fbr_gpu.ENGINE,
        smoke=False,
        telemetry=dict(before=[], after=[]),
    )


def _compute_receipt(name):
    plan = deepcopy(n._rd_plan(False))
    times = [[i, j, a, 123] for i, row in enumerate(plan["orders"]) for j in range(1, 6) for a in row]
    arms = {}
    for label in n.ARMS:
        arm = n._actual(label)
        arms[label] = dict(
            shader_sha=n.SHA(n.bench.kernel(arm, plan["count"], False).encode()),
            uniform_bytes=n.UNIFORM[arm],
            spirv="a" * 64,
            values_sha="b" * 64,
            mixed=0,
            normal=[1.0, 1.0],
            packed_sha="c" * 64 if arm in n.FBR else n._ubo(name, arm),
            errors=np.zeros((41, 3)).tolist(),
            wrap=np.zeros((41, 3)).tolist(),
        )
    return dict(
        _device(),
        **plan,
        timings=times,
        skipped={},
        fr1_vs_fr3=0,
        name=name,
        arms=arms,
        payloads=dict.fromkeys(n.FBR, "f" * 64),
    )


@pytest.mark.parametrize("bad", ("timing", "fr1", "repeat", "backend", "wrap", "mixed", "spike"))
def test_rd_rejects_invalid_receipts(bad):
    rec = _compute_receipt("slot19")
    n.verify_compute(rec)
    if bad == "timing":
        rec["timings"][0][2] = rec["timings"][1][2]
    elif bad == "fr1":
        rec["arms"][n.FR1]["packed_sha"] = rec["arms"][n.FR3]["packed_sha"]
    elif bad == "repeat":
        rec["arms"][n.REPEAT]["values_sha"] = "e" * 64
    elif bad == "backend":
        rec["gpu"] = "software"
    elif bad == "wrap":
        rec["arms"][n.X]["wrap"][2][1:] = [0.026, 0.1]
    elif bad == "mixed":
        rec["arms"][n.X]["mixed"] = 0.001
    elif bad == "spike":
        rec["timings"][0][-1] = 99999999  # valid outliers must survive
        n.verify_compute(rec)
        return
    with pytest.raises(ValueError):
        n.verify_compute(rec)


def _scene_receipt(step=0):
    width, height = n.MASK_SIZE
    plan = n._scene_plan(width, height, step, False)[0]
    historical = json.loads((PC / "fbr002/performance/raw.json").read_bytes())["scene"][0]
    masks = step == "mask"
    bindings = {}
    for a in set(map(n._actual, plan["order"])):
        materials = {}
        for name in n.NAMES:
            item = dict(index=n.pl.TARGETS[name], surfaces=n._archive()["counts"][name])
            if not masks:
                basis = n.FR3 if a == n.FR1 else a
                fixture = historical["bindings"][basis]["materials"]["weave"]
                item["bound"] = fixture["bound"]
                if a != n.DIRECT:
                    item.update(
                        uniform_bytes=n.UNIFORM[a], packed_sha="c" * 64 if a in n.FBR else n._ubo(name, a)
                    )
            materials[name] = item
        bindings[a] = dict(materials=materials, shader=n.SHA(n._spatial(a).encode()))
    count = plan["count"]
    samples = {label: {k: [[2.0, 1.0, 0.1]] * count for k in n.TRACKS} for label in plan["order"]}
    if masks:
        samples["mask"] = {k: np.ones((count, 21, 7), "i8").tolist() for k in n.TRACKS}
    return dict(
        _device(),
        **plan,
        bindings=bindings,
        samples=samples,
        memory=historical["memory"][:1] * len(plan["order"]) * 2,
        assets=n.ASSETS_SHA,
        cameras=deepcopy(n._archive()["mask" if masks else "timing"]),
        camera_lock={"tree": False, "camera": False},
        changed=dict.fromkeys(plan["order"], 88),
        surfaces=103,
        taa=False,
        vsync=0,
        fps_limit=0,
        scale=1,
        payloads={name: dict.fromkeys(n.FBR, "f" * 64) for name in n.NAMES},
    )


def test_scene_integrity():
    rec = _scene_receipt()
    n.verify_scene(rec, *n.MASK_SIZE, 0)
    for key, bad in [("cameras", n.IMAGE_CAMERAS), ("samples", {}), ("order", n.order(1)), ("taa", True)]:
        with pytest.raises(ValueError):
            n.verify_scene(dict(rec, **{key: bad}), *n.MASK_SIZE, 0)
    rec["bindings"][n.FR1]["materials"]["slot24"]["bound"] = {"atlas": [1024, 1024, 11, 144]}
    with pytest.raises(ValueError, match="texture descriptors"):
        n.verify_scene(rec, *n.MASK_SIZE, 0)
    mask = _scene_receipt("mask")
    n.verify_scene(mask, *n.MASK_SIZE, "mask")
    mask["samples"]["mask"]["walk"][1][1][0] = 2560 * 1440
    with pytest.raises(ValueError, match="mask"):
        n.verify_scene(mask, *n.MASK_SIZE, "mask")


def test_png_and_rgb_errors(tmp_path):
    for label in ("reference", n.NEW):
        (tmp_path / label).mkdir()
    ref = np.random.default_rng(321).integers(0, 256, size=(3, 16, 32, 3), dtype="u1")
    ref.tofile(tmp_path / "reference/walk.rgb")
    np.bitwise_xor(ref, 1).tofile(tmp_path / n.NEW / "walk.rgb")
    hashes, sse = n._screens(tmp_path, n.NEW, "walk", (32, 16), 3)
    assert sse == [16 * 32 * 3] * 3 and len(set(hashes)) == 3
    for i, sha in enumerate(hashes):
        assert sha == n.pl.file_hash(tmp_path / n.NEW / f"walk-{i}.png")


def test_cross_process_integrity():
    computes = {name: _compute_receipt(name) for name in n.NAMES}
    first = _scene_receipt()
    with pytest.raises(ValueError, match="incomplete paired"):
        n.verify_pairing(computes, [first])
    first["bindings"][n.BASE]["materials"]["slot19"]["packed_sha"] = "b" * 64
    with pytest.raises(ValueError, match="compute vs scene"):
        n.verify_pairing(computes, [first])


def test_windows_archive_contract():
    old = n._archive()
    rec = json.loads((PC / "fbr002/performance/raw.json").read_bytes())
    assert rec["screens"]["cameras"] == n.IMAGE_CAMERAS and rec["coverage"]["cameras"] == old["mask"]
    for replay in rec["scene"]:
        assert replay["cameras"] == old["timing"]
        for arm, bindings in replay["bindings"].items():
            assert bindings["shader"] == n.SHA(n._spatial(arm).encode())
            for name, spec in bindings["materials"].items():
                n._check_bound(name, arm, spec)
    assert n.SHA((PC / "exp025/assets.json").read_bytes().replace(b"\r\n", b"\n")) == n.ASSETS_SHA
    for name in n.NAMES:
        assert n._ubo(name, n.FR1) != n._ubo(name, n.FR3)
        assert all(
            old["materials"][name]["models"][arm]["ubo_bytes"] == n.UNIFORM[arm]
            for arm in (n.B, n.X, n.FR3)
        )
