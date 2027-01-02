"""Unit tests for FBR-006 (CPU only, real ISPC BC7 + independent texture2ddecoder verification)."""

import copy
import json
from types import SimpleNamespace

import pytest

import common6 as c6
import common5
import deploy6 as d6
import learn6 as l6
import score6 as s6
from common6 import ARMS, L, c, m, np, p, signature, torch


@pytest.fixture(scope="module")
def phys6():
    rng = np.random.default_rng(606)
    return [rng.uniform(0.02, 0.96, (n, n, 9)).astype(np.float32) for n in L.dims]


@pytest.fixture
def tiny_layout(monkeypatch):
    dims = (16, 8, 8, 8, 8, 8, 8, 8, 4, 2, 1)
    sizes = tuple(16 * ((n + 3) // 4) ** 2 for n in dims)
    lay = SimpleNamespace(
        dims=dims, off=np.cumsum([0] + [n * n for n in dims]), sizes=sizes, chain=sum(sizes)
    )
    monkeypatch.setattr(c6, "L", lay)
    monkeypatch.setattr(d6, "L", lay)
    monkeypatch.setattr(s6, "L", lay)
    return lay


@pytest.mark.parametrize("arm", ARMS)
def test_torch_numpy_decoder_parity_and_hardware_order(arm):
    rng = np.random.default_rng(701)
    z11 = rng.uniform(-0.4, 0.4, (11, 37, 4)).astype(np.float32)
    head = rng.normal(0.0, 0.2, c6.head_size(arm)).astype(np.float32)

    out_t = c6.forward6(torch.from_numpy(z11), torch.from_numpy(head), arm).numpy()
    z21_np = m.interleave(torch.from_numpy(z11)).numpy()
    lods21 = (np.arange(21, dtype=np.float64) / 2.0)[:, None]
    out_np = c6.decode_np(z21_np, head, arm, lods21)
    np.testing.assert_allclose(out_t, out_np, rtol=1e-5, atol=2e-6)

    if arm == "pure":
        # Pure matches FBR-005 exactly and commutes with trilinear interpolation.
        w_f5 = np.column_stack([head[:36].reshape(9, 4), head[36:45]])
        out_f5 = m.interleave(common5.forward5(torch.from_numpy(z11), torch.from_numpy(w_f5), "pure")).numpy()
        np.testing.assert_allclose(out_t, out_f5, rtol=1e-5, atol=2e-6)
    elif arm in ("pure_quad", "pure_res4"):
        # Nonlinear heads decode AFTER feature interpolation (distinct from output interpolation).
        int_out = c6.decode_np(z11, head, arm)
        naive_half = 0.5 * (int_out[:-1] + int_out[1:])
        assert np.max(np.abs(out_np[1::2] - naive_half)) > 1e-4


def test_identity_initialization_matches_pure(phys6):
    g0, h0, _ = l6.initialize(phys6, "pure")
    rng = np.random.default_rng(702)
    z = rng.uniform(-0.4, 0.4, (21, 16, 4)).astype(np.float32)
    lods = (np.arange(21, dtype=np.float64) / 2.0)[:, None]
    ref = c6.decode_np(z, h0, "pure", lods)
    for arm in ARMS[1:]:
        g, h, _ = l6.initialize(phys6, arm)
        np.testing.assert_array_equal(g, g0)
        out = c6.decode_np(z, h, arm, lods)
        np.testing.assert_allclose(out, ref, atol=1e-6)


@pytest.mark.parametrize("arm", ARMS)
def test_jacobian_metric_matches_autograd(arm):
    rng = np.random.default_rng(703)
    pts = rng.uniform(-0.4, 0.4, (64, 4)).astype(np.float64)
    head = rng.normal(0.0, 0.25, c6.head_size(arm)).astype(np.float64)
    lod = 2.5
    root = c6.jacobian_metric_root(pts, head, arm, lod)
    metric = root.T @ root

    d_vec = torch.tensor([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0], dtype=torch.float64)
    h_t = torch.tensor(head, dtype=torch.float64)
    expected = np.zeros((4, 4), dtype=np.float64)
    for row in pts:
        z_t = torch.tensor(row, dtype=torch.float64, requires_grad=True)
        jac = torch.autograd.functional.jacobian(
            lambda x: c6.decode_torch(x, h_t, arm, lod if arm == "pure_lod" else None), z_t
        )
        expected += (jac.T @ (d_vec[:, None] * jac)).numpy()
    expected /= len(pts)
    np.testing.assert_allclose(metric, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("arm", ARMS)
def test_ubo_packing_and_shader_generation(arm, tiny_layout):
    rng = np.random.default_rng(704)
    chain = bytes([64] * 16) * (tiny_layout.chain // 16)
    head = rng.normal(0.0, 0.2, c6.head_size(arm)).astype(np.float32)
    blob = c6.pack6(chain, head, arm, tiny_layout)
    ubo = c6.pack_ubo(blob, arm, tiny_layout)
    assert len(ubo) == c6.UBO_BYTES[arm]
    glsl = c6.shader_core(arm)
    assert "textureLod(atlas, p, l)" in glsl and "if (" not in glsl and "if(" not in glsl


def test_block_lowrank_regularizer_zero_on_rank1_plus_free():
    # 3 collinear channels + 1 completely independent channel -> 3+1 residual must be ~0.
    rng = np.random.default_rng(705)
    grid = np.zeros((L.off[-1], 4), dtype=np.float32)
    for f in range(4):
        n = L.dims[f]
        t = rng.uniform(-0.3, 0.3, (n, n, 1)).astype(np.float32)
        indep = rng.uniform(-0.3, 0.3, (n, n, 1)).astype(np.float32)
        layer = np.concatenate([t * 1.0, t * -0.5, t * 0.8, indep], axis=-1)
        m.split(grid, L)[f][:] = layer
    uv = torch.from_numpy(m.points(16, 123))
    reg = l6._block_lowrank_reg(torch.from_numpy(grid), uv, 1.0)
    assert float(reg) < 1e-6


@pytest.mark.parametrize("arm", ("pure_quad", "pure_res4", "pure_lod"))
def test_smoke_train_interrupt_resume_and_determinism(arm, phys6, tmp_path):
    def run(where, emit=lambda s: None):
        return l6.train(
            tmp_path / where, arm, phys6, "cpu", "eager", True, emit,
            loss_mode="post", nl_reg=1e-4, block_reg=1e-3 if arm == "pure_res4" else 0.0,
        )

    def interrupt(msg):
        if "current=6/8" in msg:
            raise InterruptedError()

    with pytest.raises(InterruptedError):
        run("resumed", interrupt)
    grid, head, log = run("resumed")
    assert grid.shape == (L.off[-1], 4) and head.shape == (c6.head_size(arm),)
    _, _, direct_log = run("direct")
    assert direct_log["final"] == log["final"]
    assert [s["trace"] for s in direct_log["stages"]] == [s["trace"] for s in log["stages"]]


@pytest.mark.parametrize("arm,codec", [("pure", "fast5"), ("pure_quad", "plane"), ("pure_res4", "plane"), ("pure_lod", "fast5")])
def test_deploy_real_bc7_and_exhaustive_rescore(arm, codec, tiny_layout):
    rng = np.random.default_rng(706)
    grid = rng.uniform(-0.35, 0.35, (tiny_layout.off[-1], 4)).astype(np.float32)
    head = rng.normal(0.0, 0.16, c6.head_size(arm)).astype(np.float32)
    # Place reasonable biases near 0.5..0.9 for valid normals.
    if arm == "pure":
        head[36:45] = [0.5, 0.45, 0.52, 0.48, 0.51, 0.90, 0.35, 0.40, 0.85]
    elif arm == "pure_quad":
        head[72:81] = [0.5, 0.45, 0.52, 0.48, 0.51, 0.90, 0.35, 0.40, 0.85]
    elif arm == "pure_res4":
        head[92:101] = [0.5, 0.45, 0.52, 0.48, 0.51, 0.90, 0.35, 0.40, 0.85]
    else:
        head[36:45] = head[81:90] = [0.5, 0.45, 0.52, 0.48, 0.51, 0.90, 0.35, 0.40, 0.85]

    phys = [rng.uniform(0.02, 0.96, (n, n, 9)).astype(np.float32) for n in tiny_layout.dims]
    exports, log = d6.deploy(arm, grid, head, phys, "cpu", True, lambda s: None, codec=codec)
    d6.verify_log(json.loads(json.dumps(log)), arm, True)
    assert log["candidates"] == (5 if codec == "fast5" else 18)
    assert log["selection"]["after"] <= log["selection"]["before"] + 1e-8
    assert log["selection"]["replay_max"] <= 5e-5
    assert exports["selected"][: tiny_layout.chain] == exports["refit"][: tiny_layout.chain]

    # Verify independent 81-LOD hardware-order scoring runs cleanly on all 6 stages.
    uv = m.points(8, 33101)
    gt = s6.measure.reference(phys, uv)
    g_ref, h_ref = c6.unpack6(exports["refit"], arm, tiny_layout)
    rows = s6.rows6(g_ref, h_ref, uv, arm, gt, tiny_layout)
    assert len(rows) == 81 and all(r[0] > 0 for r in rows)

    # Tamper check.
    bad = copy.deepcopy(log)
    bad["selection"]["levels"][0]["covered"] = 0
    with pytest.raises(ValueError, match="coverage"):
        d6.verify_log(bad, arm, True)
