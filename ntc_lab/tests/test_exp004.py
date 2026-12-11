"""Unit & integration tests for EXP-004 (FNTC, staged ASTC closed loop, filtering, and Task 7 audit)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ntc_lab.codecs.astc_codec import OfficialASTCCodec, parse_astc_header, run_astc_material_baseline
from ntc_lab.data.pbr import MapSpec, MaterialSet
from ntc_lab.fntc_filtering import (
    build_material_mip_chain,
    probe_hardware_astc_support,
    run_filtering_and_mipmap_suite,
)
from ntc_lab.fntc_train import FNTCTrainSpec, trace_fntc_sample, train_fntc_model
from ntc_lab.models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCModel,
    apply_fntc_activation,
    enforce_wrap_boundary_inplace,
    evaluate_fntc_stages,
    feature_to_uint8_np,
    make_texel_center_uvs,
    quantize_feature_ste,
    sample_bilinear_repeat,
    sample_bilinear_repeat_trace,
    uint8_to_feature_np,
)


def _dummy_material(h: int = 64, w: int = 64, seed: int = 7) -> MaterialSet:
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(0, 1, h, endpoint=False), np.linspace(0, 1, w, endpoint=False), indexing="ij")
    albedo = np.stack(
        [
            0.3 + 0.5 * np.sin(2 * np.pi * xx) ** 2,
            0.2 + 0.6 * np.cos(2 * np.pi * yy) ** 2,
            0.4 + 0.3 * np.sin(4 * np.pi * (xx + yy)) ** 2,
        ],
        axis=-1,
    )
    nx = 0.3 * np.sin(4 * np.pi * xx)
    ny = 0.3 * np.cos(4 * np.pi * yy)
    nz = np.sqrt(np.maximum(1e-4, 1.0 - nx ** 2 - ny ** 2))
    normal = np.stack([(nx + 1) * 0.5, (ny + 1) * 0.5, (nz + 1) * 0.5], axis=-1)
    rough = 0.2 + 0.6 * xx
    ao = 0.5 + 0.4 * yy
    height = 0.5 + 0.3 * rng.random((h, w))
    tensor = np.concatenate([albedo, normal, rough[..., None], ao[..., None], height[..., None]], axis=-1).astype(
        np.float32
    )
    maps = [
        MapSpec("albedo", "Albedo", 0, 3, "sRGB"),
        MapSpec("normal", "NormalGL", 3, 3, "Linear"),
        MapSpec("roughness", "Roughness", 6, 1, "Linear"),
        MapSpec("ao", "AO", 7, 1, "Linear"),
        MapSpec("height", "Height", 8, 1, "Linear"),
    ]
    cnames = ["albedo_r", "albedo_g", "albedo_b", "normal_x", "normal_y", "normal_z", "roughness", "ao", "height"]
    return MaterialSet("dummy9", "test", "synth", "dummy9", "CC0", "", tensor, maps, cnames)


def test_exp003_trace_align_corners_true_audit() -> None:
    """Task 7: Prove exp003c_trace.json used align_corners=True with zero coordinate error."""
    repo = Path(__file__).resolve().parents[2]
    trace_path = repo / "ntc_lab" / "reports" / "exp003" / "exp003c_trace.json"
    if not trace_path.exists():
        pytest.skip("exp003c_trace.json not present")
    tr = json.loads(trace_path.read_text(encoding="utf-8"))
    sp = tr["sample_pixel"]
    u, v, x, y = float(sp["u"]), float(sp["v"]), float(sp["x"]), float(sp["y"])
    assert abs(u - (sp["px"] + 0.5) / 256.0) < 1e-12
    assert abs(v - (sp["py"] + 0.5) / 256.0) < 1e-12

    for lv in tr["step_2_to_4_grid_levels"]:
        res = int(lv["resolution"])
        ch = int(lv["channels"])
        gx_true = (x + 1.0) * 0.5 * (res - 1)
        gy_true = (y + 1.0) * 0.5 * (res - 1)
        assert np.allclose(lv["grid_coord_cont"], [gx_true, gy_true], atol=1e-7)

        # Verify against F.grid_sample(align_corners=True)
        g = torch.zeros(1, ch, res, res, dtype=torch.float32)
        c = lv["corners"]
        bef = lv["corner_features_before"]
        g[0, :, c["i0y"], c["i0x"]] = torch.tensor(bef["v00"])
        g[0, :, c["i0y"], c["i1x"]] = torch.tensor(bef["v10"])
        g[0, :, c["i1y"], c["i0x"]] = torch.tensor(bef["v01"])
        g[0, :, c["i1y"], c["i1x"]] = torch.tensor(bef["v11"])
        gs_true = (
            F.grid_sample(
                g,
                torch.tensor([[[[x, y]]]], dtype=torch.float32),
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )
            .squeeze()
            .numpy()
        )
        assert np.allclose(gs_true, np.array(lv["interpolated_level_latent"]), atol=1e-6)
        # Meanwhile align_corners=False gives completely different coordinates
        gx_false = u * res - 0.5
        assert abs(gx_false - lv["grid_coord_cont"][0]) > 0.03


def test_bilinear_repeat_matches_circular_grid_sample() -> None:
    """Verify deterministic sampler matches upstream `sampling.py` across seams & wrap UVs."""
    torch.manual_seed(42)
    grid = torch.randn(16, 20, 4, dtype=torch.float32, requires_grad=True)
    # Include interior, border, negative wrap, >1 wrap, and corner-wrap UVs
    uv = torch.tensor(
        [
            [0.5 / 20, 0.5 / 16],
            [0.999, 0.999],
            [-0.01, -0.02],
            [1.37, 2.83],
            [0.0, 0.0],
            [0.5, 0.5],
            [0.253, 0.771],
        ],
        dtype=torch.float32,
    )
    out_det = sample_bilinear_repeat(grid, uv)

    # Upstream reference in Core/Feature_Grid/sampling.py
    img_nchw = grid.permute(2, 0, 1).unsqueeze(0)
    padded = F.pad(img_nchw, (1, 1, 1, 1), mode="circular")
    uv_w = torch.remainder(uv, 1.0)
    scale = padded.new_tensor((20.0, 16.0))
    gs_grid = (2.0 * (uv_w * scale + 1.0) / (scale + 2.0) - 1.0).view(1, 1, -1, 2)
    out_ref = F.grid_sample(padded, gs_grid, mode="bilinear", align_corners=False).squeeze(0).squeeze(1).t()

    assert torch.allclose(out_det, out_ref, atol=1e-6)

    # Also check NumPy single-UV trace parity
    g_np = grid.detach().numpy()
    for i in range(uv.shape[0]):
        tr = sample_bilinear_repeat_trace(g_np, float(uv[i, 0]), float(uv[i, 1]))
        assert np.allclose(tr["z"], out_det[i].detach().numpy(), atol=1e-6)


def test_quantization_bijection_and_shader_offset() -> None:
    """Verify official [-255/512, +0.5] bijection vs Shader `u - 0.5` offset."""
    u8_all = np.arange(256, dtype=np.uint8)
    f_off = uint8_to_feature_np(u8_all, DEFAULT_QUANT_SPEC, dequant_mode="official")
    assert np.isclose(f_off[0], -255.0 / 512.0, atol=1e-7)
    assert np.isclose(f_off[-1], 255.0 / 512.0, atol=1e-7)
    assert np.all(feature_to_uint8_np(f_off, DEFAULT_QUANT_SPEC) == u8_all)

    f_shd = uint8_to_feature_np(u8_all, DEFAULT_QUANT_SPEC, dequant_mode="shader_minus_half")
    diff = np.abs(f_off - f_shd)
    assert np.isclose(diff.max(), 1.0 / 512.0, atol=1e-7)

    # STE gradient flow check
    x = torch.linspace(-0.4, 0.4, 17, requires_grad=True)
    y = quantize_feature_ste(x, DEFAULT_QUANT_SPEC)
    y.sum().backward()
    assert torch.allclose(x.grad, torch.ones_like(x))


def test_wrap_boundary_constraint_ties_edges_and_corners() -> None:
    g = torch.randn(16, 16, 4)
    enforce_wrap_boundary_inplace(g, strength=1.0)
    assert torch.allclose(g[:, 0, :], g[:, -1, :])
    assert torch.allclose(g[0, :, :], g[-1, :, :])
    assert torch.allclose(g[0, 0, :], g[-1, -1, :])


def test_decoder_variants_and_complexity() -> None:
    z = torch.tensor([[-4.0, -1.5, 0.0, 1.5, 4.0, 0.2, -0.2, 0.5]])
    for act in ("affine", "leaky_relu", "hard_gelu", "hard_swish", "exp003_mlp"):
        m = FNTCModel(32, 32, 9, preset="quality", activation=act, seed=0)
        stats = m.decoder.complexity_stats()
        if act != "exp003_mlp":
            assert stats["decoder_params"] == 81
            assert stats["decoder_bytes_fp32"] == 324
            assert stats["decoder_macs_per_texel"] == 72
        else:
            assert stats["decoder_params"] > 4000
        out = m.decoder(z)
        assert out.shape == (1, 9)

    hs = apply_fntc_activation(torch.tensor([-3.5, -1.5, 0.0, 3.0]), "hard_swish")
    assert np.allclose(hs.numpy(), [0.0, -0.375, 0.0, 3.0], atol=1e-6)


def test_staged_export_reload_closed_loop(tmp_path: Path) -> None:
    """Task 3 core invariant: real disk export & reload for FP32, RGBA8, ASTC 4x4/6x6/8x8."""
    mat = _dummy_material(64, 64)
    m = FNTCModel(64, 64, 9, preset="performance", activation="hard_swish", seed=1)
    spec = FNTCTrainSpec(steps=60, samples_per_step=2048, device="cpu", eval_every=60)
    train_fntc_model(m, mat, spec, seed=1)
    in_mem_recon = m.render_full_image()

    codec = OfficialASTCCodec()
    rows, recons = evaluate_fntc_stages(m, mat, tmp_path / "stages", astc_codec=codec, astc_quality="fast")
    assert [r["stage"] for r in rows] == ["fp32", "rgba8", "astc4x4", "astc6x6", "astc8x8"]

    # FP32 reload from disk matches in-memory render closely
    assert np.allclose(recons["fp32"], in_mem_recon, atol=1e-5)

    # Check exact ASTC file sizes & headers on disk
    by_stage = {r["stage"]: r for r in rows}
    # Performance 64x64 => grid0=64x64, grid1=32x32
    assert by_stage["rgba8"]["feature_payload_bytes"] == (64 * 64 + 32 * 32) * 4
    # ASTC 4x4: (16*16 + 8*8)*16 = 5120 B payload + 32 B headers
    assert by_stage["astc4x4"]["feature_payload_bytes"] == (16 * 16 + 8 * 8) * 16
    assert by_stage["astc4x4"]["feature_container_bytes"] == (16 * 16 + 8 * 8) * 16 + 32
    assert (tmp_path / "stages" / "astc6x6" / "grid0_astc6x6.astc").exists()
    hdr0 = parse_astc_header((tmp_path / "stages" / "astc6x6" / "grid0_astc6x6.astc").read_bytes())
    assert hdr0.block == "6x6" and hdr0.width == 64 and hdr0.height == 64

    # Linear (`-cl`) vs erroneous GPU sRGB (`srgb_gpu_decode`) or `-normal` diagnostic on latent payload
    rows_srgb, _ = evaluate_fntc_stages(
        m,
        mat,
        tmp_path / "stages_srgb",
        stages=("astc6x6",),
        astc_codec=codec,
        astc_quality="fast",
        color_mode="srgb_gpu_decode",
    )
    rows_norm, _ = evaluate_fntc_stages(
        m, mat, tmp_path / "stages_norm", stages=("astc6x6",), astc_codec=codec, astc_quality="fast", color_mode="normal"
    )
    assert by_stage["astc6x6"]["latent_mse"] < rows_srgb[0]["latent_mse"]
    assert by_stage["astc6x6"]["latent_mse"] < rows_norm[0]["latent_mse"]


def test_direct_astc_baseline_supports_high_blocks() -> None:
    mat = _dummy_material(64, 64)
    res12 = run_astc_material_baseline(mat, block="12x12", layout="packed", quality="fast")
    assert res12["block"] == "12x12"
    assert res12["bpp_raw"] < 3.5


def test_filtering_affine_commutativity_vs_nonlinear() -> None:
    """Task 4 math proof: affine decoder commutes with bilinear filter; nonlinear does not."""
    mat = _dummy_material(64, 64)
    m_aff = FNTCModel(64, 64, 9, preset="quality", activation="affine", output_clamp="none", seed=2)
    m_sw = FNTCModel(64, 64, 9, preset="quality", activation="hard_swish", output_clamp="ste_01", seed=2)

    # Train briefly so weights are non-trivial
    train_fntc_model(m_aff, mat, FNTCTrainSpec(steps=40, samples_per_step=2048, device="cpu"), seed=2)
    train_fntc_model(m_sw, mat, FNTCTrainSpec(steps=40, samples_per_step=2048, device="cpu"), seed=2)

    out_aff = run_filtering_and_mipmap_suite(
        m_aff, mat, tag="aff_noclamp", stage="fp32", max_mip=2, apply_clamp_before_filter=False
    )
    row_aff_sub = [r for r in out_aff["rows"] if r["filter_mode"] == "bilinear_subtexel"][0]
    assert row_aff_sub["ab_raw_max_abs"] < 1e-5

    out_sw = run_filtering_and_mipmap_suite(
        m_sw, mat, tag="sw_clamp", stage="fp32", max_mip=2, apply_clamp_before_filter=True
    )
    row_sw_sub = [r for r in out_sw["rows"] if r["filter_mode"] == "bilinear_subtexel"][0]
    assert row_sw_sub["ab_raw_max_abs"] > 1e-4

    # Trace check + hardware probe
    tr = trace_fntc_sample(m_sw, mat, 0.37, 0.61)
    assert len(tr["latent_8d"]) == 8 and len(tr["pred_clamped"]) == 9
    hw = probe_hardware_astc_support()
    assert hw["simulation_mode"] == "software_reference_simulation"


def test_fntc_explainer_js_math_exactness() -> None:
    """Verify docs/explainer/fntc_lab.js __FNTC_MATH__ matches PyTorch FNTCModel to <1e-5."""
    import base64
    import json
    import shutil
    import subprocess
    from pathlib import Path

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not installed")

    js_path = Path(__file__).resolve().parents[2] / "docs" / "explainer" / "fntc_lab.js"
    assert js_path.exists()

    m = FNTCModel(512, 512, 9, preset="performance", activation="hard_swish", use_grid_sample=False, seed=7)
    m.eval()
    with torch.no_grad():
        for g in m.grids:
            g.uniform_(-0.4, 0.4)
        m.decoder.linear.weight.uniform_(-0.8, 0.8)
        m.decoder.linear.bias.uniform_(-0.2, 0.2)

    u, v = (24.4 + 0.5) / 512.0, (18.7 + 0.5) / 512.0
    uv_t = torch.tensor([[u, v]], dtype=torch.float32)
    with torch.no_grad():
        z_pt = m.sample_latent(uv_t)
        pred_pt = m.decoder(z_pt)
        pred_clamped_pt = pred_pt.clamp(0.0, 1.0)[0].numpy()
        z_pt_np = z_pt[0].numpy()

    g0_patch = m.grids[0].detach().numpy()[:65, :65, :].astype(np.float32)
    g1_patch = m.grids[1].detach().numpy()[:33, :33, :].astype(np.float32)
    W = m.decoder.linear.weight.detach().numpy().tolist()
    b = m.decoder.linear.bias.detach().numpy().tolist()

    script = (
        f"require({json.dumps(str(js_path))});"
        f"const M = globalThis.__FNTC_MATH__;"
        f"const g0 = M.decodeF32({json.dumps(base64.b64encode(g0_patch.tobytes()).decode('ascii'))});"
        f"const g1 = M.decodeF32({json.dumps(base64.b64encode(g1_patch.tobytes()).decode('ascii'))});"
        f"const res = M.forwardAndCompareFilterOrder(g0, g1, 512, 256, {json.dumps(W)}, {json.dumps(b)}, {u}, {v}, 'hard_swish');"
        f"console.log(JSON.stringify({{z8: Array.from(res.z8), mb: Array.from(res.methodB.clamped)}}));"
    )
    out = subprocess.check_output([node_bin, "-"], input=script, text=True)
    parsed = json.loads(out)
    assert np.max(np.abs(np.array(parsed["z8"]) - z_pt_np)) < 1e-5
    assert np.max(np.abs(np.array(parsed["mb"]) - pred_clamped_pt)) < 1e-5

