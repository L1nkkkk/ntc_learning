"""EXP-008 Unit Tests:
- Task 0.1 Full mip chain byte accounting down to 1x1 (exact 198,690 B / 157,938 B / 158,594 B / 158,916 B checks)
- Task 0.2 Strict freeze of non-target grids during post-ASTC decoder refit & state equality
- Task 0.3 Reference anisotropic filter distinctness from isotropic trilinear
- Task 0.4 Physical GT filtering (linear albedo, vector normal normalize, circular wrap, texel center)
- Task 6 Exact algebraic equivalence of D1 and D2 3-fetch merged continuous LOD vs (1-t)T_l + t T_{l+1}
- Task 7.3 Exact lossless coordinate transform checks for D1, D2, D3, DualTex
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch

from ntc_lab.codecs.astc_codec import OfficialASTCCodec
from ntc_lab.data.pbr import MapSpec, MaterialSet
from ntc_lab.exp008_engine import (
    apply_latent_coordinate_optimization,
    compute_joint_mip_sensitivity_metric,
    refit_decoder_post_astc,
)
from ntc_lab.exp008_infra import (
    DualTexMultiscaleFNTCModel,
    SharedMipFNTCModel,
    build_physical_gt_mip_chain,
    build_physical_gt_mip_chain_phys,
    compute_exp008_byte_accounting,
    compute_full_astc_mip_chain_detail,
    encode_pyramid_astc,
    mip_chain_dims,
    sample_physical_gt_aniso_ref,
    sample_physical_gt_trilinear,
)
from ntc_lab.exp006_baseline import ASTCEncodeCache


def _make_synthetic_material(size: int = 32, seed: int = 0) -> MaterialSet:
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(0, 1, size, endpoint=False), np.linspace(0, 1, size, endpoint=False), indexing="ij")
    alb = np.stack([
        0.5 + 0.4 * np.sin(2 * np.pi * xx * 2.0),
        0.5 + 0.4 * np.cos(2 * np.pi * yy * 3.0),
        0.3 + 0.3 * np.sin(2 * np.pi * (xx + yy)),
    ], axis=-1)
    nx = 0.35 * np.sin(2 * np.pi * xx * 4.0)
    ny = 0.35 * np.cos(2 * np.pi * yy * 4.0)
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.05, 1.0))
    nrm = 0.5 * (np.stack([nx, ny, nz], axis=-1) + 1.0)
    rough = 0.2 + 0.6 * ((xx * 2 + yy) % 1.0)[..., None]
    ao = 0.7 + 0.25 * np.cos(2 * np.pi * xx)[..., None]
    height = rng.uniform(0.1, 0.9, size=(size, size, 1))
    tensor = np.clip(np.concatenate([alb, nrm, rough, ao, height], axis=-1), 0.0, 1.0).astype(np.float32)
    maps = [
        MapSpec(name="albedo", semantic="albedo", start_ch=0, num_ch=3, color_space="sRGB"),
        MapSpec(name="normal", semantic="normal_gl", start_ch=3, num_ch=3, color_space="Linear"),
        MapSpec(name="roughness", semantic="roughness", start_ch=6, num_ch=1, color_space="Linear"),
        MapSpec(name="ao", semantic="ao", start_ch=7, num_ch=1, color_space="Linear"),
        MapSpec(name="height", semantic="height", start_ch=8, num_ch=1, color_space="Linear"),
    ]
    return MaterialSet(
        name="synthetic_mat",
        category="synthetic",
        source="unit_test",
        asset_id="synth_0",
        license="MIT",
        source_url="local",
        tensor=tensor,
        maps=maps,
        channel_names=["albedo_r", "albedo_g", "albedo_b", "normal_x", "normal_y", "normal_z", "roughness", "ao", "height"],
    )


def test_task0_1_full_mip_chain_byte_accounting():
    # Exact EXP-007/EXP-008 specification values for 512x512, 9-channel PBR
    g0 = compute_full_astc_mip_chain_detail(512, 512, "6x6")
    g1 = compute_full_astc_mip_chain_detail(256, 256, "6x6")
    assert g0["num_levels"] == 10
    assert g0["levels"][-1]["height"] == 1 and g0["levels"][-1]["width"] == 1
    assert g0["full_chain_bytes"] == 158_432
    assert g1["full_chain_bytes"] == 40_096

    b0 = compute_exp008_byte_accounting(
        ref_height=512, ref_width=512,
        textures=[
            {"name": "G0", "height": 512, "width": 512, "block": "6x6"},
            {"name": "G1", "height": 256, "width": 256, "block": "6x6"},
        ],
        decoder_params=81,
    )
    assert b0["total_runtime_bytes_fp16"] == 198_690

    b1 = compute_exp008_byte_accounting(
        ref_height=512, ref_width=512,
        textures=[
            {"name": "G0", "height": 512, "width": 512, "block": "8x6"},
            {"name": "G1", "height": 256, "width": 256, "block": "6x6"},
        ],
        decoder_params=81,
    )
    assert b1["total_runtime_bytes_fp16"] == 157_938

    d1_model = SharedMipFNTCModel(512, 512, 9, mode="D1_fixed")
    d1_acc = d1_model.byte_accounting("6x6")
    assert d1_acc["decoder_params"] == 81
    assert d1_acc["total_runtime_bytes_fp16"] == 158_594

    d2_model = SharedMipFNTCModel(512, 512, 9, mode="D2_fixed_mod")
    d2_acc = d2_model.byte_accounting("6x6")
    assert d2_acc["decoder_params"] == 242  # 72 + 80 + 90
    assert d2_acc["decoder_bytes_fp16"] == 484
    assert d2_acc["total_runtime_bytes_fp16"] == 158_916
    assert abs(d2_acc["savings_vs_b0_pct"] - 20.0181) < 0.01

    # Non-power-of-two mip chain (e.g., 480x480)
    dims_480 = mip_chain_dims(480, 480)
    assert dims_480[0] == (480, 480) and dims_480[-1] == (1, 1)


def test_task0_1_real_astcenc_down_to_1x1(tmp_path):
    codec = OfficialASTCCodec(block="6x6", quality="fastest")
    cache = ASTCEncodeCache(tmp_path / "astc_cache")
    grids = [np.zeros((s, s, 4), dtype=np.float32) for s in (16, 8, 4, 2, 1)]
    dec, blobs, meta = encode_pyramid_astc(grids, codec, cache, encode_down_to_1x1=True)
    assert len(dec) == 5
    assert meta["max_encoded_mip"] == 4
    # 16x16 (3*3*16=144) + 8x8 (2*2*16=64) + 4x4 (16) + 2x2 (16) + 1x1 (16) = 256 B
    assert meta["net_payload_bytes"] == 256
    assert all(len(b) > 16 for b in blobs)


def test_task0_2_post_astc_refit_freezes_grids():
    mat = _make_synthetic_material(32, seed=1)
    model = SharedMipFNTCModel(32, 32, mat.num_channels, mode="D2_fixed_mod", seed=0)
    gt_raw = build_physical_gt_mip_chain(mat)
    gt_phys = build_physical_gt_mip_chain_phys(mat)
    before = [g.detach().clone() for g in model.grids]
    w_before = model.W.detach().clone()
    refit_decoder_post_astc(model, mat, gt_raw, gt_phys, steps=10, samples_per_step=256, seed=0)
    for b_g, a_g in zip(before, model.grids):
        assert torch.equal(b_g, a_g), "Frozen feature grids mutated during refit!"
        assert a_g.requires_grad is True  # Restored cleanly
    assert not torch.equal(w_before, model.W), "Decoder weight failed to update!"


def test_task0_3_0_4_physical_gt_sampler_and_aniso_ref():
    mat = _make_synthetic_material(32, seed=2)
    gt_raw = build_physical_gt_mip_chain(mat)
    gt_phys = build_physical_gt_mip_chain_phys(mat)
    assert len(gt_raw) == 6  # 32, 16, 8, 4, 2, 1

    # Check normal vectors at coarser mips remain unit length in [-1, 1]
    n_mip2 = gt_raw[2][..., 3:6] * 2.0 - 1.0
    norms = torch.linalg.norm(n_mip2, dim=-1)
    assert torch.max(torch.abs(norms - 1.0)).item() < 1e-4

    # Check texel center & circular wrap invariance: sample at (u, v) vs (u+1, v-2)
    uv0 = torch.tensor([[0.25 / 32.0, 0.5 / 32.0], [15.5 / 32.0, 31.5 / 32.0]], dtype=torch.float32)
    uv1 = uv0 + torch.tensor([[1.0, -2.0]], dtype=torch.float32)
    s0 = sample_physical_gt_trilinear(gt_phys, uv0, 0.0, mat)
    s1 = sample_physical_gt_trilinear(gt_phys, uv1, 0.0, mat)
    assert torch.max(torch.abs(s0 - s1)).item() < 1e-6

    # Check texel center matches exact GT raster pixel at mip 0
    uv_px = torch.tensor([[(3 + 0.5) / 32.0, (5 + 0.5) / 32.0]], dtype=torch.float32)
    s_px = sample_physical_gt_trilinear(gt_phys, uv_px, 0.0, mat)[0]
    assert torch.max(torch.abs(s_px - gt_raw[0][5, 3])).item() < 1e-5

    # Check true anisotropic reference differs meaningfully from isotropic trilinear at 1.5
    uv_grid = torch.rand((64, 2), dtype=torch.float32)
    tril_15 = sample_physical_gt_trilinear(gt_phys, uv_grid, 1.5, mat)
    ddx = torch.tensor([[4.0 / 32.0, 0.0]], dtype=torch.float32).expand(64, 2)
    ddy = torch.tensor([[0.0, 2.0 / 32.0]], dtype=torch.float32).expand(64, 2)
    aniso = sample_physical_gt_aniso_ref(gt_phys, uv_grid, ddx, ddy, mat)
    assert torch.mean(torch.abs(aniso - tril_15)).item() > 1e-3


def test_task6_continuous_lod_exact_algebraic_equivalence():
    torch.manual_seed(123)
    uv = torch.rand((256, 2), dtype=torch.float32)
    for mode in ("D1_fixed", "D1_bias", "D1_scalar", "D2_fixed_mod"):
        m = SharedMipFNTCModel(64, 64, 9, mode=mode, boundary_mode="zero", seed=7)
        with torch.no_grad():
            if m.s_raw is not None:
                m.s_raw.uniform_(0.6, 1.4)
            if m.a_scalar is not None:
                m.a_scalar.uniform_(0.7, 1.3)
            if m.b_indep is not None:
                m.b_indep.uniform_(-0.2, 0.2)
        m.eval()
        # Check BOTH even-start (0.37, 2.65) and odd-start (1.42, 3.81) and tail boundary (5.3)
        for lf in (0.37, 1.42, 2.65, 3.81, 5.30):
            merged = m.decode_continuous_lod_raw(uv, lf, use_merged_fast_path=True)
            naive = m.decode_continuous_lod_raw(uv, lf, use_merged_fast_path=False)
            max_err = float(torch.max(torch.abs(merged - naive)).item())
            assert max_err < 1e-5, f"Mode {mode} @ LOD {lf} mismatch: {max_err}"


def test_task7_3_coordinate_optimization_lossless_equivalence():
    mat = _make_synthetic_material(32, seed=4)
    # 1. Fixed-role & sliding shared-decoder models MUST absorb group/global transforms losslessly!
    for mode, bnd, cm in (
        ("D1_fixed", "zero", "even_odd_rot"),
        ("D1_bias", "zero", "even_odd_rot"),
        ("D1_scalar", "zero", "even_odd_rot"),
        ("G2_grouped", "zero", "even_odd_rot"),
        ("A1_sliding", "zero", "global_rot"),
        ("A3_3mip", "zero", "global_rot"),
        ("E2_sliding_mod", "zero", "dyn_range"),
        ("D3_fixed_4x4", "zero", "per_mip_rot"),
    ):
        kwargs = {"r_param": "full"} if mode == "D3_fixed_4x4" else {}
        m = SharedMipFNTCModel(32, 32, 9, mode=mode, boundary_mode=bnd, seed=1, **kwargs)
        with torch.no_grad():
            for g in m.grids:
                g.mul_(0.3).add_(0.04 if (bnd == "clamp_last" or mode in ("D2_fixed_mod", "E2_sliding_mod", "D3_fixed_4x4")) else 0.0)
            if m.a_scalar is not None:
                m.a_scalar.uniform_(0.7, 1.3)
            if m.s_raw is not None:
                m.s_raw.uniform_(0.7, 1.3)
        info = apply_latent_coordinate_optimization(m, mat, coord_mode=cm, clip_quantile=0.0)
        assert info["lossless_absorbed"] is True, f"{mode}({bnd})+{cm} not lossless: {info}"
        assert info["max_fp32_drift"] < 1e-4, f"{mode}({bnd})+{cm} drift={info['max_fp32_drift']}"

    # D1_fixed(clamp_last) is lossless on all mips except the 1x1 tail where clamp_last crosses parity
    from ntc_lab.models.fntc import make_texel_center_uvs
    m_cl = SharedMipFNTCModel(32, 32, 9, mode="D1_fixed", boundary_mode="clamp_last", seed=1)
    with torch.no_grad():
        for g in m_cl.grids:
            g.mul_(0.3).add_(0.04)
    uv_cl = make_texel_center_uvs(32, 32)
    bef_cl = [m_cl.decode_continuous_lod_raw(uv_cl, float(lv)).detach().clone() for lv in range(m_cl.num_levels - 1)]
    apply_latent_coordinate_optimization(m_cl, mat, coord_mode="even_odd_rot", clip_quantile=0.0)
    for lv, b_out in enumerate(bef_cl):
        drift_lv = float(torch.max(torch.abs(m_cl.decode_continuous_lod_raw(uv_cl, float(lv)) - b_out)).item())
        assert drift_lv < 1e-4, f"D1_fixed(clamp_last) lod={lv} drift={drift_lv}"

    # 2. D2 + dyn_range (100% lossless!)
    m_d2 = SharedMipFNTCModel(32, 32, 9, mode="D2_fixed_mod", s_param="direct", seed=3)
    with torch.no_grad():
        for g in m_d2.grids:
            g.mul_(0.3).add_(0.05)  # off-center narrow dynamic range
        m_d2.s_raw.uniform_(0.8, 1.2)
    info_d2 = apply_latent_coordinate_optimization(m_d2, mat, coord_mode="dyn_range", clip_quantile=0.0)
    assert info_d2["lossless_absorbed"] is True
    assert info_d2["max_fp32_drift"] < 1e-4

    # 3. D3 + per_mip_rot (100% lossless!)
    m_d3 = SharedMipFNTCModel(32, 32, 9, mode="D3_fixed_4x4", r_param="full", seed=5)
    with torch.no_grad():
        for g in m_d3.grids:
            g.mul_(0.25).add_(-0.04)
    info_d3 = apply_latent_coordinate_optimization(m_d3, mat, coord_mode="per_mip_rot", clip_quantile=0.0)
    assert info_d3["lossless_absorbed"] is True
    assert info_d3["max_fp32_drift"] < 1e-4

    # 4. DualTex + even_odd_rot (100% lossless per texture!)
    m_dual = DualTexMultiscaleFNTCModel(32, 32, 9, (32, 32), (16, 16), activation="hard_swish", seed=6)
    with torch.no_grad():
        for g in m_dual.pyr0:
            g.mul_(0.3).add_(0.03)
    info_dual = apply_latent_coordinate_optimization(m_dual, mat, coord_mode="even_odd_rot", clip_quantile=0.0)
    assert info_dual["lossless_absorbed"] is True
    assert info_dual["max_fp32_drift"] < 1e-4


def test_task5_4_sparse_bilinear_upsample_and_freq_rank():
    from ntc_lab.exp008_conflict_diag import build_sparse_bilinear_upsample_matrix, compute_high_freq_residual_rank
    from ntc_lab.exp008_infra import sample_bilinear_repeat_fast
    from ntc_lab.models.fntc import make_texel_center_uvs

    rng = np.random.default_rng(7)
    coarse = rng.normal(size=(16, 16, 4)).astype(np.float32)
    U = build_sparse_bilinear_upsample_matrix(16, 16, 32, 32)
    sp_up = (U @ coarse.reshape(-1, 4)).reshape(32, 32, 4)
    uv = make_texel_center_uvs(32, 32)
    tc_up = sample_bilinear_repeat_fast(torch.from_numpy(coarse), uv).view(32, 32, 4).numpy()
    assert float(np.max(np.abs(sp_up - tc_up))) < 1e-5

    mat = _make_synthetic_material(32, seed=9)
    rows = compute_high_freq_residual_rank(mat, phase="test", use_3mip_joint=True)
    assert len(rows) == 2
    assert rows[0]["best_4d_approx_mse"] <= rows[0]["residual_mse_total"] + 1e-10
    assert rows[0]["best_4d_psnr_upper_bound"] > 0.0


def test_task9_scale_offsets_jacobian_and_matched_dual_accounting():
    m = SharedMipFNTCModel(32, 32, 9, mode="D2_fixed_mod", scale_offsets=(0.0, 1.5), seed=0)
    affected_m2 = m.affected_lods_for_mip(2)
    # At LOD 0: 0+1.5=1.5 -> touches mip 1 & 2! At LOD 1: 1+1.5=2.5 -> touches mip 2 & 3! At LOD 2: 2+0=2!
    assert 0 in affected_m2 and 1 in affected_m2 and 2 in affected_m2
    J_0_2 = m.effective_jacobian_for_lod_mip(0, 2)
    assert J_0_2 is not None and J_0_2.shape == (9, 4)

    # Non-512 matched-budget DualTex accounting relative to 512 ref
    m_d = DualTexMultiscaleFNTCModel(512, 512, 9, (384, 384), (256, 256), seed=0)
    acct = m_d.byte_accounting("6x5", "6x5", ref_height=512, ref_width=512)
    assert acct["total_runtime_bytes_fp16"] > 100_000 and acct["bpp_full_mip_runtime"] < 5.0


def test_select_blocks_batched_fast_path_exact_equivalence(tmp_path):
    from ntc_lab.codecs.astc_codec import OfficialASTCCodec
    from ntc_lab.exp006_baseline import ASTCEncodeCache
    from ntc_lab.exp008_engine import select_blocks_joint_multilod

    mat = _make_synthetic_material(32, seed=11)
    gt_raw = build_physical_gt_mip_chain(mat, device=torch.device("cpu"))
    gt_phys = build_physical_gt_mip_chain_phys(mat, device=torch.device("cpu"))
    c6 = OfficialASTCCodec(block="6x6", quality="fastest")
    cache = ASTCEncodeCache(tmp_path / "astc_cache", quality="fastest")

    for make_fn in (
        lambda: SharedMipFNTCModel(32, 32, 9, mode="D2_fixed_mod", seed=2),
        lambda: SharedMipFNTCModel(32, 32, 9, mode="D3_fixed_4x4", r_param="full", seed=2),
        lambda: SharedMipFNTCModel(32, 32, 9, mode="A3_3mip", seed=2),
        lambda: SharedMipFNTCModel(32, 32, 9, mode="D2_fixed_mod", scale_offsets=(0.0, 1.5), seed=2),
    ):
        m_fast = make_fn()
        with torch.no_grad():
            if m_fast.s_raw is not None:
                m_fast.s_raw.uniform_(0.7, 1.3)
        m_ref = copy.deepcopy(m_fast)
        codecs = [c6]
        r_fast = select_blocks_joint_multilod(m_fast, mat, gt_raw, gt_phys, codecs, cache, use_batched_fast_path=True)
        r_ref = select_blocks_joint_multilod(m_ref, mat, gt_raw, gt_phys, codecs, cache, use_batched_fast_path=False)
        assert r_fast["blocks_swapped"] == r_ref["blocks_swapped"]
        for gf, gr in zip(m_fast.grids, m_ref.grids):
            assert torch.max(torch.abs(gf - gr)).item() < 1e-6

    md_fast = DualTexMultiscaleFNTCModel(32, 32, 9, (32, 32), (16, 16), activation="affine", seed=3)
    md_ref = copy.deepcopy(md_fast)
    rf = select_blocks_joint_multilod(md_fast, mat, gt_raw, gt_phys, [c6, c6], cache, use_batched_fast_path=True)
    rr = select_blocks_joint_multilod(md_ref, mat, gt_raw, gt_phys, [c6, c6], cache, use_batched_fast_path=False)
    assert rf["blocks_swapped"] == rr["blocks_swapped"]
    for gf, gr in zip(list(md_fast.pyr0) + list(md_fast.pyr1), list(md_ref.pyr0) + list(md_ref.pyr1)):
        assert torch.max(torch.abs(gf - gr)).item() < 1e-6


def test_exp008_cli_task0_smoke():
    from ntc_lab import cli
    rc = cli.main(["exp008", "--config", "configs/exp008_shared_mip.yaml", "--phases", "phase1", "--tasks", "0"])
    assert rc == 0
