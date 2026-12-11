"""Unit and integration tests for EXP-007 (Compression-Native FNTC)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ntc_lab.codecs.astc_codec import OfficialASTCCodec
from ntc_lab.data.pbr import MapSpec, MaterialSet
from ntc_lab.exp007_multiscale import compute_hw_lod_general
from ntc_lab.exp007_native_param import (
    ContinuousEndpointGrid,
    LegalASTCNativeGrid,
    build_curated_legal_mode_bank,
)
from ntc_lab.exp007_optimizer import (
    StrictOptimizationBudget,
    build_optimizer_candidate_space,
    compute_exact_candidate_footprints,
    select_strict_budget_plan,
)
from ntc_lab.exp007_semantics import SemanticFNTCModel


def _dummy_pbr_mat(h: int = 64, w: int = 64, channels: int = 9) -> MaterialSet:
    rng = np.random.default_rng(123)
    t = rng.uniform(0.15, 0.85, size=(h, w, channels)).astype(np.float32)
    # Valid upper-hemisphere normals in [0, 1]
    nvec = rng.uniform(-0.4, 0.4, size=(h, w, 3)).astype(np.float32)
    nvec[..., 2] = np.abs(nvec[..., 2]) + 0.5
    nvec /= np.linalg.norm(nvec, axis=-1, keepdims=True)
    t[..., 3:6] = 0.5 * (nvec + 1.0)
    maps = [
        MapSpec("albedo", "albedo", 0, 3, "sRGB"),
        MapSpec("normal", "normal", 3, 3, "Linear"),
        MapSpec("roughness", "roughness", 6, 1, "Linear"),
        MapSpec("ao", "ao", 7, 1, "Linear"),
    ]
    names = ["albedo_r", "albedo_g", "albedo_b", "normal_x", "normal_y", "normal_z", "roughness", "ao"]
    if channels >= 9:
        maps.append(MapSpec("height", "height", 8, 1, "Linear"))
        names.append("height")
    return MaterialSet(
        name=f"dummy_pbr_{h}",
        category="test",
        source="synthetic",
        asset_id="0",
        license="MIT",
        source_url="local",
        tensor=t,
        maps=maps,
        channel_names=names,
    )


def test_n1_continuous_endpoint_grid_autograd_fd() -> None:
    torch.manual_seed(0)
    for part_count, is_dp, xw, yw in ((1, False, 5, 5), (1, True, 5, 5), (2, False, 4, 4)):
        g = ContinuousEndpointGrid(
            12, 12, 6, 6, xw, yw, part_count=part_count, dual_plane=is_dp, seed=1
        ).double()
        with torch.no_grad():
            g.e0.uniform_(-0.3, 0.3)
            g.e1.uniform_(-0.3, 0.3)
            g.w1.uniform_(0.1, 0.9)
            if g.w2 is not None:
                g.w2.uniform_(0.1, 0.9)

        def _loss_fn() -> torch.Tensor:
            rec = g.reconstruct_grid()
            return torch.sum(rec * rec * 0.5)

        l0 = _loss_fn()
        l0.backward()
        grad_e0 = g.e0.grad.clone()
        grad_w1 = g.w1.grad.clone()

        eps = 1e-6
        with torch.no_grad():
            g.e0[0, 0, 1] += eps
            lp = float(_loss_fn())
            g.e0[0, 0, 1] -= 2.0 * eps
            lm = float(_loss_fn())
            g.e0[0, 0, 1] += eps
        fd_e0 = (lp - lm) / (2.0 * eps)
        assert abs(fd_e0 - float(grad_e0[0, 0, 1])) / max(abs(fd_e0), 1e-8) < 1e-6

        with torch.no_grad():
            g.w1[0, 2] += eps
            lp_w = float(_loss_fn())
            g.w1[0, 2] -= 2.0 * eps
            lm_w = float(_loss_fn())
            g.w1[0, 2] += eps
        fd_w1 = (lp_w - lm_w) / (2.0 * eps)
        assert abs(fd_w1 - float(grad_w1[0, 2])) / max(abs(fd_w1), 1e-8) < 1e-6


def test_n3_legal_128bit_export_non_divisible_and_blue_contraction(tmp_path: Path) -> None:
    codec6 = OfficialASTCCodec(block="6x6", quality="medium")
    bank6 = build_curated_legal_mode_bank(6, 6)
    rng = np.random.default_rng(9)
    # Non-divisible size 17x19 @ 6x6 => 3x4 blocks with edge padding
    grid_np = rng.uniform(-0.35, 0.35, size=(17, 19, 4)).astype(np.float32)
    ng = LegalASTCNativeGrid.from_uniform_mode(17, 19, 6, 6, bank6[1], init_grid_np=grid_np)
    # Force one block to trigger CEM-12 blue-contraction (sum(e0_rgb) > sum(e1_rgb))
    with torch.no_grad():
        ng.e0[0, 0] = torch.tensor([0.35, 0.30, 0.25, 0.10])
        ng.e1[0, 0] = torch.tensor([-0.30, -0.25, -0.20, -0.10])

    raw_bytes, dec_py = ng.export_legal_astc_bytes(astc_codec=codec6)
    assert len(raw_bytes) == 16 + 3 * 4 * 16
    p = tmp_path / "nondiv.astc"
    p.write_bytes(raw_bytes)
    u8_off, _ = codec6.decode_file_to_rgba(p, color_profile="linear")
    u8_ste = np.clip(np.round((ng.reconstruct_grid(quantize_ste=True).detach().numpy() + 0.5) * 256.0 - 0.5), 0.0, 255.0).astype(np.uint8)

    # Compare official astcenc decode vs exact Python exporter decode
    from ntc_lab.models.fntc import DEFAULT_QUANT_SPEC, uint8_to_feature_np

    dec_off = uint8_to_feature_np(u8_off, DEFAULT_QUANT_SPEC, dequant_mode="official")
    assert np.max(np.abs(dec_py - dec_off)) < 1e-6
    assert np.mean(np.abs(u8_ste.astype(np.int32) - u8_off.astype(np.int32))) <= 1.0


def test_semantic_fold_color_transform_exactness() -> None:
    mat = _dummy_pbr_mat(32, 32, 9)
    uv = torch.rand(128, 2)
    for cm in ("ycocg", "pca"):
        m = SemanticFNTCModel(mat, res0=(32, 32), res1=(16, 16), normal_mode="xy", color_mode=cm, seed=3)
        m.eval()
        with torch.no_grad():
            y_before = m(uv).clone()
        m.fold_color_transform_into_affine()
        assert m.color_mode == "srgb"
        assert m.extra_runtime_ops_and_meta()["decoder_extra_scalar_ops"] == 5  # only XY normal sqrt
        with torch.no_grad():
            y_after = m(uv).clone()
        assert torch.max(torch.abs(y_before - y_after)).item() < 1e-5
        # Verify recovered normal is unit length in [-1, 1]
        nxyz = y_after[:, 3:6] * 2.0 - 1.0
        nrm = torch.linalg.norm(nxyz, dim=-1)
        assert torch.max(torch.abs(nrm - 1.0)).item() < 1e-4


def test_generalized_hw_lod_arbitrary_ratios() -> None:
    # (1.00R, 0.25R) => log2(0.25) = -2.0 shift!
    assert abs(compute_hw_lod_general(3.0, ref_size=512, tex_size=512, max_mip_tex=7) - 3.0) < 1e-9
    assert abs(compute_hw_lod_general(3.0, ref_size=512, tex_size=128, max_mip_tex=5) - 1.0) < 1e-9
    assert abs(compute_hw_lod_general(1.0, ref_size=512, tex_size=128, max_mip_tex=5) - 0.0) < 1e-9
    # Grazing aniso=2.0 => +0.5 LOD shift
    assert abs(compute_hw_lod_general(1.0, ref_size=512, tex_size=256, max_mip_tex=6, uv_aniso_ratio=2.0) - 0.5) < 1e-9


def test_strict_budget_optimizer_no_overshoot_and_infeasible() -> None:
    mat = _dummy_pbr_mat(512, 512, 9)
    npix = mat.num_pixels

    # Impossible 0.15 bpp must explicitly return feasible=False
    res_imp = select_strict_budget_plan(mat, StrictOptimizationBudget(max_runtime_bytes=int(0.15 * npix // 8)))
    assert res_imp["feasible"] is False

    # Impossible MAC cap must return feasible=False
    res_mac = select_strict_budget_plan(mat, StrictOptimizationBudget(max_runtime_bytes=int(2.0 * npix // 8), max_decoder_macs=1, allow_single_tex=True))
    # Direct ASTC Packed has 0 decoder MACs, wait: at 2.0 bpp Direct ASTC Packed 12x12 is 2.75 bpp > 2.0 bpp! So infeasible!
    assert res_mac["feasible"] is False

    # 7.20 bpp must NOT silently select 5x4/6x6 (~7.35 bpp)!
    b72 = StrictOptimizationBudget(max_runtime_bytes=int(7.20 * npix // 8), max_package_bytes=int(7.25 * npix // 8))
    res72 = select_strict_budget_plan(mat, b72)
    assert res72["feasible"] is True
    assert res72["footprints"]["runtime_bytes_fp16"] <= b72.max_runtime_bytes
    assert res72["footprints"]["package_bytes"] <= b72.max_package_bytes
    assert res72["bpp_runtime_fp16"] <= 7.20

    # 1.20 bpp + no extra ops + 1-tex allowed check
    b12 = StrictOptimizationBudget(max_runtime_bytes=int(1.20 * npix // 8), allow_extra_scalar_ops=False)
    res12 = select_strict_budget_plan(mat, b12)
    assert res12["feasible"] is True
    assert res12["spec"].runtime_tier != "extra_scalar_ops"
    assert res12["footprints"]["runtime_bytes_fp16"] <= b12.max_runtime_bytes
