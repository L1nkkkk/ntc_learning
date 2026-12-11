"""Unit tests for EXP-005 modules: ASTC block parser/decoder, assembler, and Decoder Jacobian."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ntc_lab.codecs.astc_codec import OfficialASTCCodec
from ntc_lab.codecs.astc_inspector import (
    assemble_astc_bytes,
    decode_astc_bytes_python,
    extract_astc_block_payloads,
    summarize_astc_block_modes,
)
from ntc_lab.codecs.astc_aware import (
    apply_latent_basis_transform,
    compute_feature_regularization_loss,
    compute_global_channel_weights,
    encode_rgba_astc_custom,
)
from ntc_lab.fntc_jacobian import compute_decoder_jacobian, forward_with_postprocess
from ntc_lab.models.fntc import FNTCDecoder


@pytest.mark.parametrize("method", ["identity", "pca_rotation", "constrained_scaling", "decoder_metric_rotation", "small_joint_opt"])
def test_m4d_latent_basis_transform_exact_pre_quant_equivalence(method: str) -> None:
    torch.manual_seed(7)
    dec = FNTCDecoder(in_dim=8, out_dim=9, activation="hard_swish", seed=7)
    rng = np.random.default_rng(7)
    # Performance layout: full-res 24x24 Grid 0 + half-res 12x12 Grid 1
    g0 = rng.uniform(-0.35, 0.35, size=(24, 24, 4)).astype(np.float32)
    g1 = rng.uniform(-0.35, 0.35, size=(12, 12, 4)).astype(np.float32)
    dec_new, g0_new, g1_new, info = apply_latent_basis_transform(dec, g0, g1, method=method)
    assert info["pre_quant_max_output_diff"] < 1e-4, f"method={method}, diff={info['pre_quant_max_output_diff']}"
    assert g0_new.min() >= -0.5 and g0_new.max() <= 0.5001
    assert g1_new.min() >= -0.5 and g1_new.max() <= 0.5001


def test_m2_regularization_losses_and_cw_encode(tmp_path: Path) -> None:
    g0 = torch.randn(12, 12, 4, requires_grad=True)
    g1 = torch.randn(6, 6, 4, requires_grad=True)
    for rt in ("tv", "block_tv", "block_pca", "endpoint_fit"):
        loss = compute_feature_regularization_loss([g0, g1], reg_type=rt, block_size=(6, 6))
        assert torch.isfinite(loss) and loss.item() >= 0.0
    dec = FNTCDecoder(in_dim=8, out_dim=9, activation="hard_swish", seed=3)
    cw = compute_global_channel_weights(
        dec, g0.detach().numpy(), g1.detach().numpy(), sample_stride=1
    )
    assert len(cw["cw0"]) == 4 and len(cw["cw1"]) == 4
    img_u8 = np.random.default_rng(0).integers(0, 256, size=(24, 24, 4), dtype=np.uint8)
    hdr, _ = encode_rgba_astc_custom(
        img_u8, tmp_path / "cw.astc", block="6x6", quality="fast", channel_weights=cw["cw0"], decode_unorm8=True
    )
    assert hdr.payload_bytes > 0


@pytest.mark.parametrize("block", ["4x4", "6x6", "8x8"])
def test_astc_python_decoder_matches_astcenc(tmp_path: Path, block: str) -> None:
    codec = OfficialASTCCodec(block=block, quality="medium")
    rng = np.random.default_rng(123 + hash(block) % 1000)
    # Mix smooth ramp, constant void-extent tiles, and high-frequency random RGBA blocks
    h, w = 48, 48
    img = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    img[:16, :16] = np.array([120, 128, 132, 200], dtype=np.uint8)  # triggers void-extent blocks
    yy, xx = np.meshgrid(np.linspace(0, 255, h), np.linspace(0, 255, w), indexing="ij")
    img[16:32, :, 0] = xx[16:32, :].astype(np.uint8)
    img[16:32, :, 1] = yy[16:32, :].astype(np.uint8)

    astc_path = tmp_path / f"test_{block}.astc"
    codec.encode_rgba_to_file(img, astc_path, color_profile="linear")
    raw_bytes = astc_path.read_bytes()

    ref_u8, _ = codec.decode_file_to_rgba(astc_path, color_profile="linear")
    py_u8, hdr, blocks = decode_astc_bytes_python(raw_bytes)

    assert hdr.width == w and hdr.height == h
    summary = summarize_astc_block_modes(blocks)
    assert summary["error_blocks"] == 0
    max_diff = int(np.max(np.abs(ref_u8.astype(np.int32) - py_u8.astype(np.int32))))
    mean_diff = float(np.mean(np.abs(ref_u8.astype(np.int32) - py_u8.astype(np.int32))))
    # Allow at most 1 LSB if astcenc uses sf16->float->rint vs decode_unorm8 >>8
    assert max_diff <= 1, f"block={block} max_diff={max_diff}, mean_diff={mean_diff}"
    assert mean_diff < 0.05


def test_astc_block_reassembly_decodes_cleanly(tmp_path: Path) -> None:
    codec_fast = OfficialASTCCodec(block="6x6", quality="fast")
    codec_med = OfficialASTCCodec(block="6x6", quality="medium")
    rng = np.random.default_rng(77)
    img = rng.integers(0, 256, size=(36, 36, 4), dtype=np.uint8)

    p1 = tmp_path / "fast.astc"
    p2 = tmp_path / "med.astc"
    codec_fast.encode_rgba_to_file(img, p1, color_profile="linear")
    codec_med.encode_rgba_to_file(img, p2, color_profile="linear")

    hdr, blk1 = extract_astc_block_payloads(p1.read_bytes())
    _, blk2 = extract_astc_block_payloads(p2.read_bytes())
    # Checkerboard recombination of legal 128-bit blocks
    nby, nbx, _ = blk1.shape
    mask = ((np.arange(nby)[:, None] + np.arange(nbx)[None, :]) % 2) == 0
    hybrid = np.where(mask[:, :, None], blk1, blk2)
    hyb_bytes = assemble_astc_bytes(hdr, hybrid)
    hyb_path = tmp_path / "hybrid.astc"
    hyb_path.write_bytes(hyb_bytes)

    dec_hyb, _ = codec_med.decode_file_to_rgba(hyb_path, color_profile="linear")
    dec1, _ = codec_med.decode_file_to_rgba(p1, color_profile="linear")
    dec2, _ = codec_med.decode_file_to_rgba(p2, color_profile="linear")
    # Every block in decoded hybrid must exactly match dec1 or dec2!
    for byi in range(nby):
        for bxi in range(nbx):
            patch = dec_hyb[byi * 6 : (byi + 1) * 6, bxi * 6 : (bxi + 1) * 6]
            ref_patch = (dec1 if mask[byi, bxi] else dec2)[byi * 6 : (byi + 1) * 6, bxi * 6 : (bxi + 1) * 6]
            assert np.array_equal(patch, ref_patch)


@pytest.mark.parametrize("activation", ["affine", "leaky_relu", "hard_gelu", "hard_swish", "exp003_mlp"])
@pytest.mark.parametrize("postprocess_mode", ["none", "clamp_01", "deployed"])
def test_decoder_jacobian_matches_finite_difference(activation: str, postprocess_mode: str) -> None:
    torch.manual_seed(0)
    dec = FNTCDecoder(in_dim=8, out_dim=9, activation=activation, mlp_hidden=32, mlp_depth=2, seed=42)
    # Sample points well away from activation kinks and clamp boundaries so FD is clean
    z = torch.linspace(-0.25, 0.25, 8 * 12, dtype=torch.float32).reshape(12, 8)
    z = z + 0.1 * torch.randn_like(z)
    # Force normal output slice [3:6] inside (0.15, 0.85) for deployed finite diff test
    with torch.no_grad():
        if dec.linear is not None and dec.linear.bias is not None:
            dec.linear.bias.data[3:6] = 0.55
            dec.linear.bias.data[:3] = 0.50
            dec.linear.bias.data[6:] = 0.50

    normal_slice = (3, 6)
    J_ana = compute_decoder_jacobian(dec, z, postprocess_mode=postprocess_mode, normal_slice=normal_slice)

    # Central finite difference Jacobian
    eps = 1e-4
    J_fd = torch.zeros_like(J_ana)
    for d in range(8):
        dz = torch.zeros_like(z)
        dz[:, d] = eps
        y_plus = forward_with_postprocess(dec, z + dz, postprocess_mode=postprocess_mode, normal_slice=normal_slice)
        y_minus = forward_with_postprocess(dec, z - dz, postprocess_mode=postprocess_mode, normal_slice=normal_slice)
        J_fd[:, :, d] = (y_plus - y_minus) / (2.0 * eps)

    max_err = float((J_ana - J_fd).abs().max().item())
    assert max_err < 2e-3, f"act={activation}, mode={postprocess_mode}, max_err={max_err}"


def test_pbr_shaded_renderer_and_rd_helpers() -> None:
    from ntc_lab.data.pbr import MapSpec, MaterialSet
    from ntc_lab.exp005_rd_filtering import (
        compute_astc_mip_chain_payload_bytes,
        compute_pareto_frontier,
        evaluate_pbr_shaded_rendering,
        render_pbr_cook_torrance,
    )

    h, w = 32, 32
    tensor = np.zeros((h, w, 9), dtype=np.float32)
    tensor[..., 0:3] = 0.6
    tensor[..., 3:5] = 0.5
    tensor[..., 5] = 1.0  # flat normal (0, 0, 1)
    tensor[..., 6] = 0.4  # roughness
    tensor[..., 7] = 1.0  # ao
    tensor[..., 8] = 0.5  # height
    maps = [
        MapSpec("albedo", "albedo", 0, 3, "sRGB"),
        MapSpec("normal", "normal", 3, 3, "Linear"),
        MapSpec("roughness", "roughness", 6, 1, "Linear"),
        MapSpec("ao", "ao", 7, 1, "Linear"),
        MapSpec("height", "height", 8, 1, "Linear"),
    ]
    mat = MaterialSet(
        name="synthetic_unit",
        category="unit",
        source="unit",
        asset_id="unit",
        license="MIT",
        source_url="",
        tensor=tensor,
        maps=maps,
        channel_names=["alb_r", "alb_g", "alb_b", "n_x", "n_y", "n_z", "rough", "ao", "height"],
    )
    img = render_pbr_cook_torrance(mat, tensor)
    assert img.shape == (h, w, 3)
    assert float(img.min()) >= 0.0 and float(img.max()) <= 1.0
    ev_exact = evaluate_pbr_shaded_rendering(mat, tensor, compute_ssim=True)
    assert ev_exact["render_mean_ssim"] > 0.9999

    # Mip chain exact bytes: 4x4 on 4x4 = 16 + 16 + 16 = 48 bytes
    assert compute_astc_mip_chain_payload_bytes(4, 4, "4x4") == 48
    pts = [
        {"bpp_runtime": 2.0, "channel_weighted_psnr": 25.0},
        {"bpp_runtime": 3.0, "channel_weighted_psnr": 24.0},
        {"bpp_runtime": 4.0, "channel_weighted_psnr": 29.0},
    ]
    front = compute_pareto_frontier(pts)
    assert len(front) == 2 and front[1]["bpp_runtime"] == 4.0

    # Ensure all EXP-005 pipeline, plotting, and explainer modules import cleanly
    import ntc_lab.exp005 as e5
    import ntc_lab.exp005_phases as e5p
    import ntc_lab.exp005_plots as e5pl
    import ntc_lab.exp005_explainer as e5ex
    assert hasattr(e5, "run_pipeline") and hasattr(e5p, "run_phase3_full")
    assert hasattr(e5pl, "generate_exp005_figures") and hasattr(e5ex, "export_exp005_explainer")

