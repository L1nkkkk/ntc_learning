"""Unit and integration tests for EXP-006 (accounting, BISE/128-bit ASTC packer, transforms, decoders, optimizer)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ntc_lab.codecs.astc_aware import encode_rgba_astc_custom
from ntc_lab.codecs.astc_codec import OfficialASTCCodec
from ntc_lab.codecs.astc_inspector import (
    _BTQ_COUNTS,
    QUANT_LEVELS,
    assemble_astc_bytes,
    decode_ise,
    extract_astc_block_payloads,
    parse_astc_block_128bit,
)
from ntc_lab.data.pbr import MapSpec, MaterialSet
from ntc_lab.exp006_astc_block_opt import (
    decode_editable_block_u8,
    encode_ise,
    pack_astc_block_128bit,
    parse_editable_block_128bit,
)
from ntc_lab.exp006_baseline import (
    ASTCEncodeCache,
    compute_unified_byte_accounting,
    evaluate_pbr_all_psnrs,
)
from ntc_lab.exp006_decoders import (
    TRACK_A_VARIANTS,
    TRACK_B_VARIANTS,
    FlexibleDecoder,
    FlexibleDecoderFNTCModel,
)
from ntc_lab.exp006_latent_opt import (
    _compensate_decoder,
    _fit_isotropic_box_affine,
    _fit_shift_only,
    _givens_matrix_4d,
)
from ntc_lab.exp006_optimizer import FNTCOptimizerBudget, select_optimal_fntc_plan
from ntc_lab.exp006_res_budget import FlexibleResFNTCModel
from ntc_lab.models.fntc import FNTCDecoder


def _dummy_material(h: int = 32, w: int = 32, channels: int = 9) -> MaterialSet:
    rng = np.random.default_rng(42)
    t = rng.uniform(0.1, 0.9, size=(h, w, channels)).astype(np.float32)
    maps = [
        MapSpec("albedo", "albedo", 0, 3, "sRGB"),
        MapSpec("normal", "normal", 3, 3, "Linear"),
        MapSpec("roughness", "roughness", 6, 1, "Linear"),
        MapSpec("ao", "ao", 7, 1, "Linear"),
    ]
    names = ["albedo_r", "albedo_g", "albedo_b", "normal_x", "normal_y", "normal_z", "roughness", "ao"]
    if channels == 9:
        maps.append(MapSpec("height", "height", 8, 1, "Linear"))
        names.append("height")
    elif channels == 10:
        maps.append(MapSpec("metalness", "metalness", 8, 1, "Linear"))
        maps.append(MapSpec("height", "height", 9, 1, "Linear"))
        names.extend(["metalness", "height"])
    return MaterialSet(
        name=f"dummy_c{channels}",
        category="test",
        source="synthetic",
        asset_id="0",
        license="MIT",
        source_url="local",
        tensor=t,
        maps=maps,
        channel_names=names,
    )


def test_task0_psnr_and_param_accounting(tmp_path: Path) -> None:
    mat9 = _dummy_material(channels=9)
    mat10 = _dummy_material(channels=10)
    dec9 = FNTCDecoder(8, 9, activation="hard_swish")
    dec10 = FNTCDecoder(8, 10, activation="hard_swish")
    assert dec9.complexity_stats()["decoder_params"] == 81
    assert dec10.complexity_stats()["decoder_params"] == 90

    recon = np.clip(mat9.tensor + 0.02, 0.0, 1.0)
    ev = evaluate_pbr_all_psnrs(mat9, recon, compute_ssim=False, with_render=False)
    for k in ("global_mse_psnr", "channel_weighted_psnr", "mean_channel_psnr", "macro_map_psnr", "semantic_weighted_psnr"):
        assert k in ev and math.isfinite(ev[k])
    assert abs(ev["global_mse_psnr"] - ev["channel_weighted_psnr"]) < 1e-12

    u0 = np.full((32, 32, 4), 128, dtype=np.uint8)
    u1 = np.full((16, 16, 4), 64, dtype=np.uint8)
    p0, p1 = tmp_path / "g0.astc", tmp_path / "g1.astc"
    encode_rgba_astc_custom(u0, p0, block="6x6", quality="fastest")
    encode_rgba_astc_custom(u1, p1, block="8x8", quality="fastest")
    bf = compute_unified_byte_accounting(
        astc_path0=p0, astc_path1=p1, decoder_stats=dec9.complexity_stats(),
        decoder_file_bytes=400, metadata_bytes=0, num_pixels=32 * 32,
    )
    assert bf["block0"] == "6x6" and bf["block1"] == "8x8"
    assert bf["total_runtime_bytes_fp16"] < bf["total_runtime_bytes_fp32"]
    assert bf["mip_chain_payload_bytes"] > bf["total_runtime_bytes_fp16"]
    assert bf["total_package_bytes"] > bf["total_runtime_bytes_fp32"]


def test_bise_encode_decode_roundtrip_all_21_levels() -> None:
    rng = np.random.default_rng(7)
    for qm in range(21):
        max_val = QUANT_LEVELS[qm]
        for cnt in (1, 2, 3, 4, 5, 7, 8, 12, 16, 25, 36):
            vals = rng.integers(0, max_val, size=cnt).tolist()
            enc = encode_ise(qm, vals)
            dec = decode_ise(qm, cnt, enc, 0)
            assert dec == vals, f"BISE mismatch qm={qm} cnt={cnt}: {dec} != {vals}"


def test_physical_128bit_astc_block_roundtrip_and_official_decode(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    # Textured image + void-extent patch so we exercise void-extent, multi-part, dual-plane, CEM 12/13
    img = rng.integers(20, 235, size=(96, 96, 4), dtype=np.uint8)
    img[0:12, 0:12] = 120
    codec = OfficialASTCCodec(block="6x6", quality="medium")
    p_orig = tmp_path / "orig.astc"
    encode_rgba_astc_custom(img, p_orig, block="6x6", quality="medium")
    raw_orig = p_orig.read_bytes()
    hdr, blks = extract_astc_block_payloads(raw_orig)

    out_blks = blks.copy()
    checked = 0
    for byi in range(blks.shape[0]):
        for bxi in range(blks.shape[1]):
            pcb = bytes(blks[byi, bxi])
            ed = parse_editable_block_128bit(pcb, 6, 6)
            if ed is not None:
                repacked = pack_astc_block_128bit(ed)
                v_orig = parse_astc_block_128bit(pcb, 6, 6, decode_pixels=True)
                v_new = parse_astc_block_128bit(repacked, 6, 6, decode_pixels=True)
                assert not v_new.is_error
                assert np.array_equal(v_orig.decoded_rgba_u8, v_new.decoded_rgba_u8)
                assert np.array_equal(v_orig.decoded_rgba_u8, decode_editable_block_u8(ed))
                out_blks[byi, bxi] = np.frombuffer(repacked, dtype=np.uint8)
                checked += 1
    assert checked >= 100
    p_repack = tmp_path / "repacked.astc"
    p_repack.write_bytes(assemble_astc_bytes(hdr, out_blks))
    dec_orig, _ = codec.decode_file_to_rgba(p_orig, color_profile="linear")
    dec_repack, _ = codec.decode_file_to_rgba(p_repack, color_profile="linear")
    assert np.array_equal(dec_orig, dec_repack)

    # Specifically verify multi-partition mixed CEM class-3 block (cems=[13,12], baseclass=3 -> bc=2)
    from ntc_lab.exp006_astc_block_opt import EditableASTCBlock
    blk_c3 = EditableASTCBlock(
        bx=6, by=6, is_void_extent=False, block_mode=0x0951,
        part_count=2, part_idx=4, is_dual_plane=False, plane2_comp=-1,
        xw=6, yw=4, w_qm=1, color_qm=7, cems=[13, 12],
        raw_cvals=[9, 4, 4, 5, 10, 3, 8, 3, 7, 6, 4, 6, 11, 3, 7, 3],
        w_indices=[0] * 24, use_baseclass0=False,
    )
    pk_c3 = pack_astc_block_128bit(blk_c3)
    ed_c3 = parse_editable_block_128bit(pk_c3, 6, 6)
    assert ed_c3 is not None and ed_c3.cems == [13, 12] and ed_c3.raw_cvals == blk_c3.raw_cvals


def test_latent_basis_transforms_preserve_prequant_output() -> None:
    dec = FNTCDecoder(8, 9, activation="hard_swish", seed=1)
    rng = np.random.default_rng(5)
    g0 = rng.uniform(-0.25, 0.25, size=(16, 16, 4)).astype(np.float32)
    g1 = rng.uniform(-0.25, 0.25, size=(8, 8, 4)).astype(np.float32)

    A0_s, c0_s, g0_s, _ = _fit_shift_only(g0)
    A1_s, c1_s, g1_s, _ = _fit_shift_only(g1)
    dec_s, _ = _compensate_decoder(dec, A0_s, c0_s, A1_s, c1_s)

    R0 = _givens_matrix_4d([0.2, -0.1, 0.3, 0.05, -0.2, 0.15])
    R1 = _givens_matrix_4d([-0.1, 0.2, -0.05, 0.1, 0.25, -0.15])
    A0_i, c0_i, g0_i, _ = _fit_isotropic_box_affine(g0, R0, allow_scale=True)
    A1_i, c1_i, g1_i, _ = _fit_isotropic_box_affine(g1, R1, allow_scale=True)
    dec_i, _ = _compensate_decoder(dec, A0_i, c0_i, A1_i, c1_i)

    from ntc_lab.codecs.astc_aware import decode_grids_with_decoder
    o_orig = decode_grids_with_decoder(dec, g0, g1, 16, 16, device="cpu")
    o_s = decode_grids_with_decoder(dec_s, g0_s, g1_s, 16, 16, device="cpu")
    o_i = decode_grids_with_decoder(dec_i, g0_i, g1_i, 16, 16, device="cpu")
    assert np.max(np.abs(o_orig - o_s)) < 1e-5
    assert np.max(np.abs(o_orig - o_i)) < 1e-5


def test_flexible_res_and_decoders_track_ab() -> None:
    m_res = FlexibleResFNTCModel(32, 32, 9, (24, 24), (16, 16))
    uv = torch.rand(64, 2)
    y = m_res(uv)
    assert y.shape == (64, 9)

    for v in TRACK_A_VARIANTS + TRACK_B_VARIANTS:
        m = FlexibleDecoderFNTCModel(16, 16, 9, variant=v)
        out = m(uv)
        assert out.shape == (64, 9)
        st = m.decoder.complexity_stats()
        assert st["decoder_params"] > 0 and st["decoder_macs_per_texel"] > 0


def test_astc_cache_and_optimizer_plan(tmp_path: Path) -> None:
    cache = ASTCEncodeCache(tmp_path / "cache", quality="fastest")
    codec = OfficialASTCCodec(quality="fastest")
    g = np.zeros((16, 16, 4), dtype=np.float32)
    d1, r1, _ = cache.encode_and_decode(g, block="6x6", astc_codec=codec)
    d2, r2, dt2 = cache.encode_and_decode(g, block="6x6", astc_codec=codec)
    assert dt2 == 0.0 and cache.hits == 1 and r1 == r2 and np.array_equal(d1, d2)

    mat = _dummy_material(64, 64, 9)
    for preset in ("fast", "balanced", "max_quality"):
        plan = select_optimal_fntc_plan(mat, FNTCOptimizerBudget(target_bpp=4.5, preset=preset))
        assert plan.preset_tier == preset
        assert plan.expected_feature_bpp <= 4.7
