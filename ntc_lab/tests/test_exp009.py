"""EXP-009 Unit Tests: SCA algebra, degeneration to G2, E_delta, decomposition, Jacobian fast path, bytes."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from ntc_lab.exp008_infra import SharedMipFNTCModel, build_physical_gt_mip_chain_phys
from ntc_lab.exp009_infra import EXP009Config, SCAG2Model, VARIANT_SPECS, make_random_uv
from ntc_lab.exp009_eval import (
    compute_e_delta_from_preds,
    compute_error_decomposition,
    evaluate_protocol,
    get_property_slices,
    predict_lod,
    sample_gt_lod,
)
from ntc_lab.exp009_tasks0_1 import _make_tiny_material


def test_scale1_degrades_exactly_to_g2_original():
    m = SCAG2Model(32, 32, 9, variant="V4_G2_SCA8", boundary_mode="clamp_last", seed=11)
    with torch.no_grad():
        m.sca_raw.zero_()
    g = SharedMipFNTCModel(32, 32, 9, mode="G2_grouped", boundary_mode="clamp_last", seed=11)
    g.load_state_dict({k: v for k, v in m.state_dict().items() if k in g.state_dict()}, strict=True)
    uv = make_random_uv(128, 7, torch.device("cpu"))
    for lf in (0.0, 0.5, 1.0, 1.5, 2.0):
        a = m.decode_continuous_lod_raw(uv, lf)
        b = g.decode_continuous_lod_raw(uv, lf)
        assert torch.allclose(a, b, atol=1e-6), f"mismatch at lod={lf}"


def test_continuous_lod_exact_endpoint_algebra_all_variants():
    for var in VARIANT_SPECS:
        m = SCAG2Model(32, 32, 9, variant=var, boundary_mode="clamp_last", seed=5)
        if m.sca_raw is not None:
            with torch.no_grad():
                m.sca_raw.copy_(torch.randn_like(m.sca_raw) * 0.15)
        uv = make_random_uv(128, 13, torch.device("cpu"))
        for lf in (0.25, 0.5, 0.75, 1.25, 1.5, 1.75):
            l0 = int(math.floor(lf))
            t = lf - l0
            a = m.decode_integer_lod_raw(uv, l0)
            b = m.decode_integer_lod_raw(uv, l0 + 1)
            c = m.decode_continuous_lod_raw(uv, lf)
            ref = (1.0 - t) * a + t * b
            assert torch.allclose(c, ref, atol=1e-5), f"{var} lod={lf} err={(c-ref).abs().max().item()}"
        # Vector tensor path parity with scalar path
        lod_t = torch.tensor([0.25, 0.5, 1.25, 1.5] + [0.75] * (uv.shape[0] - 4), dtype=torch.float32)
        c_vec = m.decode_continuous_lod_raw(uv, lod_t)
        for i, lf in enumerate((0.25, 0.5, 1.25, 1.5, 0.75)):
            c_s = m.decode_continuous_lod_raw(uv[i:i + 1], float(lod_t[i].item()))
            assert torch.allclose(c_vec[i:i + 1], c_s, atol=1e-5), f"{var} tensor path mismatch at i={i}"


def test_g2_e_delta_equals_one_and_error_decomposition_identity():
    tiny = _make_tiny_material(32, 0)
    gt = build_physical_gt_mip_chain_phys(tiny, device=torch.device("cpu"))
    uv = make_random_uv(512, 21, torch.device("cpu"))
    m = SCAG2Model(32, 32, tiny.num_channels, variant="V0_G2_Original", seed=3).eval()
    p0 = predict_lod(m, uv, 0.0, tiny)
    p1 = predict_lod(m, uv, 1.0, tiny)
    g0 = sample_gt_lod(gt, uv, 0.0, tiny)
    g1 = sample_gt_lod(gt, uv, 1.0, tiny)
    ed = compute_e_delta_from_preds(p0, p1, g0, g1, get_property_slices(tiny))
    assert abs(ed["edelta_all"] - 1.0) < 1e-5
    dec = compute_error_decomposition(p0, p1, g0, g1)
    assert dec["identity_residual"] < 1e-5


def test_sca_jacobian_fast_path_equivalence():
    m = SCAG2Model(32, 32, 9, variant="V5_G2_SCA8_Bias", boundary_mode="clamp_last", seed=2).eval()
    with torch.no_grad():
        m.sca_raw.copy_(torch.randn_like(m.sca_raw) * 0.15)
    uv = make_random_uv(128, 33, torch.device("cpu"))
    zero_grids = [torch.zeros_like(g) for g in m.grids]
    rand_grid = torch.randn_like(m.grids[0]) * 0.2
    for j in (0, 1, 2, 3):
        grids = [g.clone() for g in zero_grids]
        grids[j] = torch.randn_like(grids[j]) * 0.2
        feat_j = m._sample_phys_mip(grids, j, uv, 1 if (j % 2 == 1) else 0)
        # sample_phys_mip uses branch index only for uv phase (disabled); feature of grid j:
        from ntc_lab.exp008_infra import sample_bilinear_repeat_fast
        feat_j = sample_bilinear_repeat_fast(grids[j], uv)
        for lv in (0, 1, 2, 3):
            full = m.decode_integer_lod_raw(uv, lv, eff_grids=grids)
            zero = m.decode_integer_lod_raw(uv, lv, eff_grids=zero_grids)
            J = m.effective_jacobian_for_lod_mip(lv, j)
            if J is None:
                assert torch.allclose(full, zero, atol=1e-6)
            else:
                exp = zero + feat_j @ J.t()
                assert torch.allclose(full, exp, atol=2e-5), f"int lv={lv} j={j} err={(full-exp).abs().max().item()}"
        for lv in (0.5, 1.5, 2.5):
            full = m.decode_continuous_lod_raw(uv, lv, eff_grids=grids)
            zero = m.decode_continuous_lod_raw(uv, lv, eff_grids=zero_grids)
            l0 = int(math.floor(lv))
            J0 = m.effective_jacobian_for_lod_mip(l0, j)
            J1 = m.effective_jacobian_for_lod_mip(min(l0 + 1, m.max_mip), j)
            if J0 is None and J1 is None:
                assert torch.allclose(full, zero, atol=1e-6)
            else:
                J = 0.5 * ((J0 if J0 is not None else torch.zeros(9, 4)) + (J1 if J1 is not None else torch.zeros(9, 4)))
                exp = zero + feat_j @ J.t()
                assert torch.allclose(full, exp, atol=2e-5), f"cont lv={lv} j={j} err={(full-exp).abs().max().item()}"


def test_variant_byte_accounting_exact():
    m4 = SCAG2Model(512, 512, 9, variant="V4_G2_SCA8")
    a4 = m4.byte_accounting("6x6", ref_height=512, ref_width=512)
    assert a4["decoder_params"] == 89
    assert a4["decoder_bytes_fp16"] == 178
    assert a4["total_runtime_bytes_fp16"] == 158432 + 178
    m5 = SCAG2Model(512, 512, 9, variant="V5_G2_SCA8_Bias")
    a5 = m5.byte_accounting("6x6", ref_height=512, ref_width=512)
    assert a5["decoder_params"] == 170
    assert a5["decoder_bytes_fp16"] == 340
    assert a5["total_runtime_bytes_fp16"] == 158432 + 340
    # V6 per-group 8 on 512 (5 groups): 72 + 9 + 40 = 121
    m6 = SCAG2Model(512, 512, 9, variant="V6_G2_PerGroup8")
    assert m6.decoder_param_count() == 72 + 9 + 5 * 8
    # V7: 72 + 90 + 40 = 202
    m7 = SCAG2Model(512, 512, 9, variant="V7_G2_Full")
    assert m7.decoder_param_count() == 72 + 90 + 5 * 8


def test_evaluate_protocol_smoke_tiny():
    cfg = EXP009Config.load()
    cfg.eval_protocol = dict(cfg.eval_protocol)
    cfg.eval_protocol.update({
        "random_uv_count": 1024, "continuous_lods": [0, 0.5, 1.0, 1.5],
        "sweep_t_values": [0.0, 0.5, 1.0], "sweep_max_lod": 1.0,
        "dense_sweep_points": 5, "e_delta_pairs": [[0, 1]], "random_cont_count": 2,
    })
    tiny = _make_tiny_material(32, 0)
    gt = build_physical_gt_mip_chain_phys(tiny, device=torch.device("cpu"))
    m = SCAG2Model(32, 32, tiny.num_channels, variant="V4_G2_SCA8", seed=1).eval()
    summary, details = evaluate_protocol(m, tiny, gt, cfg)
    assert "lod0_psnr" in summary and "edelta_overall_all" in summary
    assert summary["decomp_pair0_identity_residual"] < 1e-4
    assert len(details["sweep_rows"]) > 0
