"""Unit tests for EXP-003 multi-channel PBR data, stats, models A-D, BCn baselines, metrics, and tracer."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ntc_lab.analysis.pbr_stats import (
    analyze_material_statistics,
    mutual_information_hist,
    mutual_information_ksg,
)
from ntc_lab.codecs.pbr_baselines import (
    build_grid_linear_multi,
    run_bcn_baseline,
    run_pca_linear_at_budget,
    run_raw_baseline,
)
from ntc_lab.config import TrainSpec
from ntc_lab.data.pbr import (
    REAL_MATERIAL_NAMES,
    SYNTHETIC_CONTROL_NAMES,
    linear_to_srgb,
    load_pbr_material,
    srgb_to_linear,
)
from ntc_lab.models.pbr_models import (
    PBR_ARCH_DESCRIPTIONS,
    build_pbr_model,
    pbr_storage_report,
    verify_pbr_roundtrip,
)
from ntc_lab.pbr_metrics import evaluate_pbr_reconstruction, normal_metrics
from ntc_lab.pbr_train import trace_single_iteration_model_d, train_pbr_model
from ntc_lab.train import seed_everything


def test_srgb_linear_roundtrip():
    x = np.linspace(0.0, 1.0, 1001, dtype=np.float64)
    y = linear_to_srgb(srgb_to_linear(x))
    assert np.max(np.abs(x - y)) < 1e-12


@pytest.mark.parametrize("name", REAL_MATERIAL_NAMES)
def test_real_pbr_material_properties(name):
    m256 = load_pbr_material(name, size=256)
    assert m256.tensor.shape[:2] == (256, 256)
    assert m256.tensor.dtype == np.float32
    assert m256.tensor.min() >= 0.0 and m256.tensor.max() <= 1.0
    assert m256.num_channels == sum(mp.num_ch for mp in m256.maps)

    # NormalGL must have unit-length vectors and predominant positive Z
    norm_map = m256.get_map("normal")
    assert norm_map is not None
    vecs = norm_map * 2.0 - 1.0
    norms = np.linalg.norm(vecs, axis=-1)
    assert float(np.max(np.abs(norms - 1.0))) < 1e-5
    assert float(np.mean(vecs[..., 2] > 0.0)) > 0.99

    # Check 512x512 version exists too
    m512 = load_pbr_material(name, size=512)
    assert m512.tensor.shape == (512, 512, m256.num_channels)


def test_synthetic_controls_statistical_signatures():
    s_high = analyze_material_statistics(load_pbr_material("ctrl_high_corr", 128, seed=0))["summary"]
    s_nonlin = analyze_material_statistics(load_pbr_material("ctrl_nonlinear_rel", 128, seed=0))["summary"]
    s_indep = analyze_material_statistics(load_pbr_material("ctrl_indep_matched", 128, seed=0))["summary"]

    assert s_high["mean_abs_pearson_cross_map"] > 0.90
    assert s_high["mean_mi_bits_cross_map"] > 1.0

    # Nonlinear control: near-zero Pearson, high MI!
    assert s_nonlin["mean_abs_pearson_cross_map"] < 0.12
    assert s_nonlin["mean_mi_bits_cross_map"] > 0.50

    # Independent control: low Pearson AND low MI
    assert s_indep["mean_abs_pearson_cross_map"] < 0.12
    assert s_indep["mean_mi_bits_cross_map"] < 0.15


def test_mi_estimators_on_independent_vs_dependent():
    rng = np.random.default_rng(42)
    x = rng.uniform(0.0, 1.0, size=16384)
    y_ind = rng.uniform(0.0, 1.0, size=16384)
    y_dep = np.abs(2.0 * x - 1.0)
    mi_ind, _, _, _ = mutual_information_hist(x, y_ind, bins=64, miller_madow=True)
    mi_dep, _, _, _ = mutual_information_hist(x, y_dep, bins=64, miller_madow=True)
    assert mi_ind < 0.05
    assert mi_dep > 1.5
    assert mutual_information_ksg(x[:4096], y_dep[:4096], k=5) > 1.5


@pytest.mark.parametrize("arch", list(PBR_ARCH_DESCRIPTIONS.keys()))
@pytest.mark.parametrize("bpp", [2.0, 8.0, 24.0])
def test_pbr_models_budget_and_roundtrip(arch, bpp, tmp_path):
    mat = load_pbr_material("metal_plates013", size=256)
    target_scalars = int(round(bpp * mat.num_pixels / 32.0))
    seed_everything(0)
    model, cfg = build_pbr_model(arch, mat.maps, budget_scalars=target_scalars, params={"seed": 0})
    rep = pbr_storage_report(model, cfg, mat.maps, mat.height, mat.width, target_bpp=bpp)
    assert rep["scalars"]["total"] <= target_scalars
    assert rep["scalars"]["total"] >= 0.85 * target_scalars

    coords = mat.coords()[:64]
    with torch.no_grad():
        out = model(coords)
    assert out.shape == (64, mat.num_channels)

    # Check gradients reach every parameter
    model(coords).sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"{arch} missing grad for {name}"

    p_npz = tmp_path / f"{arch}.npz"
    state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    np.savez(p_npz, **state)
    diff = verify_pbr_roundtrip(arch, cfg, mat.maps, str(p_npz), coords, out)
    assert diff < 1e-6


def test_normal_metrics_known_errors():
    gt = np.zeros((16, 16, 3), dtype=np.float32)
    gt[..., 0] = 0.5
    gt[..., 1] = 0.5
    gt[..., 2] = 1.0  # +Z unit normal (0, 0, 1)

    # 45 deg rotated vector with non-unit length 0.5 -> n=(0.35355, 0, 0.35355) -> enc=(0.67677, 0.5, 0.67677)
    s2 = np.sqrt(0.5) * 0.5
    pred = np.zeros_like(gt)
    pred[..., 0] = (s2 + 1.0) * 0.5
    pred[..., 1] = 0.5
    pred[..., 2] = (s2 + 1.0) * 0.5

    nm = normal_metrics(gt, pred)
    assert abs(nm["ang_mean_deg"] - 45.0) < 1e-3
    assert abs(nm["norm_mean"] - 0.5) < 1e-4
    assert abs(nm["norm_max_dev"] - 0.5) < 1e-4
    assert nm["nz_neg_frac"] == 0.0


def test_bcn_and_linear_baselines():
    mat = load_pbr_material("metal_plates013", size=256)
    raw = run_raw_baseline(mat)
    assert raw["bpp_raw"] == 80.0
    assert raw["metrics"]["per_map"]["albedo"]["psnr"] > 50.0

    bc_hi = run_bcn_baseline(mat, "bcn_high")
    # 10 ch: BC7(8) + BC5(8) + 4*BC4(16) = 32 bpp raw
    assert abs(bc_hi["bpp_raw"] - 32.0) < 1e-6
    assert bc_hi["metrics"]["per_map"]["albedo"]["psnr"] > 35.0
    assert bc_hi["metrics"]["per_map"]["normal"]["ang_mean_deg"] < 3.0

    bc_med = run_bcn_baseline(mat, "bcn_medium")
    # 10 ch: BC1(4) + BC5(8) + 4*BC4(16) = 28 bpp raw
    assert abs(bc_med["bpp_raw"] - 28.0) < 1e-6
    assert bc_med["metrics"]["per_map"]["albedo"]["psnr"] > 28.0

    bc_pack = run_bcn_baseline(mat, "bcn_packed")
    # Packed 3 scalars into BC7(8) + 1 BC4(4) => 8 + 8 + 8 + 4 = 28 bpp raw
    assert abs(bc_pack["bpp_raw"] - 28.0) < 1e-6

    pca = run_pca_linear_at_budget(mat, target_bpp=8.0, quant_bits=8)
    assert pca["bpp_total"] <= 8.0 + 0.01
    assert pca["metrics"]["overall"]["channel_weighted_psnr"] > 20.0

    lin_m, lin_cfg = build_grid_linear_multi(mat.num_channels, budget_scalars=8192)
    assert lin_cfg["scalars_total"] <= 8192


def test_single_iteration_trace_math():
    mat = load_pbr_material("wood_098", size=256)
    seed_everything(0)
    model, _ = build_pbr_model("model_d", mat.maps, budget_scalars=4096, params={"seed": 0})
    tr = trace_single_iteration_model_d(model, mat, pixel_y=37, pixel_x=113, lr=1e-2, grid_lr_mult=10.0)

    # Bilinear weights sum to 1 and interpolated latent matches manual weighted sum
    for lv in tr["step_2_to_4_grid_levels"]:
        w = lv["bilinear_weights"]
        assert abs(w["w00"] + w["w10"] + w["w01"] + w["w11"] - 1.0) < 1e-6
        bef = lv["corner_features_before"]
        manual = (
            w["w00"] * np.array(bef["v00"])
            + w["w10"] * np.array(bef["v10"])
            + w["w01"] * np.array(bef["v01"])
            + w["w11"] * np.array(bef["v11"])
        )
        assert np.max(np.abs(manual - np.array(lv["interpolated_level_latent"]))) < 1e-6

    # Single-pixel Adam update reduces loss on that pixel
    assert tr["step_11_total_loss_after"] < tr["step_8_total_loss_before"]


def test_short_training_and_gradient_diagnostics():
    mat = load_pbr_material("ctrl_high_corr", size=256)
    model, _ = build_pbr_model("model_d", mat.maps, budget_scalars=4096, params={"seed": 0})
    spec = TrainSpec(
        lr=1e-2,
        steps=40,
        samples_per_step=4096,
        log_every=10,
        eval_every=20,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    out = train_pbr_model(model, mat, mat.coords(), mat.values(), spec, seed=0, checkpoint_steps=[0, 40])
    assert not out.diverged
    assert 0 in out.checkpoints and 40 in out.checkpoints
    assert "grid_grad_cos_mean" in out.grad_diagnostics
    assert len(out.grad_diagnostics["map_names"]) == len(mat.maps)


def test_exp003_config_and_trial_builders():
    from pathlib import Path
    from ntc_lab.exp003 import (
        PBRConfig,
        build_long_trials,
        build_loss_ablation_trials,
        build_rdmain_trials,
        build_spot512_trials,
        build_sweep_trials,
    )

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "exp003_pbr.yaml"
    cfg = PBRConfig.load(cfg_path)
    assert len(cfg.real_materials) == 9
    assert len(cfg.synthetic_controls) == 3
    assert len(cfg.models) == 5

    sw = build_sweep_trials(cfg)
    assert len(sw) == len(cfg.sweep_anchors) * len(cfg.models) * len(cfg.budgets_bpp) * len(cfg.rd_candidates)

    dummy_sel = {(m.name, float(b)): {"hp": cfg.rd_candidates[0]} for m in cfg.models for b in cfg.budgets_bpp}
    rd = build_rdmain_trials(cfg, dummy_sel)
    assert len(rd) > 0
    assert len(build_loss_ablation_trials(cfg, dummy_sel)) == 2 * 3 * 2 * 3
    assert len(build_long_trials(cfg, dummy_sel)) == len(cfg.long_cells)
    assert len(build_spot512_trials(cfg, dummy_sel)) == 2 * 2


def test_model_c_batched_forward_exactness():
    mat = load_pbr_material("stone_paving070", size=256)
    seed_everything(0)
    m, _ = build_pbr_model("model_c", mat.maps, budget_scalars=8192, params={"seed": 0})
    m.eval()
    coords = mat.coords()[:128]
    with torch.no_grad():
        batched = m(coords)
        manual = []
        for idx, (ms, g) in enumerate(zip(m.map_specs, m.grids)):
            z = g(coords)
            cond = m.cond_bank[idx].unsqueeze(0).expand(coords.shape[0], -1)
            manual.append(m.head(torch.cat([z, cond], dim=-1))[:, : int(ms["num_ch"])])
        seq = torch.cat(manual, dim=-1)
    assert float((batched - seq).abs().max().item()) < 1e-6


def test_explainer_js_math_exactness(tmp_path):
    import json
    import shutil
    import subprocess
    from dataclasses import asdict
    from pathlib import Path
    from ntc_lab.exp003 import _export_state_compact
    from ntc_lab.pbr_train import trace_single_iteration_model_d

    node = shutil.which("node")
    if node is None:
        return
    repo_root = Path(__file__).resolve().parents[2]
    js_path = repo_root / "docs" / "explainer" / "exp003_lab.js"
    mat = load_pbr_material("wood_098", size=256)
    seed_everything(0)
    m, cfg = build_pbr_model("model_d", mat.maps, budget_scalars=4096, params={"seed": 0})
    sd = {k: v.detach().cpu().numpy() for k, v in m.state_dict().items()}
    tr = trace_single_iteration_model_d(m, mat, 47, 133)
    exp = _export_state_compact(cfg, sd, "model_d")
    js_code = js_path.read_text(encoding="utf-8")
    payload = json.dumps({"exp": exp, "tr": tr, "maps": [asdict(x) for x in mat.maps]})
    harness = (
        "global.window = {};\n"
        + js_code
        + f"\nconst fx = {payload};\n"
        + "const dec = window.__EXP003_MATH__.decodeModelWeights(fx.exp);\n"
        + "const sp = fx.tr.sample_pixel;\n"
        + "const res = window.__EXP003_MATH__.runBranchForwardAndGrad(dec.branch, sp.x, sp.y, fx.tr.step_1_target_channels, fx.maps);\n"
        + "const dz = Math.max(...res.zAll.map((v,i)=>Math.abs(v - fx.tr.step_5_interpolated_latent[i])));\n"
        + "const dp = Math.max(...res.pred.map((v,i)=>Math.abs(v - fx.tr.step_7_pred_before[i])));\n"
        + "const dgz = Math.max(...res.totalGrad.gradLatent.map((v,i)=>Math.abs(v - fx.tr.step_9_grad_latent_total[i])));\n"
        + "const dgm = Math.max(...Object.keys(res.mapGradLatents).flatMap(k=>Array.from(res.mapGradLatents[k]).map((v,i)=>Math.abs(v - fx.tr.step_9_grad_latent_by_map[k][i]))));\n"
        + "const dcg = Math.max(...res.gridLevels.flatMap((lv,li)=>['g00','g10','g01','g11'].flatMap(ck=>Array.from(lv.cornerGrads[ck]).map((v,i)=>Math.abs(v - fx.tr.step_2_to_4_grid_levels[li].corner_gradients[ck][i])))));\n"
        + "console.log(JSON.stringify({dz, dp, dgz, dgm, dcg}));\n"
    )
    script_file = tmp_path / "verify_math.js"
    script_file.write_text(harness, encoding="utf-8")
    out = subprocess.run([node, str(script_file)], capture_output=True, text=True, check=True)
    diffs = json.loads(out.stdout.strip())
    for k, val in diffs.items():
        assert val < 1e-5, f"JS/PyTorch mismatch on {k}: {val}"

