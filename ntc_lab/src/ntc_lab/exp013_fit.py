"""Matched EXP-012 readout and held-out tests for an RTX-relative traffic proxy."""

from __future__ import annotations

from collections import defaultdict
import csv
import math
from statistics import median

import numpy as np

from .exp013_trace import ARCHIVE, PROFILES

VARIANTS = ("G2", "G2_beta", "CSCA8", "CSCA8_beta")
FEATURES = ("cross_pixel_fraction", "groups_with_cross_fraction", "b0_extra_levels_per_pixel",
            "group_log_delta", "l2_input_log_delta", "external_log_delta")
PENALTY = .05
# A fold never sees other materials, formats or resolutions of its held-out
# scene family. Separate tests hold out an entire resolution or format.
FAMILIES = {
    "lod_0.0": "integer", "lod_1.0": "integer", "lod_2.0": "integer",
    "lod_0.5": "intra", "lod_2.5": "intra", "lod_4.5": "intra",
    "lod_1.5": "cross", "lod_3.5": "cross",
    "ramp": "ramp", "random_uv": "random",
    **{f"{s}_{p}": s for s in ("tiled", "mixed") for p in (25, 50, 75)},
}


def observed():
    """Median same-repeat ratio per material, then equal-weight material median."""
    raw = defaultdict(dict)
    with (ARCHIVE / "timings.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["suite"] not in ("decode", "working_set") or r["mode"] != "full":
                continue
            trial = (int(r["side"]), int(r["width"]), int(r["height"]), r["scene"], r["format"])
            group = (r["suite"], trial, r["material"], int(r["repeat"]))
            if r["variant"] in raw[group]:
                raise ValueError(f"Repeated measurement {group}")
            raw[group][r["variant"]] = int(r["gpu_ns"])/int(r["batch"])
    repeats = defaultdict(list)
    for (suite, trial, mat, _), values in raw.items():
        names = VARIANTS if suite == "decode" else ("G2",)
        for v in names:
            repeats[suite, trial, v, mat].append(values[v]/values["B0"])
    materials = defaultdict(list)
    for (suite, trial, v, _), ratios in repeats.items():
        if len(ratios) != 11:
            raise ValueError("Missing paired repeats in EXP-012")
        materials[suite, trial, v].append(median(ratios))
    groups = {"decode": defaultdict(dict), "working_set": defaultdict(dict)}
    for (suite, trial, v), ratios in materials.items():
        if len(ratios) != (3 if suite == "decode" else 1):
            raise ValueError("Missing paired materials in EXP-012")
        groups[suite][trial][v] = median(ratios)
    if len(groups["decode"]) != 64 or len(groups["working_set"]) != 4:
        raise ValueError("Expected 64 calibration cells and four independent working-set controls")
    return groups


def features(b, g, line):
    """Traffic differences use one warmed pass. 4 bytes/pixel sets a fixed scale."""
    n = b["pixels"]

    def delta(key):
        return math.log1p(g[key]*line/(4*n)) - math.log1p(b[key]*line/(4*n))

    return [g["cross_pixels"]/n, g["cross_groups"]/g["groups"], b["bilinear"]/n-2,
            delta("group_lines"), delta("warm_l1_miss"), delta("warm_l2_miss")]


def ridge(x, y):
    """Fit all four log-ratio targets. Centering leaves the intercept unpenalized."""
    x0 = x.mean(axis=0)
    y0 = y.mean(axis=0)
    a = x-x0
    weights = np.linalg.solve(a.T@a + PENALTY*np.eye(a.shape[1]), a.T@(y-y0))
    return np.vstack([y0-x0@weights, weights])


def predict(x, weights):
    return 100*np.expm1(weights[0]+x@weights[1:])


def folds(keys):
    for name, labels in [
        ("family", [FAMILIES[k[3]] for k in keys]),
        ("format", [k[4] for k in keys]),
        ("resolution", [k[2] for k in keys]),
    ]:
        labels = np.array(labels)
        for value in np.unique(labels):
            yield name, str(value), labels == value


def _tags(key, profile, variant):
    side, width, height, scene, fmt = key
    return dict(side=side, width=width, height=height, scene=scene,
                format=fmt, profile=profile, variant=variant)


def _outside(x, train):
    lower, upper = train.min(0), train.max(0)
    return "|".join(f for j, f in enumerate(FEATURES)
                    if x[j] < lower[j]-1e-9 or x[j] > upper[j]+1e-9) or "none"


def _validation(tags, split, held, n, observed_pct, base, pred, outside):
    return dict(**tags, split=split, held_out=held, n_train=n,
                measured_pct=float(observed_pct), branch_pct=float(base), traffic_pct=float(pred),
                branch_error_pp=float(base-observed_pct), traffic_error_pp=float(pred-observed_pct),
                outside_range=outside)


def fit(rows, labels):
    """No ASTC time labels. No calibration of GPU cache capacities or mobile ms."""
    trials = defaultdict(dict)
    for r in rows:
        key = (r["side"], r["width"], r["height"], r["scene"], r["format"])
        trials[r["profile"], key][r["arch"]] = r
    keys = sorted(labels["decode"])
    targets = np.log([[labels["decode"][k][v] for v in VARIANTS] for k in keys])
    astc = sorted(key for p, key in trials if p == "ref" and key[4].startswith("astc"))
    validation, estimates, models = [], [], {}
    for profile, spec in PROFILES.items():
        def feature(k):
            pair = trials[profile, k]
            return features(pair["B0"], pair["G2"], spec.line)

        x = np.array([feature(k) for k in keys])
        residuals = []
        for split, held, test in folds(keys):
            train = ~test
            base = predict(x[test, :3], ridge(x[train, :3], targets[train]))
            pred = predict(x[test], ridge(x[train], targets[train]))
            target = 100*np.expm1(targets[test])
            if split == "format":
                residuals.extend(abs(pred-target))
            for i, pos in enumerate(np.flatnonzero(test)):
                outside = _outside(x[pos], x[train])
                for j, v in enumerate(VARIANTS):
                    validation.append(_validation(_tags(keys[pos], profile, v), split, held,
                                                  int(train.sum()), target[i,j], base[i,j], pred[i,j], outside))
        # Final weights for extrapolation use only the 64 small-texture decode cells.
        # Working-set controls and ASTC are never used for fitting or hyperparameter selection.
        weights = ridge(x, targets)
        base_weights = ridge(x[:, :3], targets)
        q90 = np.quantile(residuals, .90, axis=0)
        worst = np.max(residuals, axis=0)
        # All 256-square inputs may fit in a profile's L2. A zero ridge
        # coefficient then says nothing about the cost of off-chip reads.
        unidentified = bool(np.ptp(x[:, -1]) < 1.e-12)
        models[profile] = dict(traffic=weights.tolist(), branch=base_weights.tolist(),
                               external_effect_unidentified=unidentified,
                               format_holdout_p90_abs_pp=q90.tolist(),
                               format_holdout_max_abs_pp=worst.tolist())
        for k, lab in sorted(labels["working_set"].items()):
            feat = np.array(feature(k))
            validation.append(_validation(_tags(k, profile, "G2"), "working_set", str(k[0]), len(keys),
                                          100*(lab["G2"]-1), predict(feat[:3], base_weights)[0],
                                          predict(feat, weights)[0], _outside(feat, x)))
        for k in astc:
            feat = np.array(feature(k))
            pred = predict(feat, weights)
            outside = _outside(feat, x)
            unmodeled = unidentified and any(r["warm_l2_miss"] for r in trials[profile, k].values())
            for j, v in enumerate(VARIANTS):
                estimates.append(dict(**_tags(k, profile, v), proxy_vs_b0_pct=float(pred[j]),
                                      format_holdout_p90_abs_pp=float(q90[j]), outside_range=outside,
                                      format_holdout_max_abs_pp=float(worst[j]),
                                      unmodeled_dram=int(unmodeled),
                                      extrapolated_size=int(k[0] != 256)))
    return validation, estimates, models
