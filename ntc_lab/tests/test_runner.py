"""End-to-end trial archiving: every artifact must be written and readable."""

from __future__ import annotations

import json

import pandas as pd
import torch

from ntc_lab.config import TrainSpec, Trial
from ntc_lab.runner import flatten, load_records, run_trials

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _trial(**kw) -> Trial:
    base = dict(
        signal="smooth_lowfreq",
        model="relu_mlp",
        budget=512,
        seed=0,
        hp={"lr": 0.003},
        train=TrainSpec(steps=40, lr=0.003, log_every=10, eval_every=25, device=DEVICE),
        image_size=(32, 32),
        data_seed=0,
        base_params={},
    )
    base.update(kw)
    return Trial(**base)


def test_trial_archives_every_artifact(tmp_path):
    records = run_trials([_trial()], tmp_path / "main")
    assert len(records) == 1
    trial_dir = tmp_path / "main" / records[0]["trial_id"]
    for name in ("metrics.json", "config.yaml", "history.csv", "recon.npy", "payload_fp32.npz"):
        assert (trial_dir / name).exists(), f"missing {name}"

    with open(trial_dir / "metrics.json", "r", encoding="utf-8") as fh:
        rec = json.load(fh)
    assert rec["status"] == "ok"
    assert rec["hp"] == {"lr": 0.003}

    # log and eval cadences differ, so the frame must merge them without losing rows
    hist = pd.read_csv(trial_dir / "history.csv")
    assert list(hist.columns) == ["step", "lr", "train_loss", "eval_mse", "eval_psnr"]
    assert len(hist) == len(set(hist["step"]))
    assert hist["eval_mse"].notna().sum() == 3  # step 0, 25, 39
    assert hist["train_loss"].notna().sum() == 5  # step 0, 10, 20, 30, 39


def test_skip_existing_reuses_the_archive(tmp_path):
    first = run_trials([_trial()], tmp_path / "main")
    second = run_trials([_trial()], tmp_path / "main")
    assert first[0]["trial_id"] == second[0]["trial_id"]
    assert first[0]["train"]["seconds"] == second[0]["train"]["seconds"]


def test_failing_trial_is_recorded_not_raised(tmp_path):
    records = run_trials([_trial(model="does_not_exist")], tmp_path / "main")
    assert records == []
    with open(tmp_path / "main" / "failures.json", "r", encoding="utf-8") as fh:
        failures = json.load(fh)
    assert len(failures) == 1
    assert failures[0]["trial_id"].startswith("smooth_lowfreq__does_not_exist")


def test_flatten_and_load_records_round_trip(tmp_path):
    run_trials([_trial()], tmp_path / "main")
    records = load_records(tmp_path / "main")
    df = flatten(records)
    assert len(df) == 1
    for col in ("psnr", "ssim", "mse", "scalars", "bpp_npz_fp32", "band_96+_db"):
        assert col in df.columns
    assert df.loc[0, "hp"] == '{"lr": 0.003}'
