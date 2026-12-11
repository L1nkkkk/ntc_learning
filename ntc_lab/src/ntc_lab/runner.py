"""Trial execution, archiving and aggregation."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import yaml

from .analysis.spectrum import band_error
from .config import ExperimentConfig, Trial, resolve_hp
from .data import load_field
from .metrics import all_metrics
from .models import build_model
from .storage import payload_arrays, storage_report
from .train import seed_everything, train_model


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=15
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


_UNSAFE_CHARS = str.maketrans({c: "-" for c in ':\\/*?"<>|'})


def safe_dirname(name: str) -> str:
    """A Windows-safe directory name for a trial id.

    Signal names may contain ':' (`texture:stone_wall`) or other characters that are
    legal in a string but not in a Windows path.  Only the *directory* is sanitised;
    the archived `trial_id` keeps its original spelling.
    """
    return name.translate(_UNSAFE_CHARS).rstrip(" .")


def trial_dir(out_dir: Path, trial: Trial) -> Path:
    return Path(out_dir) / safe_dirname(trial.trial_id)


def env_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "git_commit": git_commit(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            {
                "gpu_name": props.name,
                "gpu_capability": f"{props.major}.{props.minor}",
                "gpu_memory_mb": round(props.total_memory / 1024**2),
                "gpu_count": torch.cuda.device_count(),
            }
        )
    return info


def history_frame(history: Dict[str, List[float]]) -> pd.DataFrame:
    """Training curve as a tidy frame; eval columns are sparse and aligned on `step`."""
    dense = pd.DataFrame(
        {
            "step": history["step"],
            "lr": history["lr"],
            "train_loss": history["train_loss"],
        }
    )
    evals = pd.DataFrame(
        {
            "step": history["eval_step"],
            "eval_mse": history["eval_mse"],
            "eval_psnr": history["eval_psnr"],
        }
    )
    return dense.merge(evals, on="step", how="outer").sort_values("step").reset_index(drop=True)


def run_trial(trial: Trial, out_dir: Path, skip_existing: bool = True) -> Dict[str, Any]:
    """Train one model on one signal and archive everything under out_dir/trial_id."""
    trial_dir = Path(out_dir) / safe_dirname(trial.trial_id)
    metrics_path = trial_dir / "metrics.json"
    if skip_existing and metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    field = load_field(
        trial.signal, trial.image_size[0], trial.image_size[1], trial.data_seed
    )
    coords, values = field.coords(), field.values()
    model_params, train_spec = resolve_hp(trial.base_params, trial.train, trial.hp)
    # The trial seed also drives the model's own generators (Fourier B matrix,
    # grid initialisation), so multi-seed statistics cover the whole model.
    model_params["seed"] = int(trial.seed)

    seed_everything(trial.seed)
    model, model_cfg = build_model(trial.model, model_params, budget=trial.budget)
    outcome = train_model(model, coords, values, train_spec, seed=trial.seed)

    device = torch.device(train_spec.device)
    model.eval()
    with torch.no_grad():
        pred = model(coords.to(device)).clamp(0.0, 1.0)
    recon = field.reshape(pred).astype(np.float32)

    metrics = all_metrics(field.image, recon)
    storage = storage_report(model, model_cfg, num_pixels=field.height * field.width)
    record: Dict[str, Any] = {
        "trial_id": trial.trial_id,
        "signal": trial.signal,
        "model": trial.model,
        "budget": int(trial.budget),
        "seed": int(trial.seed),
        "hp": trial.hp,
        "base_params": trial.base_params,
        "model_config": model_cfg,
        "train_spec": asdict(train_spec),
        "image_size": list(trial.image_size),
        "data_seed": int(trial.data_seed),
        "status": "diverged" if outcome.diverged else "ok",
        "metrics": metrics,
        "storage": storage,
        "band_error": band_error(field.image, recon),
        "train": {
            "seconds": outcome.seconds,
            "ms_per_step": outcome.ms_per_step,
            "diverged_step": outcome.diverged_step,
            **outcome.diagnostics,
        },
    }

    trial_dir.mkdir(parents=True, exist_ok=True)
    np.save(trial_dir / "recon.npy", recon)
    np.savez(trial_dir / "payload_fp32.npz", **payload_arrays(model))
    history_frame(outcome.history).to_csv(trial_dir / "history.csv", index=False)
    with open(trial_dir / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(
            {
                "trial_id": trial.trial_id,
                "signal": trial.signal,
                "model": trial.model,
                "budget": trial.budget,
                "seed": trial.seed,
                "hp": trial.hp,
                "base_params": trial.base_params,
                "model_config": model_cfg,
                "train": asdict(train_spec),
                "image_size": list(trial.image_size),
                "data_seed": trial.data_seed,
            },
            fh,
            sort_keys=False,
            allow_unicode=True,
        )
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2, ensure_ascii=False)
    return record


def run_trials(
    trials: Sequence[Trial],
    out_dir: Path,
    skip_existing: bool = True,
    progress_every: int = 1,
) -> List[Dict[str, Any]]:
    """Run trials sequentially; a crashing trial is recorded, not fatal."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    for i, trial in enumerate(trials):
        t0 = time.perf_counter()
        try:
            rec = run_trial(trial, out_dir, skip_existing=skip_existing)
            records.append(rec)
            if progress_every and (i % progress_every == 0 or i == len(trials) - 1):
                m = rec["metrics"]
                print(
                    f"[{i + 1}/{len(trials)}] {trial.trial_id}: "
                    f"PSNR {m['psnr']:.2f} dB SSIM {m['ssim']:.4f} "
                    f"scalars {rec['storage']['scalars']} "
                    f"({rec['train']['seconds']:.1f}s train, {time.perf_counter() - t0:.1f}s wall)",
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001 - failures are part of the record
            tb = traceback.format_exc()
            failures.append({"trial_id": trial.trial_id, "error": repr(exc), "traceback": tb})
            print(f"[{i + 1}/{len(trials)}] {trial.trial_id}: FAILED {exc!r}", flush=True)
    if failures:
        path = out_dir / "failures.json"
        existing: List[Dict[str, Any]] = []
        if path.exists():
            with open(path, "r", encoding="utf-8") as fh:
                existing = json.load(fh)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(existing + failures, fh, indent=2, ensure_ascii=False)
    return records


_ROW_COLUMNS = (
    "trial_id",
    "signal",
    "model",
    "budget",
    "seed",
    "status",
    "hp",
    "model_config",
    "scalars",
    "bytes_theoretical_fp32",
    "bytes_theoretical_fp16",
    "bytes_npz_fp32",
    "bytes_npz_fp32_compressed",
    "bytes_npz_fp16",
    "bytes_torch_state_dict",
    "bytes_config_header",
    "bpp_theoretical_fp32",
    "bpp_npz_fp32",
    "mse",
    "psnr",
    "ssim",
    "optimizer",
    "lr",
    "steps",
    "samples_per_step",
    "total_samples",
    "train_seconds",
    "ms_per_step",
    "final_train_loss",
    "rel_improve_tail",
    "converged",
    "best_eval_psnr",
    "best_eval_step",
)


def flatten(records: Iterable[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for r in records:
        st = r["storage"]
        tr = r["train"]
        row = {
            "trial_id": r["trial_id"],
            "signal": r["signal"],
            "model": r["model"],
            "budget": r["budget"],
            "seed": r["seed"],
            "status": r["status"],
            "hp": json.dumps(r["hp"], sort_keys=True),
            "model_config": json.dumps(r["model_config"], sort_keys=True),
            "scalars": st["scalars"],
            "bytes_theoretical_fp32": st["theoretical_bytes"]["fp32"],
            "bytes_theoretical_fp16": st["theoretical_bytes"]["fp16"],
            "bytes_npz_fp32": st["actual_bytes"]["npz_fp32"],
            "bytes_npz_fp32_compressed": st["actual_bytes"]["npz_fp32_compressed"],
            "bytes_npz_fp16": st["actual_bytes"]["npz_fp16"],
            "bytes_torch_state_dict": st["actual_bytes"]["torch_state_dict_fp32"],
            "bytes_config_header": st["config_header_bytes"],
            "bpp_theoretical_fp32": st["bpp"]["theoretical_fp32"],
            "bpp_npz_fp32": st["bpp"]["npz_fp32"],
            "mse": r["metrics"]["mse"],
            "psnr": r["metrics"]["psnr"],
            "ssim": r["metrics"]["ssim"],
            "optimizer": r["train_spec"]["optimizer"],
            "lr": r["train_spec"]["lr"],
            "steps": r["train_spec"]["steps"],
            "samples_per_step": tr["samples_per_step"],
            "total_samples": tr["total_samples"],
            "train_seconds": tr["seconds"],
            "ms_per_step": tr["ms_per_step"],
            "final_train_loss": tr["final_train_loss"],
            "rel_improve_tail": tr["rel_improve_tail"],
            "converged": tr["converged"],
            "best_eval_psnr": tr["best_eval_psnr"],
            "best_eval_step": tr["best_eval_step"],
        }
        for label, val in zip(r["band_error"]["labels"], r["band_error"]["rel_db"]):
            row[f"band_{label}_db"] = val
        rows.append(row)
    if not rows:
        # keep the schema so that groupby / concat on a phase with no records still works
        return pd.DataFrame(columns=list(_ROW_COLUMNS))
    return pd.DataFrame(rows)


def load_records(out_dir: Path) -> List[Dict[str, Any]]:
    out_dir = Path(out_dir)
    records = []
    for path in sorted(out_dir.glob("*/metrics.json")):
        with open(path, "r", encoding="utf-8") as fh:
            records.append(json.load(fh))
    return records
