"""Experiment configuration: typed specs with YAML (de)serialisation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def _known_fields(cls) -> set[str]:
    return {f.name for f in fields(cls)}


@dataclass
class TrainSpec:
    optimizer: str = "adam"  # adam | adamw | sgd
    lr: float = 1e-3
    steps: int = 6000
    samples_per_step: Optional[int] = None  # None -> full batch (every pixel)
    lr_schedule: str = "cosine"  # none | cosine
    lr_min_ratio: float = 0.01
    grad_clip: Optional[float] = None
    log_every: int = 25
    eval_every: int = 500
    device: str = "cuda"

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "TrainSpec":
        d = dict(d or {})
        unknown = set(d) - _known_fields(cls)
        if unknown:
            raise ValueError(f"unknown train keys: {sorted(unknown)}")
        return cls(**d)


@dataclass
class ModelSpec:
    name: str
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentConfig:
    name: str
    description: str = ""
    image_size: List[int] = field(default_factory=lambda: [256, 256])
    data_seed: int = 0
    signals: List[str] = field(default_factory=list)
    models: List[ModelSpec] = field(default_factory=list)
    primary_budget: int = 4096
    budgets: List[int] = field(default_factory=lambda: [4096])
    seeds: List[int] = field(default_factory=lambda: [0])
    sweep_seed: int = 99  # hyper-parameters are tuned on a seed that is never reported
    train: TrainSpec = field(default_factory=TrainSpec)
    # model name -> hyper-parameter name -> candidate values
    sweep: Dict[str, Dict[str, List[Any]]] = field(default_factory=dict)
    # supplementary sweeps that probe beyond the balanced `sweep` grid (e.g. a knob whose
    # optimum landed on the edge of the grid); reported separately, never used for selection
    sensitivity: Dict[str, Dict[str, List[Any]]] = field(default_factory=dict)
    # --- EXP-002 additions (all optional, EXP-001 configs are unaffected) ---
    # traditional / analytic codec sweep
    codec_signals: List[str] = field(default_factory=list)
    codec_budgets_bpp: List[float] = field(default_factory=lambda: [0.25, 0.5, 1.0, 2.0, 4.0])
    codec_primary_bpp: float = 2.0
    analytic_signals: List[str] = field(default_factory=list)
    analytic_terms: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 8])
    # feature-grid capacity-allocation ablation (Task 3)
    ablation_signals: List[str] = field(default_factory=list)
    ablation_models: List[str] = field(default_factory=list)
    ablation_seeds: List[int] = field(default_factory=lambda: [0])
    ablation_hp: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # per-budget hyper-parameter selection (Task 4)
    rd_signals: List[str] = field(default_factory=list)
    rd_models: List[str] = field(default_factory=list)
    rd_candidates: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    siren_signals: List[str] = field(default_factory=list)
    siren_seeds: List[int] = field(default_factory=lambda: [0, 1, 2, 3])
    long_cells: List[List[str]] = field(default_factory=list)
    long_mult: int = 3
    # spectral learning dynamics (Task 5)
    dynamics_cells: List[List[str]] = field(default_factory=list)
    dynamics_eval_every: int = 250
    output_dir: str = "runs"

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentConfig":
        d = dict(d)
        d["models"] = [ModelSpec(**m) for m in d.get("models", [])]
        d["train"] = TrainSpec.from_dict(d.get("train"))
        unknown = set(d) - _known_fields(cls)
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False, allow_unicode=True)

    def model_spec(self, name: str) -> ModelSpec:
        for m in self.models:
            if m.name == name:
                return m
        raise KeyError(f"model {name!r} not in config")


@dataclass
class Trial:
    """One (signal, model, budget, seed) training run."""

    signal: str
    model: str
    budget: int
    seed: int
    hp: Dict[str, Any]
    train: TrainSpec
    image_size: List[int]
    data_seed: int
    base_params: Dict[str, Any] = field(default_factory=dict)
    tag: str = ""

    @property
    def trial_id(self) -> str:
        base = f"{self.signal}__{self.model}__b{self.budget}__s{self.seed}"
        return f"{base}__{self.tag}" if self.tag else base


def resolve_hp(
    base_params: Dict[str, Any], train: TrainSpec, hp: Dict[str, Any]
) -> tuple[Dict[str, Any], TrainSpec]:
    """Merge a hyper-parameter dict into model params and train overrides.

    `lr` belongs to the optimiser, everything else (sigma, omega0, grid_ratio,
    init_scale, ...) is forwarded to the model builder.
    """
    model_params = dict(base_params)
    train_out = replace(train)
    for key, value in hp.items():
        if key == "lr":
            train_out.lr = float(value)
        else:
            model_params[key] = value
    return model_params, train_out
