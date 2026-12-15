"""Local preflight and opt-in recovery of the six EXP-010 joint checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from . import exp010
from .exp009_infra import ntc_lab_root

MATERIALS = ("stone_paving070", "ground_068", "metal_plates013")
CONTROL = "L3_G2_0.0"
CASE = "L3_mean_0.2"


def _restore_image(entry, dest: Path):
    """Prefer a checked-out submodule. Never save a Git LFS pointer as a JPEG."""
    source = ntc_lab_root().parent / "third_party" / entry["submodule"] / entry["directory"] / dest.name
    digest = entry["sha256"][dest.name]
    data = source.read_bytes() if source.is_file() else b""
    if hashlib.sha256(data).hexdigest() != digest:
        url = f"{entry['base_url']}/{entry['directory']}/{dest.name}"
        print(f"Fetching {url}", flush=True)
        with urlopen(url, timeout=90) as response:
            data = response.read(16 * 1024 * 1024)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected asset SHA-256 for {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as stream:
        stream.write(data)


def _missing_images(root, size, material, entry):
    processed = root / f"processed_{size}" / material
    if all((processed / f).is_file() for f in ("tensor.npy", "meta.json")):
        return []
    paths = [root / "raw" / material / filename for filename in entry["sha256"]]
    return [p for p in paths if not p.is_file()]


def _missing_models(root, size, seed, material):
    folder = root / f"{material}_{size}_s{seed}" / "joint"
    missing = []
    for tag in (CONTROL, CASE):
        files = ["result.json", "model.pt"]
        if tag == CASE:
            files.append("modulation.bin")
        if not all((folder / tag / f).is_file() for f in files):
            missing.append(tag)
    return missing


def ensure_inputs(args, materials):
    """Check everything before launching a training job. EXP-010 reuses finished variants."""
    manifest = json.loads((ntc_lab_root() / "configs/exp011b_assets.json").read_text(encoding="utf-8"))
    images, rebuild = [], []
    for name in materials:
        missing = _missing_images(args.pbr_root, args.size, name, manifest[name])
        images.extend((manifest[name], path) for path in missing)
        tags = _missing_models(args.exp010_root, args.size, args.seed, name)
        if tags:
            rebuild.append(name)
        print(f"{name}: missing images={len(missing)}, missing checkpoints={','.join(tags) or 'none'}")
    if not images and not rebuild:
        return True
    if not args.prepare_missing:
        print("Missing local inputs. Use --prepare-missing to restore missing JPEGs and train "
              "missing models, or specify --pbr-root and --exp010-root.")
        return False
    for entry, path in images:
        _restore_image(entry, path)
    if rebuild:
        parser = argparse.ArgumentParser()
        exp010.add_arguments(parser)
        train = parser.parse_args([
            "--phase", "joint", "--centers", "mean", "--alphas", "0.2",
            "--materials", ",".join(rebuild), "--seeds", str(args.seed),
            "--size", str(args.size), "--device", args.device,
            "--pbr-root", str(args.pbr_root), "--output", str(args.exp010_root),
        ])
        exp010.run(train, write_report=False)
    return True
