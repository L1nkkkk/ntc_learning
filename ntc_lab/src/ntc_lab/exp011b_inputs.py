"""Local preflight and opt-in recovery of the six EXP-010 joint checkpoints."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from urllib.request import urlopen

from . import exp010
from .exp009_infra import ntc_lab_root

MATERIALS = ("stone_paving070", "ground_068", "metal_plates013")
CONTROL = "L3_G2_0.0"
CASE = "L3_mean_0.2"
_latest = (0., "startup")


def progress(message):
    """Report only completed work or a named stage. A pause never kills a process."""
    global _latest
    _latest = (time.monotonic(), message)
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)
    flag = os.environ.get("NTC_EXP011B_PAUSE_FILE")
    if flag and Path(flag).exists():
        raise KeyboardInterrupt("EXP-011B pause requested")


@contextmanager
def report_waits():
    """A worker may be blocked in native code. Mark waits separately from actual progress."""
    stop = threading.Event()

    def monitor():
        while not stop.wait(10):
            since, stage = _latest
            idle = time.monotonic() - since
            if since and idle >= 10:
                print(f"[{time.strftime('%H:%M:%S')}] WAIT {idle:.0f}s since update: {stage}", flush=True)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=1)


def _download(url):
    # The socket timeout alone does not limit a slow trickle of bytes.
    for attempt in (1, 2):
        progress(f"Download {attempt}/2 {url}")
        start = last = time.monotonic()
        data = bytearray()
        try:
            with urlopen(url, timeout=20) as response:
                while chunk := response.read1(256 * 1024):
                    data.extend(chunk)
                    if len(data) > 16 * 1024 * 1024:
                        raise ValueError(f"Image too large at {url}")
                    now = time.monotonic()
                    if now - start >= 120:
                        raise TimeoutError("Image exceeded 120 seconds")
                    if now - last >= 3:
                        progress(f"Received {len(data) / 1048576:.2f} MiB for {url.rsplit('/', 1)[1]}")
                        last = now
            return data
        except OSError as exc:
            if attempt == 2:
                raise RuntimeError(f"Download failed: {url}. Check network or use local images under --pbr-root.") from exc
            progress(f"Retrying after {exc}")


def _restore_image(entry, dest: Path):
    """Prefer a checked-out submodule. Never save a Git LFS pointer as a JPEG."""
    source = ntc_lab_root().parent / "third_party" / entry["submodule"] / entry["directory"] / dest.name
    digest = entry["sha256"][dest.name]
    data = source.read_bytes() if source.is_file() else b""
    if hashlib.sha256(data).hexdigest() != digest:
        url = f"{entry['base_url']}/{entry['directory']}/{dest.name}"
        data = _download(url)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected asset SHA-256 for {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    tmp = dest.with_suffix(".jpg.part")
    tmp.write_bytes(data)
    tmp.replace(dest)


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
        progress(f"{name}: missing images={len(missing)}, missing checkpoints={','.join(tags) or 'none'}")
    if not images and not rebuild:
        return True
    if not args.prepare_missing:
        print("Missing local inputs. Use --prepare-missing to restore missing JPEGs and train "
              "missing models, or specify --pbr-root and --exp010-root.")
        return False
    for index, (entry, path) in enumerate(images, 1):
        _restore_image(entry, path)
        progress(f"Image {index}/{len(images)} ready: {path.parent.name}/{path.name}")
    if rebuild:
        parser = argparse.ArgumentParser()
        exp010.add_arguments(parser)
        train = parser.parse_args([
            "--phase", "joint", "--centers", "mean", "--alphas", "0.2",
            "--materials", ",".join(rebuild), "--seeds", str(args.seed),
            "--size", str(args.size), "--device", args.device,
            "--pbr-root", str(args.pbr_root), "--output", str(args.exp010_root),
        ])
        exp010.run(train, write_report=False, progress=progress)
    return True
