"""Environment detection and CUDA training verification."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import torch


def _run(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return (out.stdout or out.stderr or "").strip()
    except Exception as exc:  # noqa: BLE001
        return f"unavailable ({exc!r})"


def nvidia_smi() -> Dict[str, str]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": "false"}
    raw = _run(
        [
            exe,
            "--query-gpu=name,driver_version,memory.total,compute_cap",
            "--format=csv,noheader",
        ]
    )
    parts = [p.strip() for p in raw.split(",")]
    return {
        "available": "true",
        "name": parts[0] if len(parts) > 0 else raw,
        "driver_version": parts[1] if len(parts) > 1 else "",
        "memory_total": parts[2] if len(parts) > 2 else "",
        "compute_capability": parts[3] if len(parts) > 3 else "",
        "cuda_driver_version": _run([exe, "--query-gpu=driver_version", "--format=csv,noheader"]),
    }


def cpu_memory() -> Dict[str, Any]:
    info: Dict[str, Any] = {"cpu_count_logical": __import__("os").cpu_count()}
    if platform.system() == "Windows":
        raw = _run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_ComputerSystem | "
                "Select-Object -ExpandProperty TotalPhysicalMemory",
            ]
        )
        try:
            info["memory_total_gb"] = round(int(raw) / 1024**3, 1)
        except ValueError:
            info["memory_total_gb"] = raw
        cpu = _run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_Processor | Select-Object -ExpandProperty Name",
            ]
        )
        info["cpu_model"] = cpu.splitlines()[0] if cpu else ""
    return info


def detect() -> Dict[str, Any]:
    return {
        "os": {
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "cpu_memory": cpu_memory(),
        "gpu": nvidia_smi(),
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
        },
        "torch": {
            "version": torch.__version__,
            "cuda_build": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "cuda_available": bool(torch.cuda.is_available()),
            "device_count": torch.cuda.device_count(),
        },
        "tools": {
            "git": _run(["git", "--version"]),
            "uv": _run(["uv", "--version"]),
        },
    }


def verify_cuda_training(steps: int = 300, device: str = "cuda") -> Dict[str, Any]:
    """Fit a tiny MLP on GPU and report whether the loss really goes down."""
    if not torch.cuda.is_available():
        return {"device": device, "ok": False, "reason": "cuda not available"}
    dev = torch.device(device)
    gen = torch.Generator().manual_seed(0)
    x = torch.rand(4096, 2, generator=gen) * 2 - 1
    y = (torch.sin(3.0 * x[:, :1]) * torch.cos(2.0 * x[:, 1:])).to(dev)
    x = x.to(dev)
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(),
        torch.nn.Linear(64, 1),
    ).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    props = torch.cuda.get_device_properties(0)
    return {
        "device": device,
        "ok": bool(losses[-1] < 0.5 * losses[0]),
        "first_loss": losses[0],
        "final_loss": losses[-1],
        "steps": steps,
        "gpu_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "arch_list": torch.cuda.get_arch_list(),
    }


def write_report(path: str | Path) -> Dict[str, Any]:
    report = {"detect": detect(), "cuda_training_check": verify_cuda_training()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    return report
