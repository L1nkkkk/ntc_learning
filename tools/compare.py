"""Compare Baseline / FNTC_Recompressed against GT for every scene in references/.

Usage:
    python tools/compare.py [--refs references] [--csv results/metrics.csv] [--diff results/diff]
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

CANDIDATES = ["Baseline", "FNTC_Recompressed"]


def load(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0


def psnr(ref: np.ndarray, img: np.ndarray) -> float:
    mse = np.mean((ref - img) ** 2)
    return float("inf") if mse == 0 else float(10.0 * np.log10(1.0 / mse))


def _gaussian_kernel(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    x = np.arange(size) - size // 2
    k = np.exp(-(x**2) / (2 * sigma**2))
    return k / k.sum()


def _blur(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    # Separable 'valid' convolution, matching the reference SSIM implementation.
    out = np.apply_along_axis(lambda r: np.convolve(r, k, mode="valid"), 1, img)
    return np.apply_along_axis(lambda c: np.convolve(c, k, mode="valid"), 0, out)


def ssim(ref: np.ndarray, img: np.ndarray) -> float:
    """Mean SSIM on luma (Rec.601), Gaussian window 11x11, sigma 1.5."""
    w = np.array([0.299, 0.587, 0.114])
    a, b = ref @ w, img @ w
    k = _gaussian_kernel()
    c1, c2 = 0.01**2, 0.03**2
    mu_a, mu_b = _blur(a, k), _blur(b, k)
    var_a = _blur(a * a, k) - mu_a**2
    var_b = _blur(b * b, k) - mu_b**2
    cov = _blur(a * b, k) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / (
        (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    )
    return float(s.mean())


def save_diff(ref: np.ndarray, img: np.ndarray, path: Path, gain: float = 8.0) -> None:
    d = np.clip(np.abs(ref - img).mean(axis=2) * gain, 0, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((d * 255).astype(np.uint8)).save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", type=Path, default=Path("references"))
    ap.add_argument("--csv", type=Path, default=Path("results/metrics.csv"))
    ap.add_argument("--diff", type=Path, default=None, help="write amplified |GT - X| maps here")
    args = ap.parse_args()

    rows = []
    for scene in sorted(p for p in args.refs.iterdir() if p.is_dir()):
        gt_path = scene / "GT.png"
        if not gt_path.exists():
            continue
        gt = load(gt_path)
        row = {"scene": scene.name}
        for name in CANDIDATES:
            p = scene / f"{name}.png"
            if not p.exists():
                continue
            img = load(p)
            if img.shape != gt.shape:
                raise ValueError(f"{p}: shape {img.shape} != GT {gt.shape}")
            row[f"{name}_PSNR"] = round(psnr(gt, img), 3)
            row[f"{name}_SSIM"] = round(ssim(gt, img), 5)
            if args.diff:
                save_diff(gt, img, args.diff / scene.name / f"{name}_diff.png")
        rows.append(row)
        print(row)

    if not rows:
        print("no scenes found")
        return

    fields = ["scene"] + [f"{n}_{m}" for n in CANDIDATES for m in ("PSNR", "SSIM")]
    mean = {"scene": "MEAN"}
    for f in fields[1:]:
        vals = [r[f] for r in rows if f in r]
        if vals:
            mean[f] = round(float(np.mean(vals)), 5)
    rows.append(mean)
    print(mean)

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
