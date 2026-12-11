"""Visualize the trained BC1 latents: what the "latent" actually looks like.

A latent is not a colour texture. Dumping its four channels separately makes
that obvious: each channel is a nearly uniform, smooth, low-contrast field --
there is no picture in it. All the visible detail lives in the decoder.

Usage (from the workspace root):
    .venv\\Scripts\\python.exe tools\\show_latent.py
"""

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODELS = (ROOT / "results" / "00_env_setup" / "26_11_06_18_54_41_058335"
          / "models" / "train_result_199")
OUT = ROOT / "docs" / "explainer" / "assets"


def stretch(a: np.ndarray) -> np.ndarray:
    """Percentile stretch so a low-contrast channel becomes visible."""
    lo, hi = np.percentile(a, 1), np.percentile(a, 99)
    if hi - lo < 1e-6:
        return np.zeros_like(a)
    return np.clip((a - lo) / (hi - lo), 0, 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panels = []

    for grid in (0, 1):
        path = MODELS / f"feature_grid_{grid}_bc1_0.dds"
        img = Image.open(path).convert("RGBA")
        a = np.asarray(img, dtype=np.float32) / 255.0
        print(f"{path.name}: {a.shape}, "
              f"channel means {a.reshape(-1, 4).mean(0).round(3)}, "
              f"stds {a.reshape(-1, 4).std(0).round(4)}")

        # RGB as stored (what a naive viewer would show)
        Image.fromarray((np.clip(a[..., :3], 0, 1) * 255).astype(np.uint8)).save(
            OUT / f"latent_{grid}_rgb.png")

        # Each channel, percentile stretched, tiled 2x2 at half size
        tiles = []
        for ch in range(4):
            s = stretch(a[..., ch])
            tiles.append(Image.fromarray((s * 255).astype(np.uint8)).resize((512, 512), Image.NEAREST))
        sheet = Image.new("L", (1024, 1024))
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % 2) * 512, (i // 2) * 512))
        sheet.save(OUT / f"latent_{grid}_channels.png")
        panels.append(f"latent_{grid}_channels.png")

    print("wrote", ", ".join(panels))


if __name__ == "__main__":
    main()
