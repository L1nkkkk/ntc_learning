"""Generate web-sized assets for the NTC explainer page.

The originals under references/ are 2560x1440 PNGs (5-6 MB each) and the
training comparison strips are 4096x1024, which is far too heavy for a page
that shows 24+ of them. This script derives downscaled JPEGs plus a
high-detail crop per scene, so the detail differences stay visible.

Usage (from the workspace root):
    .venv\\Scripts\\python.exe tools\\make_explainer_assets.py
"""

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "references"
RUN = ROOT / "results" / "00_env_setup" / "26_11_06_18_54_41_058335"
MEDIA = RUN / "media" / "Compare_Material" / "iter_00000199"
DATA = ROOT / "third_party" / "NeuralTextureTraining" / "data" / "test"
DIFF = ROOT / "results" / "diff"
OUT = ROOT / "docs" / "explainer" / "assets"

SOURCES = {
    "diffuse": "Ground068_1K-JPG_Color.jpg",
    "normal": "Ground068_1K-JPG_NormalGL.jpg",
    "roughness": "Ground068_1K-JPG_Roughness.jpg",
    "ao": "Ground068_1K-JPG_AmbientOcclusion.jpg",
    "displacement": "Ground068_1K-JPG_Displacement.jpg",
}

CHANNELS = ["Diffuse", "Normal", "Roughness", "Occlusion", "Displacement"]


def resize_to(img, width):
    if img.width <= width:
        return img
    height = round(img.height * width / img.width)
    return img.resize((width, height), Image.LANCZOS)


def save_jpg(img, name, width, quality=88):
    resize_to(img, width).convert("RGB").save(OUT / name, quality=quality, optimize=True)


def save_png(img, name, width):
    resize_to(img, width).save(OUT / name, optimize=True)


def window_sum(a, k):
    c = np.cumsum(np.cumsum(np.pad(a, ((1, 0), (1, 0))), axis=0), axis=1)
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def detail_box(img, size=320):
    """Locate the busiest square: highest mean gradient magnitude."""
    half = np.asarray(img.convert("L").resize((img.width // 2, img.height // 2)), dtype=np.float32)
    gy, gx = np.gradient(half)
    k = size // 2
    score = window_sum(np.abs(gx) + np.abs(gy), k)
    y, x = np.unravel_index(int(np.argmax(score)), score.shape)
    x, y = x * 2, y * 2
    x = min(max(x, 0), img.width - size)
    y = min(max(y, 0), img.height - size)
    return (x, y, x + size, y + size)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    for key, filename in SOURCES.items():
        save_jpg(Image.open(DATA / filename), f"src_{key}.jpg", 512)

    scenes = sorted(p for p in REFS.iterdir() if p.is_dir())
    crops = {}
    for scene in scenes:
        name = scene.name
        gt = Image.open(scene / "GT.png")
        variants = {"gt": gt}
        for label, filename in (("baseline", "Baseline.png"), ("fntc", "FNTC_Recompressed.png")):
            path = scene / filename
            if path.exists():
                variants[label] = Image.open(path)
        box = detail_box(gt)
        crops[name] = box
        for label, img in variants.items():
            save_jpg(img, f"sc_{name}_{label}.jpg", 1000)
            patch = img.crop(box)
            patch = patch.resize((patch.width * 2, patch.height * 2), Image.LANCZOS)
            patch.convert("RGB").save(OUT / f"crop_{name}_{label}.jpg", quality=92, optimize=True)
        for label in ("Baseline", "FNTC_Recompressed"):
            path = DIFF / name / f"{label}_diff.png"
            if path.exists():
                save_png(Image.open(path), f"diff_{name}_{label}.png", 640)
        print(f"{name}: detail crop {box}")

    for channel in CHANNELS:
        for label, prefix in (("gt", "GT"), ("base", "Baseline"), ("uncompressed", "Uncompressed"),
                              ("recompressed", "Recompressed")):
            if label == "gt":
                path = MEDIA / f"{channel}_GT[1024x1024].png"
            elif label == "base":
                fmt = {"Diffuse": "BC7", "Normal": "BC5"}.get(channel, "BC1")
                path = MEDIA / f"{channel}_{fmt}.png"
            else:
                path = MEDIA / f"{channel}_FNTC_{label}.png"
            if path.exists():
                save_jpg(Image.open(path), f"mat_{channel.lower()}_{label}.jpg", 480)
        strip = MEDIA / f"comparison_strip_{channel}.png"
        if strip.exists():
            save_jpg(Image.open(strip), f"strip_{channel.lower()}.jpg", 1280, quality=86)

    (OUT / "crops.txt").write_text(
        "\n".join(f"{k} {v}" for k, v in crops.items()), encoding="utf-8")
    total = sum(p.stat().st_size for p in OUT.iterdir() if p.suffix in (".jpg", ".png"))
    print(f"{len(list(OUT.iterdir()))} files, {total / 1e6:.1f} MB in {OUT}")


if __name__ == "__main__":
    main()
