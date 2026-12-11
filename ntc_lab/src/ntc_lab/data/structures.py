"""EXP-002 signals: explicit structure classes on top of the EXP-001 set.

Every generator is registered in the same `SIGNALS` registry as EXP-001, so the
existing runner / archive machinery works unchanged.  The generated images are
256x256 grayscale in [0, 1] with the platform coordinate convention

    u = (col + 0.5) / W,  v = (row + 0.5) / H,  x = 2u - 1,  y = 2v - 1.

Structure classes (the axis EXP-002 studies):

    tone_<f>cpi      one plane wave, f cycles / image          (sparse spectrum, stationary)
    local_highfreq   low-frequency base + ripple inside a disc  (localised high frequency)
    chirp_2d         instantaneous frequency grows with position (spectrum is a curve, not a point)
    piecewise_edges  piecewise constant regions, 1-px hard edges (broadband, localised in space)
    pattern_plus_noise  tiled motif + local random patches       (repetition + local randomness)
    texture_<name>   real material crops, NOT min-max normalised

Real textures keep their measured luminance range (no min-max): rescaling a real
material would change exactly the quantity under study.  Synthetic signals are
min-max normalised to [0, 1] like in EXP-001 so PSNR (peak = 1) stays comparable.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .synthetic import SIGNALS, minmax, pixel_grid


def _uv(height: int, width: int):
    u, v = pixel_grid(height, width)
    return u, v, 2.0 * u - 1.0, 2.0 * v - 1.0


@SIGNALS.register("tone_4cpi")
def tone_4cpi(height: int = 256, width: int = 256, seed: int = 0) -> np.ndarray:
    """One vertical plane wave, 4 cycles per image (64-pixel period)."""
    u, _, _, _ = _uv(height, width)
    return minmax(0.5 + 0.5 * np.sin(2.0 * np.pi * 4.0 * u))


@SIGNALS.register("tone_16cpi")
def tone_16cpi(height: int = 256, width: int = 256, seed: int = 0) -> np.ndarray:
    """One vertical plane wave, 16 cycles per image (16-pixel period)."""
    u, _, _, _ = _uv(height, width)
    return minmax(0.5 + 0.5 * np.sin(2.0 * np.pi * 16.0 * u))


@SIGNALS.register("tone_32cpi")
def tone_32cpi(height: int = 256, width: int = 256, seed: int = 0) -> np.ndarray:
    """One vertical plane wave, 32 cycles per image (8-pixel period).

    `highfreq_periodic` (EXP-001) has the same radial frequency but is a *product*
    of two sinusoids (a 4-plane-wave checkerboard), so the two are not duplicates.
    """
    u, _, _, _ = _uv(height, width)
    return minmax(0.5 + 0.5 * np.sin(2.0 * np.pi * 32.0 * u))


@SIGNALS.register("tone_60cpi")
def tone_60cpi(height: int = 256, width: int = 256, seed: int = 0) -> np.ndarray:
    """One vertical plane wave, 60 cycles per image (4.27-pixel period, near Nyquist/2).

    60 rather than 64 cpi on purpose: at exactly 4 pixels per period the samples
    land on two phase values and min-max turns the result into a binary stripe
    pattern, which would make the "single tone" and "hard edge" classes overlap.
    """
    u, _, _, _ = _uv(height, width)
    return minmax(0.5 + 0.5 * np.sin(2.0 * np.pi * 60.0 * u))


@SIGNALS.register("chirp_radial")
def chirp_radial(height: int = 256, width: int = 256, seed: int = 0) -> np.ndarray:
    """Non-separable radial chirp: instantaneous radial frequency 2 -> 62 cycles/image.

    Unlike `chirp_2d`, the phase depends on sqrt(u^2 + v^2), so the image is *not* a
    sum of one horizontal and one vertical 1-D chirp.  Its spectrum is a family of
    concentric rings, which no small set of DCT or Fourier basis functions spans;
    this is the case where "frequency varies with position" actually costs bits.
    """
    u, v, _, _ = _uv(height, width)
    r = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2) / np.sqrt(0.5)
    phi = 2.0 * r + 0.5 * (62.0 - 2.0) * r**2
    return minmax(0.5 + 0.4 * np.sin(2.0 * np.pi * phi))


@SIGNALS.register("local_highfreq")
def local_highfreq(height: int = 256, width: int = 256, seed: int = 0) -> np.ndarray:
    """Stationary low-frequency base plus a 44-cycle ripple confined to a disc.

    The signal is non-stationary: its spectrum is wide, but the high-frequency
    energy exists only inside ~15% of the area, so neither "sparse spectrum" nor
    "band-limited" describes it.
    """
    u, v, x, y = _uv(height, width)
    base = 0.30 * np.sin(np.pi * 1.0 * x + 0.4) * np.cos(np.pi * 0.8 * y - 0.2)
    r = np.sqrt((u - 0.68) ** 2 + (v - 0.32) ** 2)
    mask = 1.0 / (1.0 + np.exp((r - 0.22) / 0.02))  # soft disc, radius 0.22
    ripple = 0.30 * mask * np.sin(2.0 * np.pi * 44.0 * u) * np.sin(2.0 * np.pi * 44.0 * v)
    return minmax(0.5 + base + ripple)


@SIGNALS.register("chirp_2d")
def chirp_2d(height: int = 256, width: int = 256, seed: int = 0) -> np.ndarray:
    """Separable linear chirp: instantaneous frequency 1 -> 40 (u) and 1 -> 24 (v) cpi.

    A single sinusoid whose frequency varies with position: its 2D spectrum is a
    pair of curves rather than a small set of points, and no fixed band contains
    all of its energy.
    """
    u, v, _, _ = _uv(height, width)
    phi_u = 1.0 * u + 0.5 * (40.0 - 1.0) * u**2
    phi_v = 1.0 * v + 0.5 * (24.0 - 1.0) * v**2
    f = 0.5 + 0.25 * np.sin(2.0 * np.pi * phi_u) + 0.25 * np.sin(2.0 * np.pi * phi_v)
    return minmax(f)


@SIGNALS.register("piecewise_edges")
def piecewise_edges(height: int = 256, width: int = 256, seed: int = 0) -> np.ndarray:
    """Piecewise-constant regions with 1-pixel hard edges (no band limit at all).

    Regions: background, a diagonal half plane, a disc, a rectangle and a thin bar.
    The image is piecewise smooth in the sense of total variation but has infinite
    ideal bandwidth at every edge, which is the opposite of `tone_*`.
    """
    u, v, _, _ = _uv(height, width)
    f = np.full_like(u, 0.12)
    f = np.where(u + 0.55 * v > 0.95, 0.62, f)                      # diagonal half plane
    f = np.where((u - 0.30) ** 2 + (v - 0.70) ** 2 < 0.17**2, 0.88, f)  # disc
    f = np.where((u > 0.58) & (u < 0.93) & (v > 0.08) & (v < 0.30), 0.34, f)  # rectangle
    f = np.where((u > 0.10) & (u < 0.50) & (v > 0.40) & (v < 0.435), 0.72, f)  # thin bar
    return minmax(f)


@SIGNALS.register("pattern_plus_noise")
def pattern_plus_noise(height: int = 256, width: int = 256, seed: int = 0) -> np.ndarray:
    """An 8x8 tiling of one 32x32 motif plus two local random patches.

    Repetition makes the spectrum a comb of harmonics; the random patches are
    broadband *and* localised, so a codec that models global periodicity and one
    that spends bits locally both have something to gain.
    """
    th, tw = height // 8, width // 8
    tv, tu = np.meshgrid(
        (np.arange(th) + 0.5) / th, (np.arange(tw) + 0.5) / tw, indexing="ij"
    )
    motif = (
        0.5
        + 0.22 * np.sin(2.0 * np.pi * 2.0 * tu) * np.cos(2.0 * np.pi * 3.0 * tv)
        + 0.14 * np.sign(np.sin(2.0 * np.pi * 4.0 * tu) * np.sin(2.0 * np.pi * 4.0 * tv))
    )
    tile = minmax(motif)
    f = np.tile(tile, (8, 8))[:height, :width].astype(np.float64)
    rng = np.random.default_rng(seed)
    for cy, cx in ((0.26, 0.24), (0.70, 0.64)):
        y0, x0 = int(cy * height), int(cx * width)
        hh = ww = max(8, height // 8)
        patch = rng.uniform(-0.28, 0.28, size=(hh, ww))
        f[y0 : y0 + hh, x0 : x0 + ww] += patch
    return minmax(f)


# --------------------------------------------------------------------------------------
# Real material textures: crops of the rendered reference scenes shipped with the repo.
# `box` is (x0, y0, x1, y1) in the source image, exactly the windows used by
# docs/explainer/assets/crops.txt.  The source PNGs are 2560x1440 renders, so the crop
# keeps real material detail without JPEG artefacts.
# --------------------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[4]

TEXTURES = {
    "texture_marble_column": {
        "path": "references/01_atrium_ground/GT.png",
        "box": (572, 576, 892, 896),
        "desc": "大理石/石灰岩柱与拱券（室内中庭渲染）",
    },
    "texture_stone_inscription": {
        "path": "references/03_door_detail/GT.png",
        "box": (348, 164, 668, 484),
        "desc": "石材拱券与刻字（粗面石砌体）",
    },
    "texture_stone_blocks": {
        "path": "references/06_ceiling_detail/GT.png",
        "box": (1158, 708, 1478, 1028),
        "desc": "石砌块、柱础与拱洞（建筑构件）",
    },
    "texture_stone_wall": {
        "path": "references/08_stone_closeup/GT.png",
        "box": (1852, 264, 2172, 584),
        "desc": "灰砖石墙与铁艺吊灯（近距离材质）",
    },
    "texture_mossy_brick": {
        "path": "docs/explainer/assets/mat_diffuse_gt.jpg",
        "box": (0, 48, 1024, 1024),  # crop off the burned-in caption strip
        "desc": "苔藓砖石漫反射反照率（FNTC 参考材质）",
    },
}


def load_texture(name: str, height: int = 256, width: int = 256) -> np.ndarray:
    """Load a real material crop as grayscale float32 in [0, 1] (no min-max).

    `name` may be given with or without the `texture_` prefix.
    """
    key = name if name in TEXTURES else f"texture_{name}"
    if key not in TEXTURES:
        raise KeyError(f"unknown texture {name!r}; available: {sorted(TEXTURES)}")
    from PIL import Image

    spec = TEXTURES[key]
    path = (_REPO_ROOT / spec["path"]).resolve()
    if not path.exists():
        raise FileNotFoundError(f"texture source missing: {path}")
    with Image.open(path) as img:
        crop = img.convert("L").crop(spec["box"])
        if crop.size != (width, height):
            crop = crop.resize((width, height), Image.BICUBIC)
        return np.asarray(crop, dtype=np.float32) / 255.0


TEXTURE_DESCRIPTIONS = {name: spec["desc"] for name, spec in TEXTURES.items()}
