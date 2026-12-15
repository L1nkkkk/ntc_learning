"""Real multi-channel PBR material dataset curation, preprocessing, and synthetic controls.

Every real material is stored in unified OpenGL tangent-space & color convention:
    T in [0, 1]^{H x W x C}   (float32)

Channel conventions (NO independent per-channel min-max stretching!):
  - albedo (3 ch): stored in sRGB [0, 1] (matching RTXNTC Reference sRGB & BC1/BC7 UNORM_SRGB),
    while spatial downsampling is ALWAYS performed in Linear light via exact IEC 61966-2-1
    sRGB -> Linear -> box/area average -> Linear -> sRGB.
  - normal (3 ch): unified OpenGL tangent-space NormalGL (+X right, +Y up, +Z out).
    NormalDX inputs flip Y (n_y -> -n_y). Before & after spatial box averaging in [-1, 1]^3,
    every pixel normal vector is explicitly normalized to unit length ||n|| = 1 and encoded
    back to [0, 1]^3 as (n + 1) / 2.
  - scalar PBR maps (roughness, metalness, ao, height; 1 ch each): Linear [0, 1] (16-bit PNGs
    are divided by 65535.0 before box averaging; 8-bit images by 255.0). Missing properties
    are omitted rather than fabricated.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from .synthetic import pixel_grid

_REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_PBR_ROOT = _REPO_ROOT / "datasets" / "pbr_exp003"


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055)


def _box_downsample(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Exact area box average when raw dimensions are integer multiples of target."""
    h, w, c = arr.shape
    if h == target_h and w == target_w:
        return arr.astype(np.float64, copy=False)
    if h % target_h == 0 and w % target_w == 0:
        fy, fx = h // target_h, w // target_w
        return arr.reshape(target_h, fy, target_w, fx, c).mean(axis=(1, 3))
    raise ValueError(f"Expected integer downsample factor from ({h},{w}) to ({target_h},{target_w})")


def _normalize_vectors(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    safe = np.where(norm > 1e-8, v / np.maximum(norm, 1e-8), np.array([0.0, 0.0, 1.0], dtype=v.dtype))
    return safe


@dataclass
class MapSpec:
    name: str          # albedo | normal | roughness | metalness | ao | height | ctrl_0..3
    semantic: str
    start_ch: int
    num_ch: int
    color_space: str   # sRGB | Linear
    raw_file: Optional[str] = None
    raw_encoding: str = "Linear"
    raw_dtype: str = "uint8"
    raw_size: Tuple[int, int] = (0, 0)
    raw_min: float = 0.0
    raw_max: float = 1.0
    processed_min: float = 0.0
    processed_max: float = 1.0

    @property
    def end_ch(self) -> int:
        return self.start_ch + self.num_ch


@dataclass
class MaterialSet:
    name: str
    category: str
    source: str
    asset_id: str
    license: str
    source_url: str
    tensor: np.ndarray              # [H, W, C] float32 in [0, 1]
    maps: List[MapSpec]
    channel_names: List[str]
    is_synthetic_control: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def height(self) -> int:
        return int(self.tensor.shape[0])

    @property
    def width(self) -> int:
        return int(self.tensor.shape[1])

    @property
    def num_channels(self) -> int:
        return int(self.tensor.shape[2])

    @property
    def num_pixels(self) -> int:
        return int(self.height * self.width)

    def coords(self) -> torch.Tensor:
        """Pixel-center normalized coordinates in [-1, 1]^2, row-major [H*W, 2]."""
        u, v = pixel_grid(self.height, self.width)
        xy = np.stack([2.0 * u - 1.0, 2.0 * v - 1.0], axis=-1).reshape(-1, 2)
        return torch.from_numpy(xy.astype(np.float32))

    def values(self) -> torch.Tensor:
        return torch.from_numpy(self.tensor.reshape(-1, self.num_channels).astype(np.float32))

    def reshape(self, flat: torch.Tensor | np.ndarray) -> np.ndarray:
        if isinstance(flat, torch.Tensor):
            arr = flat.detach().cpu().numpy()
        else:
            arr = np.asarray(flat)
        return arr.reshape(self.height, self.width, self.num_channels).astype(np.float32)

    def get_map(self, name: str) -> Optional[np.ndarray]:
        for m in self.maps:
            if m.name == name:
                return self.tensor[..., m.start_ch : m.end_ch]
        return None

    def has_map(self, name: str) -> bool:
        return any(m.name == name for m in self.maps)

    def map_by_name(self, name: str) -> MapSpec:
        for m in self.maps:
            if m.name == name:
                return m
        raise KeyError(f"MaterialSet {self.name!r} has no map named {name!r}")

    def map_slices(self) -> List[Tuple[str, int, int]]:
        return [(m.name, m.start_ch, m.end_ch) for m in self.maps]


# --------------------------------------------------------------------------------------
# Curated Real CC0 PBR Materials (>= 8 materials covering all 8 required classes)
# --------------------------------------------------------------------------------------

PBR_MATERIAL_SPECS: Dict[str, Dict[str, Any]] = {
    "wood_098": {
        "category": "wood",
        "category_zh": "木材",
        "source": "ambientCG",
        "asset_id": "Wood098",
        "license": "CC0 1.0 Public Domain",
        "source_url": "https://ambientcg.com/view?id=Wood098",
        "raw_subdir": "wood_098",
        "files": {
            "albedo": ("Wood098_1K-PNG_Color.png", "sRGB"),
            "normal": ("Wood098_1K-PNG_NormalGL.png", "NormalGL"),
            "roughness": ("Wood098_1K-PNG_Roughness.png", "Linear"),
            "height": ("Wood098_1K-PNG_Displacement.png", "Linear16"),
        },
    },
    "stone_paving070": {
        "category": "stone",
        "category_zh": "石材",
        "source": "ambientCG (via RTXNTC assets)",
        "asset_id": "PavingStones070",
        "license": "CC0 1.0 Public Domain",
        "source_url": "https://ambientcg.com/view?id=PavingStones070",
        "raw_subdir": "stone_paving070",
        "files": {
            "albedo": ("Color.jpg", "sRGB"),
            "normal": ("NormalDX.jpg", "NormalDX"),
            "roughness": ("Roughness.jpg", "Linear"),
            "ao": ("AmbientOcclusion.jpg", "Linear"),
            "height": ("Displacement.jpg", "Linear"),
        },
    },
    "brick_092": {
        "category": "brick",
        "category_zh": "砖墙",
        "source": "ambientCG",
        "asset_id": "Bricks092",
        "license": "CC0 1.0 Public Domain",
        "source_url": "https://ambientcg.com/view?id=Bricks092",
        "raw_subdir": "brick_092",
        "files": {
            "albedo": ("Bricks092_1K-PNG_Color.png", "sRGB"),
            "normal": ("Bricks092_1K-PNG_NormalGL.png", "NormalGL"),
            "roughness": ("Bricks092_1K-PNG_Roughness.png", "Linear"),
            "ao": ("Bricks092_1K-PNG_AmbientOcclusion.png", "Linear"),
            "height": ("Bricks092_1K-PNG_Displacement.png", "Linear16"),
        },
    },
    "metal_plates013": {
        "category": "metal",
        "category_zh": "金属",
        "source": "ambientCG (via RTXNTC assets)",
        "asset_id": "MetalPlates013",
        "license": "CC0 1.0 Public Domain",
        "source_url": "https://ambientcg.com/view?id=MetalPlates013",
        "raw_subdir": "metal_plates013",
        "files": {
            "albedo": ("Color.jpg", "sRGB"),
            "normal": ("NormalDX.jpg", "NormalDX"),
            "roughness": ("Roughness.jpg", "Linear"),
            "metalness": ("Metalness.jpg", "Linear"),
            "ao": ("AmbientOcclusion.jpg", "Linear"),
            "height": ("Displacement.jpg", "Linear"),
        },
    },
    "fabric_084": {
        "category": "fabric",
        "category_zh": "布料",
        "source": "ambientCG",
        "asset_id": "Fabric084",
        "license": "CC0 1.0 Public Domain",
        "source_url": "https://ambientcg.com/view?id=Fabric084",
        "raw_subdir": "fabric_084",
        "files": {
            "albedo": ("Fabric084_1K-PNG_Color.png", "sRGB"),
            "normal": ("Fabric084_1K-PNG_NormalGL.png", "NormalGL"),
            "roughness": ("Fabric084_1K-PNG_Roughness.png", "Linear"),
            "ao": ("Fabric084_1K-PNG_AmbientOcclusion.png", "Linear"),
            "height": ("Fabric084_1K-PNG_Displacement.png", "Linear16"),
        },
    },
    "leather_037": {
        "category": "leather",
        "category_zh": "皮革",
        "source": "ambientCG",
        "asset_id": "Leather037",
        "license": "CC0 1.0 Public Domain",
        "source_url": "https://ambientcg.com/view?id=Leather037",
        "raw_subdir": "leather_037",
        "files": {
            "albedo": ("Leather037_1K-PNG_Color.png", "sRGB"),
            "normal": ("Leather037_1K-PNG_NormalGL.png", "NormalGL"),
            "roughness": ("Leather037_1K-PNG_Roughness.png", "Linear"),
            "height": ("Leather037_1K-PNG_Displacement.png", "Linear16"),
        },
    },
    "ground_068": {
        "category": "ground",
        "category_zh": "地面",
        "source": "ambientCG (via FNTC assets)",
        "asset_id": "Ground068",
        "license": "CC0 1.0 Public Domain",
        "source_url": "https://ambientcg.com/view?id=Ground068",
        "raw_subdir": "ground_068",
        "files": {
            "albedo": ("Ground068_2K-JPG_Color.jpg", "sRGB"),
            "normal": ("Ground068_2K-JPG_NormalGL.jpg", "NormalGL"),
            "roughness": ("Ground068_2K-JPG_Roughness.jpg", "Linear"),
            "ao": ("Ground068_2K-JPG_AmbientOcclusion.jpg", "Linear"),
            "height": ("Ground068_2K-JPG_Displacement.jpg", "Linear"),
        },
    },
    "composite_rusty_metal": {
        "category": "composite",
        "category_zh": "复杂复合材质（锈蚀涂漆金属）",
        "source": "Poly Haven",
        "asset_id": "rusty_painted_metal",
        "license": "CC0 1.0 Public Domain",
        "source_url": "https://polyhaven.com/a/rusty_painted_metal",
        "raw_subdir": "composite_rusty_metal",
        "files": {
            "albedo": ("Diffuse.png", "sRGB"),
            "normal": ("NormalGL.png", "NormalGL"),
            "roughness": ("Roughness.png", "Linear16"),
            "ao": ("AO.png", "Linear16"),
            "height": ("Displacement.png", "Linear16"),
        },
    },
    "composite_planks037a": {
        "category": "composite",
        "category_zh": "复杂复合材质（木板镶金属铆钉）",
        "source": "ambientCG",
        "asset_id": "Planks037A",
        "license": "CC0 1.0 Public Domain",
        "source_url": "https://ambientcg.com/view?id=Planks037A",
        "raw_subdir": "composite_planks037a",
        "files": {
            "albedo": ("Planks037A_1K-PNG_Color.png", "sRGB"),
            "normal": ("Planks037A_1K-PNG_NormalGL.png", "NormalGL"),
            "roughness": ("Planks037A_1K-PNG_Roughness.png", "Linear"),
            "metalness": ("Planks037A_1K-PNG_Metalness.png", "Linear"),
            "ao": ("Planks037A_1K-PNG_AmbientOcclusion.png", "Linear"),
            "height": ("Planks037A_1K-PNG_Displacement.png", "Linear16"),
        },
    },
}

REAL_MATERIAL_NAMES = list(PBR_MATERIAL_SPECS.keys())


def _read_raw_map(path: Path, map_name: str, encoding: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Read raw texture preserving native bit depth & semantic encoding."""
    with Image.open(path) as im:
        raw_mode = im.mode
        w, h = im.size
        if map_name in ("albedo", "normal"):
            rgb = im.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float64) / 255.0
            raw_dtype = "uint8"
        else:
            raw_arr = np.asarray(im)
            if raw_arr.dtype == np.uint16 or "16" in raw_mode:
                arr = raw_arr.astype(np.float64) / 65535.0
                raw_dtype = "uint16"
            else:
                if raw_arr.ndim == 3:
                    arr = np.asarray(im.convert("L"), dtype=np.float64) / 255.0
                else:
                    arr = raw_arr.astype(np.float64) / 255.0
                raw_dtype = "uint8"
            arr = arr[..., None]
    meta = {
        "raw_mode": raw_mode,
        "raw_dtype": raw_dtype,
        "raw_size": (int(w), int(h)),
        "raw_min": float(arr.min()),
        "raw_max": float(arr.max()),
    }
    if encoding == "NormalDX":
        n = arr * 2.0 - 1.0
        n[..., 1] = -n[..., 1]
        n = _normalize_vectors(n)
        arr = (n + 1.0) * 0.5
    elif encoding == "NormalGL":
        n = arr * 2.0 - 1.0
        n = _normalize_vectors(n)
        arr = (n + 1.0) * 0.5
    return arr, meta


def process_raw_material(
    name: str,
    target_size: int,
    pbr_root: Path = DEFAULT_PBR_ROOT,
) -> MaterialSet:
    """Process one raw PBR material into unified [H, W, C] float32 tensor."""
    spec = PBR_MATERIAL_SPECS[name]
    raw_dir = pbr_root / "raw" / spec["raw_subdir"]
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw material directory missing: {raw_dir}")

    map_arrays: List[np.ndarray] = []
    map_specs: List[MapSpec] = []
    channel_names: List[str] = []
    ch_cursor = 0
    normal_norm_stats: Dict[str, float] = {}

    order = ["albedo", "normal", "roughness", "metalness", "ao", "height"]
    for map_name in order:
        if map_name not in spec["files"]:
            continue
        fname, encoding = spec["files"][map_name]
        fpath = raw_dir / fname
        arr, rmeta = _read_raw_map(fpath, map_name, encoding)

        if map_name == "albedo":
            lin = srgb_to_linear(arr)
            down_lin = _box_downsample(lin, target_size, target_size)
            proc = np.clip(linear_to_srgb(down_lin), 0.0, 1.0).astype(np.float32)
            cs = "sRGB"
            sem = "Base Color / Albedo (RGB, sRGB)"
            cnames = ["albedo_r", "albedo_g", "albedo_b"]
        elif map_name == "normal":
            n_hi = arr * 2.0 - 1.0
            n_down = _box_downsample(n_hi, target_size, target_size)
            pre_norm = np.linalg.norm(n_down, axis=-1)
            n_unit = _normalize_vectors(n_down)
            post_norm = np.linalg.norm(n_unit, axis=-1)
            normal_norm_stats = {
                "pre_renorm_min_len": float(pre_norm.min()),
                "pre_renorm_mean_len": float(pre_norm.mean()),
                "post_renorm_max_dev": float(np.abs(post_norm - 1.0).max()),
            }
            proc = np.clip((n_unit + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
            cs = "Linear"
            sem = "Tangent NormalGL (RGB -> [-1,1]^3)"
            cnames = ["normal_x", "normal_y", "normal_z"]
        else:
            down = _box_downsample(arr, target_size, target_size)
            proc = np.clip(down, 0.0, 1.0).astype(np.float32)
            cs = "Linear"
            sem_map = {
                "roughness": "Roughness (Linear)",
                "metalness": "Metallic (Linear)",
                "ao": "Ambient Occlusion (Linear)",
                "height": "Displacement / Height (Linear)",
            }
            sem = sem_map[map_name]
            cnames = [map_name]

        num_ch = proc.shape[2]
        map_arrays.append(proc)
        map_specs.append(
            MapSpec(
                name=map_name,
                semantic=sem,
                start_ch=ch_cursor,
                num_ch=num_ch,
                color_space=cs,
                raw_file=(fpath.relative_to(_REPO_ROOT) if fpath.is_relative_to(_REPO_ROOT) else fpath).as_posix(),
                raw_encoding=encoding,
                raw_dtype=rmeta["raw_dtype"],
                raw_size=rmeta["raw_size"],
                raw_min=rmeta["raw_min"],
                raw_max=rmeta["raw_max"],
                processed_min=float(proc.min()),
                processed_max=float(proc.max()),
            )
        )
        channel_names.extend(cnames)
        ch_cursor += num_ch

    tensor = np.concatenate(map_arrays, axis=-1).astype(np.float32)
    return MaterialSet(
        name=name,
        category=spec["category"],
        source=spec["source"],
        asset_id=spec["asset_id"],
        license=spec["license"],
        source_url=spec["source_url"],
        tensor=tensor,
        maps=map_specs,
        channel_names=channel_names,
        is_synthetic_control=False,
        meta={"normal_norm_stats": normal_norm_stats, "category_zh": spec["category_zh"]},
    )


def prepare_pbr_dataset(
    sizes: Tuple[int, ...] = (256, 512),
    pbr_root: Path = DEFAULT_PBR_ROOT,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Generate and persist processed 256^2 / 512^2 tensors, metadata, and previews."""
    manifest_rows: List[Dict[str, Any]] = []
    for sz in sizes:
        proc_dir = pbr_root / f"processed_{sz}"
        proc_dir.mkdir(parents=True, exist_ok=True)
        for name in REAL_MATERIAL_NAMES:
            mdir = proc_dir / name
            mdir.mkdir(parents=True, exist_ok=True)
            tpath = mdir / "tensor.npy"
            jpath = mdir / "meta.json"
            if overwrite or not (tpath.exists() and jpath.exists()):
                mat = process_raw_material(name, sz, pbr_root=pbr_root)
                np.save(tpath, mat.tensor)
                meta_doc = {
                    "name": mat.name,
                    "category": mat.category,
                    "category_zh": mat.meta.get("category_zh", mat.category),
                    "source": mat.source,
                    "asset_id": mat.asset_id,
                    "license": mat.license,
                    "source_url": mat.source_url,
                    "shape": list(mat.tensor.shape),
                    "channel_names": mat.channel_names,
                    "maps": [asdict(m) for m in mat.maps],
                    "normal_norm_stats": mat.meta.get("normal_norm_stats", {}),
                }
                jpath.write_text(json.dumps(meta_doc, indent=2, ensure_ascii=False), encoding="utf-8")
            else:
                meta_doc = json.loads(jpath.read_text(encoding="utf-8"))
            if sz == sizes[0]:
                manifest_rows.append(meta_doc)
    return {"sizes": list(sizes), "materials": manifest_rows}


# --------------------------------------------------------------------------------------
# Synthetic Multi-Channel Control Groups (for EXP-003-B controlled correlation tests)
# --------------------------------------------------------------------------------------

def _multi_scale_field(height: int, width: int, seed: int, uniformize: bool = True) -> np.ndarray:
    """Smooth + structured multi-scale 2D field in [0, 1] with stationary spatial texture."""
    u, v = pixel_grid(height, width)
    rng = np.random.default_rng(seed)
    f = np.zeros_like(u, dtype=np.float64)
    for k, amp in [(2, 0.38), (5, 0.24), (11, 0.16), (23, 0.10), (41, 0.06)]:
        th = rng.uniform(0.0, 2.0 * np.pi)
        ang = rng.uniform(0.0, np.pi)
        fx = k * math.cos(ang)
        fy = k * math.sin(ang)
        f += amp * np.sin(2.0 * np.pi * (fx * u + fy * v) + th)
    if uniformize:
        flat = f.ravel()
        ranks = np.empty_like(flat)
        ranks[np.argsort(flat, kind="mergesort")] = (np.arange(flat.size) + 0.5) / flat.size
        return ranks.reshape(height, width)
    lo, hi = float(f.min()), float(f.max())
    return np.clip((f - lo) / max(hi - lo, 1e-8), 0.0, 1.0)


def make_synthetic_control(name: str, height: int = 256, width: int = 256, seed: int = 0) -> MaterialSet:
    """Create one of 3 controlled multi-channel material-like tensors [H, W, 6]:

      - ctrl_high_corr:     all maps affine/monotone functions of one latent field s(u,v)
      - ctrl_nonlinear_rel: maps 1-3 are orthogonal cosine harmonics cos(2*pi*k*s0), k=1,2,3
                            of the uniformized field s0 (all cross-map Pearson r ~= 0, high MI)
      - ctrl_indep_matched: maps 1-3 share exact 1D marginal histogram statistics
                            as ctrl_high_corr but are spatially independent (different seeds)
    """
    s0 = _multi_scale_field(height, width, seed, uniformize=True)
    # 3-channel base map (linear/monotone in s0)
    base_r = np.clip(0.15 + 0.70 * s0, 0.0, 1.0)
    base_g = np.clip(0.20 + 0.60 * s0, 0.0, 1.0)
    base_b = np.clip(0.85 - 0.65 * s0, 0.0, 1.0)
    base = np.stack([base_r, base_g, base_b], axis=-1)

    if name == "ctrl_high_corr":
        a1 = np.clip(0.10 + 0.80 * s0, 0.0, 1.0)
        a2 = np.clip(0.90 - 0.80 * s0, 0.0, 1.0)
        a3 = np.clip(0.15 + 0.70 * s0, 0.0, 1.0)
        desc = "Synthetic control: high linear & spatial correlation (r > 0.95)"
    elif name == "ctrl_nonlinear_rel":
        # Orthogonal harmonic functions of s0 ~ U[0,1]: exact zero cross-map Pearson r, high MI!
        a1 = np.clip(0.5 + 0.45 * np.cos(2.0 * np.pi * 1.0 * s0), 0.0, 1.0)
        a2 = np.clip(0.5 + 0.45 * np.cos(2.0 * np.pi * 2.0 * s0), 0.0, 1.0)
        a3 = np.clip(0.5 + 0.45 * np.cos(2.0 * np.pi * 3.0 * s0), 0.0, 1.0)
        desc = "Synthetic control: strong nonlinear dependence, near-zero cross-map Pearson correlation"
    elif name == "ctrl_indep_matched":
        # Independent spatial realizations sorted to match exact marginal distributions of ctrl_high_corr
        ref = make_synthetic_control("ctrl_high_corr", height, width, seed)
        ref_t = ref.tensor
        s_ind1 = _multi_scale_field(height, width, seed + 101)
        s_ind2 = _multi_scale_field(height, width, seed + 202)
        s_ind3 = _multi_scale_field(height, width, seed + 303)

        def match_marginal(src: np.ndarray, target_flat: np.ndarray) -> np.ndarray:
            order = np.argsort(src.ravel())
            t_sorted = np.sort(target_flat.astype(np.float64))
            out = np.empty_like(t_sorted)
            out[order] = t_sorted
            return out.reshape(src.shape)

        a1 = match_marginal(s_ind1, ref_t[..., 3].ravel())
        a2 = match_marginal(s_ind2, ref_t[..., 4].ravel())
        a3 = match_marginal(s_ind3, ref_t[..., 5].ravel())
        desc = "Synthetic control: matched marginal distributions, spatially independent"
    else:
        raise KeyError(f"Unknown synthetic control: {name!r}")

    tensor = np.concatenate([base, a1[..., None], a2[..., None], a3[..., None]], axis=-1).astype(np.float32)
    maps = [
        MapSpec("albedo", "Control Base RGB", 0, 3, "Linear"),
        MapSpec("attr_1", "Control Scalar 1", 3, 1, "Linear"),
        MapSpec("attr_2", "Control Scalar 2", 4, 1, "Linear"),
        MapSpec("attr_3", "Control Scalar 3", 5, 1, "Linear"),
    ]
    return MaterialSet(
        name=name,
        category="synthetic_control",
        source="NTC-Lab Procedural Control",
        asset_id=name,
        license="MIT (synthetic)",
        source_url="internal",
        tensor=tensor,
        maps=maps,
        channel_names=["albedo_r", "albedo_g", "albedo_b", "attr_1", "attr_2", "attr_3"],
        is_synthetic_control=True,
        meta={"description": desc, "seed": seed},
    )


SYNTHETIC_CONTROL_NAMES = ["ctrl_high_corr", "ctrl_nonlinear_rel", "ctrl_indep_matched"]


def load_pbr_material(
    name: str,
    size: int = 256,
    seed: int = 0,
    pbr_root: Path = DEFAULT_PBR_ROOT,
) -> MaterialSet:
    """Load a processed real PBR material or synthetic multi-channel control."""
    if name in SYNTHETIC_CONTROL_NAMES:
        return make_synthetic_control(name, height=size, width=size, seed=seed)
    if name not in PBR_MATERIAL_SPECS:
        raise KeyError(f"Unknown PBR material {name!r}; real={REAL_MATERIAL_NAMES}, ctrl={SYNTHETIC_CONTROL_NAMES}")
    proc_dir = pbr_root / f"processed_{size}" / name
    tpath = proc_dir / "tensor.npy"
    jpath = proc_dir / "meta.json"
    if not (tpath.exists() and jpath.exists()):
        mat = process_raw_material(name, size, pbr_root=pbr_root)
        return mat
    tensor = np.load(tpath).astype(np.float32)
    meta_doc = json.loads(jpath.read_text(encoding="utf-8"))
    maps = [MapSpec(**m) for m in meta_doc["maps"]]
    return MaterialSet(
        name=meta_doc["name"],
        category=meta_doc["category"],
        source=meta_doc["source"],
        asset_id=meta_doc["asset_id"],
        license=meta_doc["license"],
        source_url=meta_doc["source_url"],
        tensor=tensor,
        maps=maps,
        channel_names=meta_doc["channel_names"],
        is_synthetic_control=False,
        meta={
            "normal_norm_stats": meta_doc.get("normal_norm_stats", {}),
            "category_zh": meta_doc.get("category_zh", meta_doc["category"]),
        },
    )
