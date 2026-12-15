"""Official ARM astcenc (v5.3.0) wrapper, ASTC container parser, and PBR ASTC baselines.

Key scientific invariants enforced here:
  1. Latent feature textures MUST be encoded as linear numeric 4-channel data (`-cl` / `-dl`),
     NEVER sRGB (`-cs` / `-ds`) and NEVER `-normal` (which swizzles Z away for XY normal maps).
  2. Strict `.astc` container verification: parses the 16-byte ARM ASTC header
     (magic `0x13 0xAB 0xA1 0x5C`, block dims, 24-bit width/height/depth) and verifies
     exact payload length `ceil(W / bx) * ceil(H / by) * 16`.
  3. Conventional PBR ASTC baselines (`astc_4x4`, `astc_6x6`, `astc_8x8` in `packed` and `per_map`
     layouts) are included so FNTC Quality/Performance can be compared directly on RD curves.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from ..data.pbr import MaterialSet
from ..pbr_metrics import evaluate_pbr_reconstruction

ASTC_MAGIC = b"\x13\xab\xa1\x5c"
ASTC_HEADER_BYTES = 16
ASTC_BLOCK_BYTES = 16


def astcenc_timeout() -> Optional[float]:
    """Optional limit for a single external process, in seconds."""
    value = os.environ.get("NTC_ASTCENC_TIMEOUT")
    return float(value) if value else None

SUPPORTED_ASTC_BLOCKS = {
    (4, 4),
    (5, 4),
    (5, 5),
    (6, 5),
    (6, 6),
    (8, 5),
    (8, 6),
    (8, 8),
    (10, 5),
    (10, 6),
    (10, 8),
    (10, 10),
    (12, 10),
    (12, 12),
}

_PREFERRED_EXE_NAMES = (
    "astcenc-avx2.exe",
    "astcenc-sse4.1.exe",
    "astcenc-sse2.exe",
    "astcenc.exe",
    "astcenc",
    "astcenc-avx2",
    "astcenc-sse4.1",
    "astcenc-sse2",
)


def normalize_astc_block(block: str) -> str:
    m = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", str(block))
    if not m:
        raise ValueError(f"Invalid ASTC block spec: {block!r}")
    bx, by = int(m.group(1)), int(m.group(2))
    if (bx, by) not in SUPPORTED_ASTC_BLOCKS:
        raise ValueError(f"Unsupported 2D ASTC block {(bx, by)}; supported: {sorted(SUPPORTED_ASTC_BLOCKS)}")
    return f"{bx}x{by}"


def parse_astc_block(block: str) -> Tuple[int, int]:
    norm = normalize_astc_block(block)
    bx, by = norm.split("x")
    return int(bx), int(by)


def expected_astc_payload_bytes(width: int, height: int, block: str) -> int:
    bx, by = parse_astc_block(block)
    return math.ceil(int(width) / bx) * math.ceil(int(height) / by) * ASTC_BLOCK_BYTES


@dataclass(frozen=True)
class ASTCHeader:
    block_x: int
    block_y: int
    block_z: int
    width: int
    height: int
    depth: int
    payload_bytes: int
    file_bytes: int

    @property
    def block(self) -> str:
        return f"{self.block_x}x{self.block_y}"


def parse_astc_header(data: bytes) -> ASTCHeader:
    if len(data) < ASTC_HEADER_BYTES:
        raise ValueError(f"ASTC stream too short ({len(data)} B < 16 B)")
    if data[:4] != ASTC_MAGIC:
        raise ValueError(f"Invalid ASTC magic bytes: {data[:4].hex()}")
    bx, by, bz = data[4], data[5], data[6]
    width = int.from_bytes(data[7:10], "little")
    height = int.from_bytes(data[10:13], "little")
    depth = int.from_bytes(data[13:16], "little")
    if bz != 1 or depth != 1:
        raise ValueError(f"Expected 2D ASTC texture (bz=1, depth=1), got ({bz}, {depth})")
    expected_payload = math.ceil(width / bx) * math.ceil(height / by) * ASTC_BLOCK_BYTES
    actual_payload = len(data) - ASTC_HEADER_BYTES
    if actual_payload != expected_payload:
        raise ValueError(
            f"ASTC payload length mismatch for {width}x{height} block {bx}x{by}: "
            f"got {actual_payload} B, expected {expected_payload} B"
        )
    return ASTCHeader(
        block_x=bx,
        block_y=by,
        block_z=bz,
        width=width,
        height=height,
        depth=depth,
        payload_bytes=actual_payload,
        file_bytes=len(data),
    )


def find_astcenc_executable(explicit_path: Optional[str | Path] = None) -> Path:
    """Locate the official ARM astcenc binary without downloading implicitly during tests."""
    candidates: List[Path] = []
    if explicit_path is not None and str(explicit_path).strip():
        candidates.append(Path(explicit_path))
    env_p = os.environ.get("NTC_ASTCENC_PATH", "").strip()
    if env_p:
        candidates.append(Path(env_p))
    # Repo root relative to ntc_lab/src/ntc_lab/codecs/astc_codec.py
    repo_root = Path(__file__).resolve().parents[4]
    candidates.append(repo_root / "tools" / "astcenc")

    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
        if cand.is_dir():
            lower_map = {n.lower(): n for n in _PREFERRED_EXE_NAMES}
            matches: List[Path] = []
            for root, _, files in os.walk(cand):
                for fname in files:
                    fl = fname.lower()
                    fp = Path(root) / fname
                    if fl in lower_map:
                        matches.append(fp)
                    elif fl.startswith("astcenc") and (os.name != "nt" or fl.endswith(".exe")):
                        matches.append(fp)
            if matches:
                # Prefer explicit priority order
                order = {n.lower(): i for i, n in enumerate(_PREFERRED_EXE_NAMES)}
                matches.sort(key=lambda p: (order.get(p.name.lower(), 999), str(p)))
                return matches[0].resolve()

    for name in _PREFERRED_EXE_NAMES:
        found = shutil.which(name)
        if found:
            return Path(found).resolve()

    raise FileNotFoundError(
        "ARM astcenc executable not found. Checked explicit path, NTC_ASTCENC_PATH, "
        f"{repo_root / 'tools' / 'astcenc'}, and PATH."
    )


class OfficialASTCCodec:
    """Wrapper around ARM astcenc executable for real `.astc` compression & decompression."""

    def __init__(
        self,
        block: str = "6x6",
        quality: str = "medium",
        astcenc_path: Optional[str | Path] = None,
    ) -> None:
        self.block = normalize_astc_block(block)
        self.quality = str(quality).strip().lower()
        if self.quality not in ("fastest", "fast", "medium", "thorough", "exhaustive"):
            raise ValueError(f"Unsupported astcenc quality preset: {quality!r}")
        self.executable = find_astcenc_executable(astcenc_path)

    def version_string(self) -> str:
        res = subprocess.run([str(self.executable), "-version"], check=True, capture_output=True,
                             text=True, timeout=astcenc_timeout())
        return res.stdout.strip()

    def encode_rgba_to_bytes(
        self,
        rgba_u8: np.ndarray,
        *,
        color_profile: str = "linear",
    ) -> bytes:
        """Encode uint8 [H, W, 4] image to raw `.astc` file bytes (`header + payload`)."""
        arr = np.asarray(rgba_u8)
        if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 4:
            raise ValueError(f"Expected uint8 HxWx4 array, got shape={arr.shape}, dtype={arr.dtype}")
        cflag = {"linear": "-cl", "srgb": "-cs", "normal": "-normal"}.get(color_profile)
        if cflag is None:
            raise ValueError(f"Unsupported color_profile={color_profile!r}; use 'linear', 'srgb', or 'normal'")

        with tempfile.TemporaryDirectory(prefix="ntc_astc_") as tmp:
            src = Path(tmp) / "input.png"
            dst = Path(tmp) / "output.astc"
            Image.fromarray(arr, mode="RGBA").save(src)
            cmd = [str(self.executable), cflag, str(src), str(dst), self.block, f"-{self.quality}"]
            if color_profile == "normal":
                # -normal in astcenc expects -cl input or standalone -normal; v5.3 accepts -cl ... -normal
                cmd = [str(self.executable), "-cl", str(src), str(dst), self.block, f"-{self.quality}", "-normal"]
            subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                timeout=astcenc_timeout(),
            )
            data = dst.read_bytes()
        parse_astc_header(data)
        return data

    def encode_rgba_to_file(
        self,
        rgba_u8: np.ndarray,
        out_path: str | Path,
        *,
        color_profile: str = "linear",
    ) -> ASTCHeader:
        data = self.encode_rgba_to_bytes(rgba_u8, color_profile=color_profile)
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        return parse_astc_header(data)

    def decode_bytes_to_rgba(
        self,
        astc_bytes: bytes,
        *,
        color_profile: str = "linear",
    ) -> np.ndarray:
        """Decode raw `.astc` file bytes via `astcenc -dl/-ds` back to uint8 [H, W, 4]."""
        hdr = parse_astc_header(astc_bytes)
        dflag = {"linear": "-dl", "srgb": "-ds", "normal": "-dl"}.get(color_profile)
        if dflag is None:
            raise ValueError(f"Unsupported color_profile={color_profile!r}; use 'linear', 'srgb', or 'normal'")

        with tempfile.TemporaryDirectory(prefix="ntc_astc_") as tmp:
            src = Path(tmp) / "input.astc"
            dst = Path(tmp) / "decoded.png"
            src.write_bytes(astc_bytes)
            subprocess.run(
                [str(self.executable), dflag, str(src), str(dst)],
                check=True,
                capture_output=True,
                timeout=astcenc_timeout(),
            )
            with Image.open(dst) as im:
                rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8).copy()
        if rgba.shape[:2] != (hdr.height, hdr.width):
            raise RuntimeError(
                f"Decoded ASTC shape {rgba.shape[:2]} != header {(hdr.height, hdr.width)}"
            )
        return rgba

    def decode_file_to_rgba(
        self,
        astc_path: str | Path,
        *,
        color_profile: str = "linear",
    ) -> Tuple[np.ndarray, ASTCHeader]:
        data = Path(astc_path).read_bytes()
        hdr = parse_astc_header(data)
        return self.decode_bytes_to_rgba(data, color_profile=color_profile), hdr


def _encode_decode_astc_map(
    codec: OfficialASTCCodec,
    arr_01: np.ndarray,
    *,
    color_profile: str = "linear",
) -> Tuple[np.ndarray, ASTCHeader]:
    """Encode float [H, W, C] (1..4 ch) in [0, 1] as RGBA8 -> ASTC -> decoded float [H, W, C]."""
    h, w, c = arr_01.shape
    if not 1 <= c <= 4:
        raise ValueError(f"Expected 1..4 channels, got {c}")
    rgba = np.full((h, w, 4), 255, dtype=np.uint8)
    rgba[..., :c] = np.clip(np.rint(arr_01 * 255.0), 0, 255).astype(np.uint8)
    data = codec.encode_rgba_to_bytes(rgba, color_profile=color_profile)
    hdr = parse_astc_header(data)
    dec_u8 = codec.decode_bytes_to_rgba(data, color_profile=color_profile)
    dec_f = dec_u8[..., :c].astype(np.float32) / 255.0
    return dec_f, hdr


def run_astc_material_baseline(
    mat: MaterialSet,
    block: str = "6x6",
    *,
    layout: str = "packed",
    quality: str = "medium",
    astcenc_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Compress GT PBR maps directly using official ARM astcenc (`packed` or `per_map`).

    - `packed`: 1 RGBA ASTC for Albedo (`-cs`), 1 for Normal XYZ (`-cl`), and 1..k RGBA ASTC
      packing scalar maps (e.g., Roughness/AO/Height) 3-4 channels per texture (`-cl`).
      For standard 9-ch materials, `packed` needs exactly 3 ASTC textures.
    - `per_map`: each PBR map compressed independently (Albedo, Normal, plus 1 ASTC per scalar).
    """
    if layout not in ("packed", "per_map"):
        raise ValueError(f"Unknown ASTC baseline layout: {layout!r}")
    codec = OfficialASTCCodec(block=block, quality=quality, astcenc_path=astcenc_path)
    h, w, c = mat.tensor.shape
    n_pix = h * w
    recon = np.zeros_like(mat.tensor, dtype=np.float32)

    raw_payload_bytes = 0
    total_file_bytes = 0
    plan_parts: List[str] = []
    scalar_maps = [m for m in mat.maps if m.name not in ("albedo", "normal")]

    for m in mat.maps:
        sl = mat.tensor[..., m.start_ch : m.end_ch]
        if m.name == "albedo":
            dec, hdr = _encode_decode_astc_map(codec, sl, color_profile="srgb")
            recon[..., m.start_ch : m.end_ch] = dec
            raw_payload_bytes += hdr.payload_bytes
            total_file_bytes += hdr.file_bytes
            plan_parts.append(f"albedo:ASTC{codec.block}(srgb)")
        elif m.name == "normal":
            dec, hdr = _encode_decode_astc_map(codec, sl, color_profile="linear")
            n = dec.astype(np.float64) * 2.0 - 1.0
            n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
            recon[..., m.start_ch : m.end_ch] = np.clip((n + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
            raw_payload_bytes += hdr.payload_bytes
            total_file_bytes += hdr.file_bytes
            plan_parts.append(f"normal:ASTC{codec.block}(lin)")

    if layout == "packed":
        idx = 0
        while idx < len(scalar_maps):
            grp = scalar_maps[idx : idx + 4]
            packed = np.concatenate([mat.tensor[..., m.start_ch : m.end_ch] for m in grp], axis=-1)
            dec, hdr = _encode_decode_astc_map(codec, packed, color_profile="linear")
            for k, gm in enumerate(grp):
                recon[..., gm.start_ch : gm.end_ch] = dec[..., k : k + 1]
            raw_payload_bytes += hdr.payload_bytes
            total_file_bytes += hdr.file_bytes
            plan_parts.append(f"pack({','.join(g.name for g in grp)}):ASTC{codec.block}")
            idx += 4
    else:
        for sm in scalar_maps:
            sl = mat.tensor[..., sm.start_ch : sm.end_ch]
            dec, hdr = _encode_decode_astc_map(codec, sl, color_profile="linear")
            recon[..., sm.start_ch : sm.end_ch] = dec
            raw_payload_bytes += hdr.payload_bytes
            total_file_bytes += hdr.file_bytes
            plan_parts.append(f"{sm.name}:ASTC{codec.block}")

    metrics = evaluate_pbr_reconstruction(mat, recon)
    return {
        "codec": f"astc_{codec.block}_{layout}",
        "block": codec.block,
        "layout": layout,
        "quality": codec.quality,
        "raw_bytes": int(raw_payload_bytes),
        "total_bytes": int(total_file_bytes),
        "header_bytes": int(total_file_bytes - raw_payload_bytes),
        "bpp_raw": float(8.0 * raw_payload_bytes / n_pix),
        "bpp_total": float(8.0 * total_file_bytes / n_pix),
        "format_plan": " + ".join(plan_parts),
        "metrics": metrics,
        "recon": recon,
    }
