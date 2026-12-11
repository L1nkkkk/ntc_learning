"""Coordinate / value tensors for a single image."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .synthetic import make_signal


@dataclass
class Field:
    """One image expressed as a coordinate -> value field.

    image : [H, W] float32 in [0, 1]
    coords: [H*W, 2] float32 in [-1, 1]^2, row-major (y outer, x inner)
    values: [H*W, 1] float32 in [0, 1]
    """

    name: str
    image: np.ndarray

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    def coords(self) -> torch.Tensor:
        h, w = self.height, self.width
        v, u = np.meshgrid(
            (np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w, indexing="ij"
        )
        xy = np.stack([2.0 * u - 1.0, 2.0 * v - 1.0], axis=-1).reshape(-1, 2)
        return torch.from_numpy(xy.astype(np.float32))

    def values(self) -> torch.Tensor:
        return torch.from_numpy(self.image.reshape(-1, 1).astype(np.float32))

    def reshape(self, flat: torch.Tensor) -> np.ndarray:
        """[H*W] or [H*W, 1] tensor -> [H, W] numpy array."""
        return flat.detach().reshape(self.height, self.width).cpu().numpy()


def load_field(name: str, height: int = 256, width: int = 256, seed: int = 0) -> Field:
    """Load a field by name.

    * a registered synthetic signal (`smooth_lowfreq`, ...) is generated;
    * `image:<path>` loads a real image, converts it to grayscale and resizes it
      to (height, width) with bicubic interpolation;
    * `texture:<name>` loads one of the registered real material crops
      (see `ntc_lab.data.structures.TEXTURES`).
    """
    if name.startswith("image:"):
        return load_image_field(name[len("image:") :], height, width)
    if name.startswith("texture:"):
        from .structures import load_texture

        texture = name[len("texture:") :]
        return Field(name=texture, image=load_texture(texture, height, width))
    return Field(name=name, image=make_signal(name, height=height, width=width, seed=seed))


def load_image_field(path: str, height: int = 256, width: int = 256) -> Field:
    from PIL import Image

    img = Image.open(path).convert("L")
    if img.size != (width, height):
        img = img.resize((width, height), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return Field(name=Path(path).stem, image=arr)
