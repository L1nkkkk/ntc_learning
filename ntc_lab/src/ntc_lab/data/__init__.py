"""Synthetic signal generation, real material textures and coordinate/value fields."""

from .dataset import Field, load_field
from .pbr import (
    DEFAULT_PBR_ROOT,
    PBR_MATERIAL_SPECS,
    REAL_MATERIAL_NAMES,
    SYNTHETIC_CONTROL_NAMES,
    MapSpec,
    MaterialSet,
    linear_to_srgb,
    load_pbr_material,
    prepare_pbr_dataset,
    srgb_to_linear,
)
from .synthetic import SIGNAL_DESCRIPTIONS, SIGNALS, make_signal, pixel_grid
from .structures import TEXTURE_DESCRIPTIONS, TEXTURES, load_texture

__all__ = [
    "Field",
    "load_field",
    "DEFAULT_PBR_ROOT",
    "PBR_MATERIAL_SPECS",
    "REAL_MATERIAL_NAMES",
    "SYNTHETIC_CONTROL_NAMES",
    "MapSpec",
    "MaterialSet",
    "linear_to_srgb",
    "load_pbr_material",
    "prepare_pbr_dataset",
    "srgb_to_linear",
    "SIGNALS",
    "SIGNAL_DESCRIPTIONS",
    "make_signal",
    "pixel_grid",
    "TEXTURES",
    "TEXTURE_DESCRIPTIONS",
    "load_texture",
]
