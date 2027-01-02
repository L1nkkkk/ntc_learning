"""Offline CPU unit tests for FBR-006 native Godot Vulkan shaders, UBO packing, and AF8 transforms."""

import numpy as np
import pytest

import common6 as c6
import native6 as n6


@pytest.mark.parametrize("arm", c6.ARMS)
def test_native6_shaders_all_modes_branchless_single_fetch(arm):
    for aniso in (False, True):
        sp = n6.shader(arm, aniso=aniso)
        assert f"weights[{n6.UBO[arm] // 16}]" in sp
        assert "if(" not in sp and "if (" not in sp
        if aniso:
            assert "filter_linear_mipmap_anisotropic" in sp
            assert sp.count("texture(atlas,p)") == 1
            assert "textureLod(atlas,p,l)" not in sp
        else:
            assert "filter_linear_mipmap, repeat_enable;" in sp
            assert sp.count("textureLod(atlas,p,l)") == 1
            assert "texture(atlas,p)" not in sp
    for far in (False, True):
        comp = n6.shader(arm, count=384, far=far, raw=False)
        raw = n6.shader(arm, count=384, far=far, raw=True)
        assert f"weights[{n6.UBO[arm] // 16}]" in comp
        if arm == "pure_res4":
            assert "dot(weights[21],z)" in comp and "dot(weights[26],z)" not in comp
        assert comp.count("textureLod(atlas,p,l)") == 1
        assert "n/max(length(n)" in comp
        assert "n/max(length(n)" not in raw


def test_aniso_direct_and_reference_shaders():
    for arm in (n6.DIRECT, n6.REF):
        sp = n6.shader(arm, aniso=True)
        assert "filter_linear_mipmap_anisotropic" in sp
        assert "texture(tex_c,p)" in sp and "texture(tex_n,p)" in sp and "texture(tex_m,p)" in sp
        assert "textureLod(" not in sp


@pytest.mark.parametrize("arm", c6.ARMS)
def test_native6_staging_matches_ubo_contract(arm, tmp_path):
    head = (np.arange(c6.head_size(arm), dtype=np.float32) / 31.0).astype("<f2")
    blob = bytes([64] * 16) * (c6.L.chain // 16) + head.tobytes()
    item = n6.staged(tmp_path / arm, "floor", arm, blob)
    ubo = (tmp_path / arm / "uniform.f32").read_bytes()
    assert len(ubo) == n6.UBO[arm]
    assert item["chains"][0]["mips"] == 11 and item["images"] == []
    # For pure, verify exact byte equality with native5.pack!
    if arm == "pure":
        w_f5 = np.column_stack([head[:36].reshape(9, 4), head[36:45]]).astype("<f2")
        blob_f5 = blob[: c6.L.chain] + w_f5.tobytes()
        assert ubo == n6.n5.pack(blob_f5, "pure")
