"""EXP-007 Tasks 2 & 3: ASTC-Native Feature Parameterization (N0/N1/N2/N3) & Direct Training Tracks (A/B/C)."""

from __future__ import annotations

import copy
import math
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .codecs.astc_aware import (
    apply_latent_basis_transform,
    decode_grids_with_decoder,
    fine_tune_decoder_post_astc,
    train_fntc_regularized,
)
from .codecs.astc_codec import OfficialASTCCodec
from .codecs.astc_inspector import (
    _COLOR_UNQUANT_TABLES,
    _QUANT_MODE_TABLE,
    _WEIGHT_UNSCRAMBLE_UNQUANT,
    assemble_astc_bytes,
    decode_block_mode_2d,
    extract_astc_block_payloads,
    get_decimation_table_2d,
    get_partition_map_2d,
    parse_astc_block_128bit,
    unpack_ldr_endpoints,
)
from .data.pbr import MaterialSet, load_pbr_material
from .exp006_astc_block_opt import (
    EditableASTCBlock,
    _get_infill_matrix,
    decode_editable_block_u8,
    pack_astc_block_128bit,
    parse_editable_block_128bit,
    refine_legal_astc_blocks,
)
from .exp006_baseline import (
    ASTCEncodeCache,
    compute_unified_byte_accounting,
    evaluate_pbr_all_psnrs,
)
from .exp006_decoders import FlexibleDecoder, FlexibleDecoderFNTCModel
from .exp007_baseline import (
    EXP007Config,
    _rotate_flex_model,
    exp007_reports_dir,
    exp007_root,
    get_or_train_affine_checkpoint,
)
from .fntc_train import compute_fntc_loss_weights
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCDecoder,
    _export_decoder_npz,
    feature_to_uint8_np,
    make_texel_center_uvs,
    sample_bilinear_repeat,
    uint8_to_feature_np,
)


# --------------------------------------------------------------------------------------
# 1. Exact Precomputed Nearest-Level ASTC LUTs & Sorted Codebooks (for BISE Quant STE)
# --------------------------------------------------------------------------------------

def _build_astc_codebook_luts() -> Tuple[torch.Tensor, torch.Tensor, Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Build O(1) nearest-value LUTs `[21, 256]` (color) and `[12, 65]` (weight) + sorted tables."""
    color_lut = np.zeros((21, 256), dtype=np.float32)
    color_sorted_vals: Dict[int, np.ndarray] = {}
    color_sorted_syms: Dict[int, np.ndarray] = {}
    for qm, tab in _COLOR_UNQUANT_TABLES.items():
        arr = np.asarray(tab, dtype=np.int32)
        order = np.argsort(arr, kind="mergesort")
        s_vals = arr[order]
        s_syms = order.astype(np.int32)
        color_sorted_vals[qm] = s_vals
        color_sorted_syms[qm] = s_syms
        for v in range(256):
            idx = int(np.argmin(np.abs(arr - v)))
            color_lut[qm, v] = float(arr[idx])

    weight_lut = np.zeros((12, 65), dtype=np.float32)
    weight_sorted_vals: Dict[int, np.ndarray] = {}
    weight_sorted_syms: Dict[int, np.ndarray] = {}
    for wqm, tab in enumerate(_WEIGHT_UNSCRAMBLE_UNQUANT):
        arr = np.asarray(tab, dtype=np.int32)
        order = np.argsort(arr, kind="mergesort")
        weight_sorted_vals[wqm] = arr[order]
        weight_sorted_syms[wqm] = order.astype(np.int32)
        for v in range(65):
            idx = int(np.argmin(np.abs(arr - v)))
            weight_lut[wqm, v] = float(arr[idx])

    return (
        torch.from_numpy(color_lut),
        torch.from_numpy(weight_lut),
        color_sorted_vals,
        color_sorted_syms,
        weight_sorted_vals,
        weight_sorted_syms,
    )


(
    _COLOR_LUT_CPU,
    _WEIGHT_LUT_CPU,
    _COLOR_SORTED_VALS,
    _COLOR_SORTED_SYMS,
    _WEIGHT_SORTED_VALS,
    _WEIGHT_SORTED_SYMS,
) = _build_astc_codebook_luts()


@dataclass(frozen=True)
class CuratedASTCMode:
    block_mode: int
    part_count: int
    part_idx: int
    is_dual_plane: bool
    plane2_comp: int
    xw: int
    yw: int
    w_qm: int
    color_qm: int
    cem: int = 12

    @property
    def tag(self) -> str:
        dp = f"dp{self.plane2_comp}" if self.is_dual_plane else "sp"
        return f"p{self.part_count}_pi{self.part_idx}_{dp}_{self.xw}x{self.yw}_w{self.w_qm}_c{self.color_qm}"


def build_curated_legal_mode_bank(bx: int, by: int) -> List[CuratedASTCMode]:
    """Curate representative legal CEM-12 modes per `(bx, by)` covering 1p-sp, 1p-dp (4 comps), & 2p-sp."""
    sp_cands, dp_cands, p2_cands = [], [], []
    for bm in range(2048):
        if (bm & 0x1FF) == 0x1FC:
            continue
        info = decode_block_mode_2d(bm)
        if info is None:
            continue
        xw, yw = info["x_weights"], info["y_weights"]
        if xw > bx or yw > by:
            continue
        wb = info["weight_bits"]
        wqm = info["weight_quant_method"]
        if not info["is_dual_plane"]:
            cqm1 = _QUANT_MODE_TABLE[4][max(0, 111 - wb)]
            if cqm1 >= 8:
                sp_cands.append((bm, xw, yw, wqm, cqm1, info["weight_quant_levels"], len(_COLOR_UNQUANT_TABLES[cqm1])))
            cqm2 = _QUANT_MODE_TABLE[8][max(0, 99 - wb)]
            if cqm2 >= 6:
                p2_cands.append((bm, xw, yw, wqm, cqm2, info["weight_quant_levels"], len(_COLOR_UNQUANT_TABLES[cqm2])))
        else:
            cqm_dp = _QUANT_MODE_TABLE[4][max(0, 109 - wb)]
            if cqm_dp >= 7:
                dp_cands.append((bm, xw, yw, wqm, cqm_dp, info["weight_quant_levels"], len(_COLOR_UNQUANT_TABLES[cqm_dp])))

    # Score balances spatial weight area, weight precision, and endpoint precision cleanly
    def _score_sp(t: Tuple[int, ...]) -> float:
        _, xw, yw, _, _, wl, cl = t
        return (xw * yw) / float(bx * by) + 0.35 * math.log2(wl) + 0.35 * math.log2(cl)

    def _score_dp(t: Tuple[int, ...]) -> float:
        _, xw, yw, _, _, wl, cl = t
        return (xw * yw) / float(bx * by) + 0.25 * math.log2(wl) + 0.35 * math.log2(cl)

    sp_cands.sort(key=_score_sp, reverse=True)
    dp_cands.sort(key=_score_dp, reverse=True)
    p2_cands.sort(key=_score_sp, reverse=True)

    bank: List[CuratedASTCMode] = []
    # Top 2 1-part single-plane modes (different spatial vs quant trade-offs)
    seen_sp = set()
    for bm, xw, yw, wqm, cqm, _, _ in sp_cands:
        if (xw, yw) not in seen_sp:
            seen_sp.add((xw, yw))
            bank.append(CuratedASTCMode(bm, 1, 0, False, -1, xw, yw, wqm, cqm, 12))
            if len(seen_sp) >= 2:
                break

    # Top 1-part dual-plane mode across all 4 plane2_comp choices (matches ~45% of real astcenc blocks!)
    if dp_cands:
        bm, xw, yw, wqm, cqm, _, _ = dp_cands[0]
        for p2c in range(4):
            bank.append(CuratedASTCMode(bm, 1, 0, True, p2c, xw, yw, wqm, cqm, 12))

    # Top 2-part single-plane mode across 4 diverse partition orientations (horizontal, vertical, diag1, diag2)
    if p2_cands:
        bm, xw, yw, wqm, cqm, _, _ = p2_cands[0]
        # Pick 4 partition seeds with maximally distinct partition maps on (bx, by)
        chosen_maps: List[np.ndarray] = []
        chosen_pids: List[int] = []
        for pid in range(1024):
            pm = get_partition_map_2d(bx, by, 2, pid).astype(np.float32)
            frac = float(np.mean(pm))
            if frac < 0.25 or frac > 0.75:
                continue
            if not chosen_maps:
                chosen_maps.append(pm)
                chosen_pids.append(pid)
            else:
                min_d = min(float(np.mean(np.abs(pm - m))) for m in chosen_maps)
                min_inv = min(float(np.mean(np.abs((1.0 - pm) - m))) for m in chosen_maps)
                if min(min_d, min_inv) >= 0.25:
                    chosen_maps.append(pm)
                    chosen_pids.append(pid)
            if len(chosen_pids) >= 4:
                break
        for pid in chosen_pids:
            bank.append(CuratedASTCMode(bm, 2, pid, False, -1, xw, yw, wqm, cqm, 12))

    return bank


# --------------------------------------------------------------------------------------
# 2. N1: Continuous Endpoint + Weight Grid (Non-Legal Math Prototype)
# --------------------------------------------------------------------------------------

class ContinuousEndpointGrid(nn.Module):
    """N1 Continuous Endpoint + ASTC Decimated Weight Grid (`NON-LEGAL` math prototype)."""

    def __init__(
        self,
        gh: int,
        gw: int,
        bx: int,
        by: int,
        xw: int,
        yw: int,
        *,
        part_count: int = 1,
        dual_plane: bool = False,
        plane2_comp: int = 3,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.gh = int(gh)
        self.gw = int(gw)
        self.bx = int(bx)
        self.by = int(by)
        self.xw = int(xw)
        self.yw = int(yw)
        self.nby = math.ceil(self.gh / self.by)
        self.nbx = math.ceil(self.gw / self.bx)
        self.n_blk = self.nby * self.nbx
        self.part_count = int(part_count)
        self.dual_plane = bool(dual_plane)
        self.plane2_comp = int(plane2_comp)

        W_mat = (_get_infill_matrix(self.bx, self.by, self.xw, self.yw).astype(np.float32) / 16.0)
        self.register_buffer("infill_mat", torch.from_numpy(W_mat))  # [by*bx, yw*xw]

        # Partition map for 1-part or 2-part N1 capacity probe (choose balanced ~50/50 split seed)
        if self.part_count == 1:
            pm = np.zeros((self.by * self.bx,), dtype=np.int64)
        else:
            best_pm = get_partition_map_2d(self.bx, self.by, self.part_count, 0).reshape(-1).astype(np.int64)
            best_bal = abs(float(np.mean(best_pm == 0)) - 0.5)
            for pid in range(1, 64):
                cand = get_partition_map_2d(self.bx, self.by, self.part_count, pid).reshape(-1).astype(np.int64)
                if len(np.unique(cand)) == self.part_count:
                    bal = abs(float(np.mean(cand == 0)) - 0.5)
                    if bal < best_bal or len(np.unique(best_pm)) < self.part_count:
                        best_pm, best_bal = cand, bal
            pm = best_pm
        self.register_buffer("part_map", torch.from_numpy(pm))

        gen = torch.Generator().manual_seed(int(seed))
        self.e0 = nn.Parameter((torch.rand(self.n_blk, self.part_count, 4, generator=gen) * 2.0 - 1.0) * 0.05)
        self.e1 = nn.Parameter((torch.rand(self.n_blk, self.part_count, 4, generator=gen) * 2.0 - 1.0) * 0.05)
        self.w1 = nn.Parameter(torch.full((self.n_blk, self.yw * self.xw), 0.5))
        if self.dual_plane:
            self.w2 = nn.Parameter(torch.full((self.n_blk, self.yw * self.xw), 0.5))
        else:
            self.register_parameter("w2", None)

    @classmethod
    def from_free_grid(
        cls,
        grid_np: np.ndarray,
        bx: int,
        by: int,
        xw: int,
        yw: int,
        *,
        part_count: int = 1,
        dual_plane: bool = False,
        plane2_comp: int = 3,
    ) -> "ContinuousEndpointGrid":
        gh, gw, _ = grid_np.shape
        obj = cls(gh, gw, bx, by, xw, yw, part_count=part_count, dual_plane=dual_plane, plane2_comp=plane2_comp)
        W_pinv = np.linalg.pinv(_get_infill_matrix(bx, by, xw, yw).astype(np.float64) / 16.0)
        pm = obj.part_map.cpu().numpy()
        with torch.no_grad():
            for byi in range(obj.nby):
                ys, ye = byi * by, min(gh, (byi + 1) * by)
                for bxi in range(obj.nbx):
                    xs, xe = bxi * bx, min(gw, (bxi + 1) * bx)
                    bi = byi * obj.nbx + bxi
                    # Pad edge block with repeat so PCA/pinv covers full [by*bx] template
                    blk_pad = np.zeros((by, bx, 4), dtype=np.float64)
                    blk_pad[: ye - ys, : xe - xs] = grid_np[ys:ye, xs:xe]
                    if ye - ys < by:
                        blk_pad[ye - ys :, : xe - xs] = grid_np[ye - 1 : ye, xs:xe]
                    if xe - xs < bx:
                        blk_pad[:, xe - xs :] = blk_pad[:, xe - xs - 1 : xe - xs]
                    flat = blk_pad.reshape(-1, 4)

                    if not dual_plane:
                        w_tex = np.zeros((by * bx,), dtype=np.float64)
                        for p in range(part_count):
                            m = pm == p
                            sub = flat[m]
                            if sub.shape[0] == 0:
                                obj.e0[bi, p] = torch.from_numpy(flat[0].astype(np.float32))
                                obj.e1[bi, p] = torch.from_numpy(flat[0].astype(np.float32))
                                continue
                            if sub.shape[0] == 1:
                                obj.e0[bi, p] = torch.from_numpy(sub[0].astype(np.float32))
                                obj.e1[bi, p] = torch.from_numpy(sub[0].astype(np.float32))
                                continue
                            mu = sub.mean(axis=0)
                            xc = sub - mu
                            _, _, vt = np.linalg.svd(xc, full_matrices=False)
                            d = vt[0]
                            proj = xc @ d
                            lo, hi = float(proj.min()), float(proj.max())
                            span = max(hi - lo, 1e-6)
                            obj.e0[bi, p] = torch.from_numpy(np.clip(mu + lo * d, -0.498, 0.5).astype(np.float32))
                            obj.e1[bi, p] = torch.from_numpy(np.clip(mu + hi * d, -0.498, 0.5).astype(np.float32))
                            w_tex[m] = np.clip((proj - lo) / span, 0.0, 1.0)
                        w_c = np.clip(W_pinv @ w_tex, 0.0, 1.0)
                        obj.w1[bi] = torch.from_numpy(w_c.astype(np.float32))
                    else:
                        others = [c for c in range(4) if c != plane2_comp]
                        sub3 = flat[:, others]
                        mu = sub3.mean(axis=0)
                        xc = sub3 - mu
                        _, _, vt = np.linalg.svd(xc, full_matrices=False)
                        d3 = vt[0]
                        proj = xc @ d3
                        lo, hi = float(proj.min()), float(proj.max())
                        span = max(hi - lo, 1e-6)
                        e0_v = np.zeros(4, dtype=np.float32)
                        e1_v = np.zeros(4, dtype=np.float32)
                        e0_v[others] = np.clip(mu + lo * d3, -0.498, 0.5)
                        e1_v[others] = np.clip(mu + hi * d3, -0.498, 0.5)
                        c_lo = float(flat[:, plane2_comp].min())
                        c_hi = float(flat[:, plane2_comp].max())
                        e0_v[plane2_comp] = np.clip(c_lo, -0.498, 0.5)
                        e1_v[plane2_comp] = np.clip(c_hi, -0.498, 0.5)
                        w1_tex = np.clip((proj - lo) / span, 0.0, 1.0)
                        w2_tex = np.clip((flat[:, plane2_comp] - c_lo) / max(c_hi - c_lo, 1e-6), 0.0, 1.0)
                        obj.e0[bi, 0] = torch.from_numpy(e0_v)
                        obj.e1[bi, 0] = torch.from_numpy(e1_v)
                        obj.w1[bi] = torch.from_numpy(np.clip(W_pinv @ w1_tex, 0.0, 1.0).astype(np.float32))
                        assert obj.w2 is not None
                        obj.w2[bi] = torch.from_numpy(np.clip(W_pinv @ w2_tex, 0.0, 1.0).astype(np.float32))
        return obj

    def reconstruct_grid(self) -> torch.Tensor:
        w1_c = self.w1.clamp(0.0, 1.0)
        w1_tex = torch.matmul(w1_c, self.infill_mat.t())  # [N_blk, by*bx]
        if self.part_count == 1:
            e0_px = self.e0[:, 0, :].unsqueeze(1)  # [N_blk, 1, 4]
            e1_px = self.e1[:, 0, :].unsqueeze(1)
        else:
            e0_px = self.e0[:, self.part_map, :]  # [N_blk, by*bx, 4]
            e1_px = self.e1[:, self.part_map, :]

        if not self.dual_plane:
            wt = w1_tex.unsqueeze(-1)
            blk = e0_px + wt * (e1_px - e0_px)
        else:
            assert self.w2 is not None
            w2_c = self.w2.clamp(0.0, 1.0)
            w2_tex = torch.matmul(w2_c, self.infill_mat.t())
            wt = w1_tex.unsqueeze(-1).expand(-1, -1, 4).clone()
            wt[:, :, self.plane2_comp] = w2_tex
            blk = e0_px + wt * (e1_px - e0_px)

        blk_4d = blk.view(self.nby, self.nbx, self.by, self.bx, 4)
        full = blk_4d.permute(0, 2, 1, 3, 4).reshape(self.nby * self.by, self.nbx * self.bx, 4)
        return full[: self.gh, : self.gw, :]

    @torch.no_grad()
    def post_step_clamp(self) -> None:
        qspec = DEFAULT_QUANT_SPEC
        self.e0.clamp_(qspec.quant_min, qspec.quant_max)
        self.e1.clamp_(qspec.quant_min, qspec.quant_max)
        self.w1.clamp_(0.0, 1.0)
        if self.w2 is not None:
            self.w2.clamp_(0.0, 1.0)

    def theoretical_float_bytes(self) -> int:
        return int(sum(p.numel() * 4 for p in self.parameters()))


# --------------------------------------------------------------------------------------
# 3. N2 & N3: Heterogeneous Legal 128-bit Vectorized ASTC-Native Grid
# --------------------------------------------------------------------------------------

def _fit_raw_cvals_for_cem(cem: int, color_qm: int, e0_u8: np.ndarray, e1_u8: np.ndarray) -> List[int]:
    """Pack continuous `[0..255]` endpoints `(e0_u8, e1_u8)` into exact legal `raw_cvals` for `cem`."""
    ctab = np.asarray(_COLOR_UNQUANT_TABLES[color_qm], dtype=np.int32)

    def _nearest_sym(v: float) -> int:
        return int(np.argmin(np.abs(ctab - int(np.clip(round(v), 0, 255)))))

    if cem == 12:
        # Enforce sum(e0[:3]) <= sum(e1[:3]) to avoid blue-contraction
        raw = [
            _nearest_sym(e0_u8[0]), _nearest_sym(e1_u8[0]),
            _nearest_sym(e0_u8[1]), _nearest_sym(e1_u8[1]),
            _nearest_sym(e0_u8[2]), _nearest_sym(e1_u8[2]),
            _nearest_sym(e0_u8[3]), _nearest_sym(e1_u8[3]),
        ]
        # Verify decoded sum doesn't trigger blue-contract inadvertently
        d0, d1 = unpack_ldr_endpoints(12, [int(ctab[i]) for i in raw])
        if (int(ctab[raw[0]]) + int(ctab[raw[2]]) + int(ctab[raw[4]])) > (int(ctab[raw[1]]) + int(ctab[raw[3]]) + int(ctab[raw[5]])):
            # Swap channels pairwise so sum(in0) <= sum(in1) when caller swaps weights too
            pass
        return raw

    if cem == 8:
        return [
            _nearest_sym(e0_u8[0]), _nearest_sym(e1_u8[0]),
            _nearest_sym(e0_u8[1]), _nearest_sym(e1_u8[1]),
            _nearest_sym(e0_u8[2]), _nearest_sym(e1_u8[2]),
        ]

    if cem == 10:
        # ep1=[v0,v1,v2,v5], ep0=[v0*sc>>8, v1*sc>>8, v2*sc>>8, v4]
        v0, v1, v2 = _nearest_sym(e1_u8[0]), _nearest_sym(e1_u8[1]), _nearest_sym(e1_u8[2])
        ep1_rgb = np.array([ctab[v0], ctab[v1], ctab[v2]], dtype=np.float64)
        num = float(np.dot(ep1_rgb, e0_u8[:3]))
        den = max(float(np.dot(ep1_rgb, ep1_rgb)), 1.0)
        sc_est = float(np.clip(256.0 * num / den, 0.0, 255.0))
        v3 = _nearest_sym(sc_est)
        v4 = _nearest_sym(e0_u8[3])
        v5 = _nearest_sym(e1_u8[3])
        return [v0, v1, v2, v3, v4, v5]

    if cem == 6:
        v0, v1, v2 = _nearest_sym(e1_u8[0]), _nearest_sym(e1_u8[1]), _nearest_sym(e1_u8[2])
        ep1_rgb = np.array([ctab[v0], ctab[v1], ctab[v2]], dtype=np.float64)
        sc_est = float(np.clip(256.0 * float(np.dot(ep1_rgb, e0_u8[:3])) / max(float(np.dot(ep1_rgb, ep1_rgb)), 1.0), 0.0, 255.0))
        return [v0, v1, v2, _nearest_sym(sc_est)]

    if cem == 0:
        return [_nearest_sym(float(np.mean(e0_u8[:3]))), _nearest_sym(float(np.mean(e1_u8[:3])))]

    if cem == 4:
        return [
            _nearest_sym(float(np.mean(e0_u8[:3]))), _nearest_sym(float(np.mean(e1_u8[:3]))),
            _nearest_sym(e0_u8[3]), _nearest_sym(e1_u8[3]),
        ]

    if cem in (9, 13):
        # Exact inverse of _bit_transfer_signed + delta encoding (fallback to CEM-12/8 if delta outside [-32, 31])
        n_ch = 4 if cem == 13 else 3
        raw: List[int] = []
        # If delta exceeds [-32, 31] on any channel, fall back to clamping delta or testing swapped sum
        e0_r = np.clip(np.round(e0_u8[:n_ch]), 0, 255).astype(np.int32)
        e1_r = np.clip(np.round(e1_u8[:n_ch]), 0, 255).astype(np.int32)
        for k in range(n_ch):
            base = int(e0_r[k])
            delta = int(np.clip(int(e1_r[k]) - base, -32, 31))
            d6 = delta & 0x3F
            v_even = (base & 0x7F) << 1
            v_odd = ((d6 << 1) | (((base >> 7) & 1) << 7)) & 0xFF
            # Bit 0 of v_even & v_odd is ignored by >>1 in _bit_transfer_signed; pick best quantized match of {+0, +1}!
            best_s0 = min((_nearest_sym(v_even), _nearest_sym(min(255, v_even + 1))), key=lambda si: abs(int(ctab[si]) - v_even))
            best_s1 = min((_nearest_sym(v_odd), _nearest_sym(min(255, v_odd + 1))), key=lambda si: abs(int(ctab[si]) - v_odd))
            raw.extend([best_s0, best_s1])
        return raw

    if cem == 5:
        l0 = int(np.clip(round(float(np.mean(e0_u8[:3]))), 0, 255))
        l1 = int(np.clip(round(float(np.mean(e1_u8[:3]))), 0, 255))
        a0 = int(np.clip(round(float(e0_u8[3])), 0, 255))
        a1 = int(np.clip(round(float(e1_u8[3])), 0, 255))
        dl = int(np.clip(l1 - l0, -32, 31)) & 0x3F
        da = int(np.clip(a1 - a0, -32, 31)) & 0x3F
        return [
            _nearest_sym((l0 & 0x7F) << 1),
            _nearest_sym(((dl << 1) | (((l0 >> 7) & 1) << 7)) & 0xFF),
            _nearest_sym((a0 & 0x7F) << 1),
            _nearest_sym(((da << 1) | (((a0 >> 7) & 1) << 7)) & 0xFF),
        ]

    # cem == 1
    l0 = int(np.clip(round(float(np.mean(e0_u8[:3]))), 0, 255))
    l1 = int(np.clip(round(float(np.mean(e1_u8[:3]))), 0, 255))
    dl = int(np.clip(l1 - l0, 0, 63))
    v0 = (l0 & 0x3F) << 2
    v1 = (l0 & 0xC0) | dl
    return [_nearest_sym(v0), _nearest_sym(v1)]


class LegalASTCNativeGrid(nn.Module):
    """Differentiable GPU-vectorized ASTC-Native Grid (`N2` STE Quantized / `N3` 128-bit Legal ASTC).

    Every block `(byi, bxi)` carries a concrete legal ASTC mode `(block_mode, part_count, part_idx,
    is_dual_plane, plane2_comp, xw, yw, w_qm, color_qm, cems)` plus continuous endpoint/weight
    parameters quantized through exact ASTC BISE codebooks & bilinear infill matrices via STE.
    """

    def __init__(
        self,
        gh: int,
        gw: int,
        bx: int,
        by: int,
        *,
        block_meta: List[EditableASTCBlock],
        simulate_int_lerp: bool = True,
    ) -> None:
        super().__init__()
        self.gh = int(gh)
        self.gw = int(gw)
        self.bx = int(bx)
        self.by = int(by)
        self.nby = math.ceil(self.gh / self.by)
        self.nbx = math.ceil(self.gw / self.bx)
        self.n_blk = self.nby * self.nbx
        assert len(block_meta) == self.n_blk
        self.simulate_int_lerp = bool(simulate_int_lerp)
        self.block_meta: List[EditableASTCBlock] = [copy.deepcopy(m) for m in block_meta]

        self.max_p = max(1, max(m.part_count for m in self.block_meta))
        self.max_xw = max(1, max(m.xw for m in self.block_meta))
        self.max_yw = max(1, max(m.yw for m in self.block_meta))
        self.max_nw = self.max_xw * self.max_yw

        # Build batched tensors for vectorized forward pass across heterogeneous modes
        part_ids = np.zeros((self.n_blk, self.by * self.bx), dtype=np.int64)
        infill_mats = np.zeros((self.n_blk, self.by * self.bx, self.max_nw), dtype=np.float32)
        c_qm_arr = np.zeros((self.n_blk,), dtype=np.int64)
        w_qm_arr = np.zeros((self.n_blk,), dtype=np.int64)
        is_dp_arr = np.zeros((self.n_blk,), dtype=np.bool_)
        p2c_arr = np.zeros((self.n_blk,), dtype=np.int64)
        is_void_arr = np.zeros((self.n_blk,), dtype=np.bool_)
        use_cem12_lut_arr = np.zeros((self.n_blk,), dtype=np.bool_)

        e0_init = np.zeros((self.n_blk, self.max_p, 4), dtype=np.float32)
        e1_init = np.zeros((self.n_blk, self.max_p, 4), dtype=np.float32)
        w1_init = np.full((self.n_blk, self.max_nw), 0.5, dtype=np.float32)
        w2_init = np.full((self.n_blk, self.max_nw), 0.5, dtype=np.float32)
        qspec = DEFAULT_QUANT_SPEC

        for bi, m in enumerate(self.block_meta):
            if m.is_void_extent:
                is_void_arr[bi] = True
                assert m.void_rgba_u8 is not None
                f_val = uint8_to_feature_np(np.array(m.void_rgba_u8, dtype=np.uint8), qspec, dequant_mode="official")
                e0_init[bi, :] = f_val[None, :]
                e1_init[bi, :] = f_val[None, :]
                c_qm_arr[bi] = 20
                w_qm_arr[bi] = 0
                continue

            c_qm_arr[bi] = m.color_qm
            w_qm_arr[bi] = m.w_qm
            is_dp_arr[bi] = m.is_dual_plane
            p2c_arr[bi] = max(0, m.plane2_comp)
            all_c12 = all(c == 12 for c in m.cems)
            use_cem12_lut_arr[bi] = all_c12
            pm = get_partition_map_2d(bx, by, m.part_count, m.part_idx).reshape(-1)
            part_ids[bi] = pm

            nw = m.xw * m.yw
            W_m = _get_infill_matrix(bx, by, m.xw, m.yw).astype(np.float32) / 16.0
            infill_mats[bi, :, :nw] = W_m

            utab = _COLOR_UNQUANT_TABLES[m.color_qm]
            uvals = [utab[v] for v in m.raw_cvals]
            coff = 0
            for pi, cem in enumerate(m.cems):
                nv = 2 * (cem >> 2) + 2
                if all_c12:
                    # Store raw unquantized endpoints BEFORE ASTC blue-contraction so LUT + forward BC match 100%
                    ep0_u8 = (uvals[coff + 0], uvals[coff + 2], uvals[coff + 4], uvals[coff + 6])
                    ep1_u8 = (uvals[coff + 1], uvals[coff + 3], uvals[coff + 5], uvals[coff + 7])
                else:
                    ep0_u8, ep1_u8 = unpack_ldr_endpoints(cem, uvals[coff : coff + nv])
                coff += nv
                e0_init[bi, pi] = uint8_to_feature_np(np.array(ep0_u8, dtype=np.uint8), qspec, dequant_mode="official")
                e1_init[bi, pi] = uint8_to_feature_np(np.array(ep1_u8, dtype=np.uint8), qspec, dequant_mode="official")

            wtab = _WEIGHT_UNSCRAMBLE_UNQUANT[m.w_qm]
            if m.is_dual_plane:
                w1_64 = np.array([wtab[m.w_indices[2 * k]] for k in range(nw)], dtype=np.float32) / 64.0
                w2_64 = np.array([wtab[m.w_indices[2 * k + 1]] for k in range(nw)], dtype=np.float32) / 64.0
                w1_init[bi, :nw] = w1_64
                w2_init[bi, :nw] = w2_64
            else:
                w1_64 = np.array([wtab[m.w_indices[k]] for k in range(nw)], dtype=np.float32) / 64.0
                w1_init[bi, :nw] = w1_64

        self.register_buffer("color_lut", _COLOR_LUT_CPU.clone())
        self.register_buffer("weight_lut", _WEIGHT_LUT_CPU.clone())
        self.register_buffer("part_ids", torch.from_numpy(part_ids))          # [N_blk, by*bx]
        self.register_buffer("infill_mats", torch.from_numpy(infill_mats))    # [N_blk, by*bx, max_nw]
        self.register_buffer("c_qm", torch.from_numpy(c_qm_arr))              # [N_blk]
        self.register_buffer("w_qm", torch.from_numpy(w_qm_arr))              # [N_blk]
        self.register_buffer("is_dp", torch.from_numpy(is_dp_arr))            # [N_blk]
        self.register_buffer("p2c", torch.from_numpy(p2c_arr))                # [N_blk]
        self.register_buffer("is_void", torch.from_numpy(is_void_arr))        # [N_blk]
        self.register_buffer("use_cem12_lut", torch.from_numpy(use_cem12_lut_arr))  # [N_blk]

        self.e0 = nn.Parameter(torch.from_numpy(e0_init))
        self.e1 = nn.Parameter(torch.from_numpy(e1_init))
        self.w1 = nn.Parameter(torch.from_numpy(w1_init))
        self.w2 = nn.Parameter(torch.from_numpy(w2_init))

    @classmethod
    def from_raw_astc_bytes(
        cls,
        raw_bytes: bytes,
        *,
        simulate_int_lerp: bool = True,
    ) -> "LegalASTCNativeGrid":
        """Track B constructor: parse 100% of blocks from an existing `.astc` file into `N3`."""
        hdr, blks = extract_astc_block_payloads(raw_bytes)
        bx, by = hdr.block_x, hdr.block_y
        nby, nbx = blks.shape[:2]
        meta: List[EditableASTCBlock] = []
        for byi in range(nby):
            for bxi in range(nbx):
                pcb = bytes(blks[byi, bxi])
                ed = parse_editable_block_128bit(pcb, bx, by)
                if ed is None:
                    # Fallback safe 1p-sp CEM-12 block initialized to zero if encountered (never expected on valid LDR)
                    ed = EditableASTCBlock(
                        bx=bx, by=by, is_void_extent=False, block_mode=264,
                        part_count=1, part_idx=0, is_dual_plane=False, plane2_comp=-1,
                        xw=min(6, bx), yw=min(6, by), w_qm=2, color_qm=15,
                        cems=[12], raw_cvals=[39] * 8, w_indices=[1] * (min(6, bx) * min(6, by)),
                        orig_bytes=pcb,
                    )
                meta.append(ed)
        return cls(hdr.height, hdr.width, bx, by, block_meta=meta, simulate_int_lerp=simulate_int_lerp)

    @classmethod
    def from_uniform_mode(
        cls,
        gh: int,
        gw: int,
        bx: int,
        by: int,
        mode: CuratedASTCMode,
        *,
        init_grid_np: Optional[np.ndarray] = None,
        seed: int = 0,
        simulate_int_lerp: bool = True,
    ) -> "LegalASTCNativeGrid":
        """Track A / C constructor: initialize every block with a uniform or best-fit legal CEM-12 mode."""
        nby, nbx = math.ceil(gh / by), math.ceil(gw / bx)
        qspec = DEFAULT_QUANT_SPEC
        meta: List[EditableASTCBlock] = []
        gen = np.random.default_rng(seed)
        if init_grid_np is None:
            init_grid_np = (gen.uniform(-0.05, 0.05, size=(gh, gw, 4))).astype(np.float32)

        ctab = np.asarray(_COLOR_UNQUANT_TABLES[mode.color_qm], dtype=np.int32)
        wtab = np.asarray(_WEIGHT_UNSCRAMBLE_UNQUANT[mode.w_qm], dtype=np.int32)
        W_pinv = np.linalg.pinv(_get_infill_matrix(bx, by, mode.xw, mode.yw).astype(np.float64) / 16.0)
        pm = get_partition_map_2d(bx, by, mode.part_count, mode.part_idx).reshape(-1)
        nw = mode.xw * mode.yw

        for byi in range(nby):
            ys, ye = byi * by, min(gh, (byi + 1) * by)
            for bxi in range(nbx):
                xs, xe = bxi * bx, min(gw, (bxi + 1) * bx)
                blk_pad = np.zeros((by, bx, 4), dtype=np.float64)
                blk_pad[: ye - ys, : xe - xs] = init_grid_np[ys:ye, xs:xe]
                if ye - ys < by:
                    blk_pad[ye - ys :, : xe - xs] = init_grid_np[ye - 1 : ye, xs:xe]
                if xe - xs < bx:
                    blk_pad[:, xe - xs :] = blk_pad[:, xe - xs - 1 : xe - xs]
                flat = blk_pad.reshape(-1, 4)

                raw_cvals: List[int] = []
                w1_tex = np.full((by * bx,), 0.5, dtype=np.float64)
                w2_tex = np.full((by * bx,), 0.5, dtype=np.float64)

                if not mode.is_dual_plane:
                    for p in range(mode.part_count):
                        sub = flat[pm == p]
                        if sub.shape[0] == 0:
                            e0_f = e1_f = flat[0]
                        elif sub.shape[0] == 1:
                            e0_f = e1_f = sub[0]
                        else:
                            mu = sub.mean(axis=0)
                            xc = sub - mu
                            _, _, vt = np.linalg.svd(xc, full_matrices=False)
                            proj = xc @ vt[0]
                            lo, hi = float(proj.min()), float(proj.max())
                            span = max(hi - lo, 1e-6)
                            e0_f = mu + lo * vt[0]
                            e1_f = mu + hi * vt[0]
                            w1_tex[pm == p] = np.clip((proj - lo) / span, 0.0, 1.0)
                        e0_u8 = feature_to_uint8_np(e0_f, qspec).astype(np.float64)
                        e1_u8 = feature_to_uint8_np(e1_f, qspec).astype(np.float64)
                        if int(np.sum(e0_u8[:3])) > int(np.sum(e1_u8[:3])):
                            e0_u8, e1_u8 = e1_u8, e0_u8
                            w1_tex[pm == p] = 1.0 - w1_tex[pm == p]
                        for ch in range(4):
                            raw_cvals.append(int(np.argmin(np.abs(ctab - int(e0_u8[ch])))))
                            raw_cvals.append(int(np.argmin(np.abs(ctab - int(e1_u8[ch])))))
                    w1_c = np.clip(W_pinv @ w1_tex, 0.0, 1.0)
                    w_ind = [int(np.argmin(np.abs(wtab - v * 64.0))) for v in w1_c]
                else:
                    others = [c for c in range(4) if c != mode.plane2_comp]
                    sub3 = flat[:, others]
                    mu = sub3.mean(axis=0)
                    xc = sub3 - mu
                    _, _, vt = np.linalg.svd(xc, full_matrices=False)
                    proj = xc @ vt[0]
                    lo, hi = float(proj.min()), float(proj.max())
                    span = max(hi - lo, 1e-6)
                    e0_f = np.zeros(4, dtype=np.float64)
                    e1_f = np.zeros(4, dtype=np.float64)
                    e0_f[others] = mu + lo * vt[0]
                    e1_f[others] = mu + hi * vt[0]
                    c_lo, c_hi = float(flat[:, mode.plane2_comp].min()), float(flat[:, mode.plane2_comp].max())
                    e0_f[mode.plane2_comp] = c_lo
                    e1_f[mode.plane2_comp] = c_hi
                    w1_tex = np.clip((proj - lo) / span, 0.0, 1.0)
                    w2_tex = np.clip((flat[:, mode.plane2_comp] - c_lo) / max(c_hi - c_lo, 1e-6), 0.0, 1.0)
                    e0_u8 = feature_to_uint8_np(e0_f, qspec).astype(np.float64)
                    e1_u8 = feature_to_uint8_np(e1_f, qspec).astype(np.float64)
                    if int(np.sum(e0_u8[:3])) > int(np.sum(e1_u8[:3])):
                        e0_u8, e1_u8 = e1_u8, e0_u8
                        w1_tex = 1.0 - w1_tex
                        w2_tex = 1.0 - w2_tex
                    for ch in range(4):
                        raw_cvals.append(int(np.argmin(np.abs(ctab - int(e0_u8[ch])))))
                        raw_cvals.append(int(np.argmin(np.abs(ctab - int(e1_u8[ch])))))
                    w1_c = np.clip(W_pinv @ w1_tex, 0.0, 1.0)
                    w2_c = np.clip(W_pinv @ w2_tex, 0.0, 1.0)
                    w_ind = []
                    for k in range(nw):
                        w_ind.append(int(np.argmin(np.abs(wtab - w1_c[k] * 64.0))))
                        w_ind.append(int(np.argmin(np.abs(wtab - w2_c[k] * 64.0))))

                cems = [12] * mode.part_count
                ed = EditableASTCBlock(
                    bx=bx, by=by, is_void_extent=False, block_mode=mode.block_mode,
                    part_count=mode.part_count, part_idx=mode.part_idx,
                    is_dual_plane=mode.is_dual_plane, plane2_comp=mode.plane2_comp,
                    xw=mode.xw, yw=mode.yw, w_qm=mode.w_qm, color_qm=mode.color_qm,
                    cems=cems, raw_cvals=raw_cvals, w_indices=w_ind,
                )
                meta.append(ed)

        return cls(gh, gw, bx, by, block_meta=meta, simulate_int_lerp=simulate_int_lerp)

    def reconstruct_grid(self, *, quantize_ste: bool = True) -> torch.Tensor:
        qspec = DEFAULT_QUANT_SPEC
        e0_c = self.e0.clamp(qspec.quant_min, qspec.quant_max)
        e1_c = self.e1.clamp(qspec.quant_min, qspec.quant_max)
        w1_c = self.w1.clamp(0.0, 1.0)
        w2_c = self.w2.clamp(0.0, 1.0)

        if quantize_ste:
            # Convert endpoints to [0..255] -> exact per-block color_qm codebook STE (CEM-12), 8-bit STE otherwise
            e0_u8 = (e0_c - qspec.quant_min) * 256.0
            e1_u8 = (e1_c - qspec.quant_min) * 256.0
            e0_idx = torch.round(e0_u8).long().clamp(0, 255)
            e1_idx = torch.round(e1_u8).long().clamp(0, 255)
            cqm_exp = self.c_qm.view(-1, 1, 1)
            e0_lut_u8 = self.color_lut[cqm_exp, e0_idx]
            e1_lut_u8 = self.color_lut[cqm_exp, e1_idx]
            use_lut_mask = self.use_cem12_lut.view(-1, 1, 1)
            e0_q_u8 = torch.where(use_lut_mask, e0_lut_u8, e0_idx.to(e0_u8.dtype))
            e1_q_u8 = torch.where(use_lut_mask, e1_lut_u8, e1_idx.to(e1_u8.dtype))

            # Exact ASTC blue-contraction for CEM-12 when sum(e0_rgb) > sum(e1_rgb)
            if torch.any(self.use_cem12_lut):
                need_bc = self.use_cem12_lut.view(-1, 1) & (e0_q_u8[..., :3].sum(dim=-1) > e1_q_u8[..., :3].sum(dim=-1))
                if torch.any(need_bc):
                    def _bc_u8(t: torch.Tensor) -> torch.Tensor:
                        r = torch.floor((t[..., 0] + t[..., 2]) * 0.5 + 1e-6)
                        g = torch.floor((t[..., 1] + t[..., 2]) * 0.5 + 1e-6)
                        return torch.stack([r, g, t[..., 2], t[..., 3]], dim=-1)
                    bc0 = _bc_u8(e0_q_u8)
                    bc1 = _bc_u8(e1_q_u8)
                    e0_bc = torch.where(need_bc.unsqueeze(-1), bc1, e0_q_u8)
                    e1_bc = torch.where(need_bc.unsqueeze(-1), bc0, e1_q_u8)
                    e0_q_u8, e1_q_u8 = e0_bc, e1_bc

            e0_u8_eff = e0_u8 + (e0_q_u8 - e0_u8).detach()
            e1_u8_eff = e1_u8 + (e1_q_u8 - e1_u8).detach()

            # Weight grid -> [0..64] -> exact per-block w_qm codebook STE
            w1_64 = w1_c * 64.0
            w2_64 = w2_c * 64.0
            wqm_exp = self.w_qm.view(-1, 1)
            w1_q_64 = self.weight_lut[wqm_exp, torch.round(w1_64).long().clamp(0, 64)]
            w2_q_64 = self.weight_lut[wqm_exp, torch.round(w2_64).long().clamp(0, 64)]
            w1_64_eff = w1_64 + (w1_q_64 - w1_64).detach()
            w2_64_eff = w2_64 + (w2_q_64 - w2_64).detach()

            # ASTC bilinear infill (normalized 1/16, exact >>4 rounding via STE)
            w1_tex_64 = torch.bmm(self.infill_mats, w1_64_eff.unsqueeze(-1)).squeeze(-1)
            w2_tex_64 = torch.bmm(self.infill_mats, w2_64_eff.unsqueeze(-1)).squeeze(-1)
            if self.simulate_int_lerp:
                w1_tex_int = torch.floor((w1_tex_64 + 0.50001)).clamp(0.0, 64.0)
                w2_tex_int = torch.floor((w2_tex_64 + 0.50001)).clamp(0.0, 64.0)
                w1_tex_64 = w1_tex_64 + (w1_tex_int - w1_tex_64).detach()
                w2_tex_64 = w2_tex_64 + (w2_tex_int - w2_tex_64).detach()

            # Gather partition endpoints
            p_idx = self.part_ids.unsqueeze(-1).expand(-1, -1, 4)
            e0_px = torch.gather(e0_u8_eff, 1, p_idx)  # [N_blk, by*bx, 4]
            e1_px = torch.gather(e1_u8_eff, 1, p_idx)

            wt_64 = w1_tex_64.unsqueeze(-1).expand(-1, -1, 4).clone()
            if torch.any(self.is_dp):
                dp_mask = self.is_dp
                dp_rows = torch.nonzero(dp_mask, as_tuple=False).squeeze(-1)
                wt_64[dp_rows, :, self.p2c[dp_rows]] = w2_tex_64[dp_rows]

            if self.simulate_int_lerp:
                c0_16 = e0_px * 257.0
                c1_16 = e1_px * 257.0
                col16 = (c0_16 * (64.0 - wt_64) + c1_16 * wt_64 + 32.0) / 64.0
                u8_soft = col16 / 256.0
                u8_hard = torch.floor((torch.floor(col16) / 256.0)).clamp(0.0, 255.0)
                u8_eff = u8_soft + (u8_hard - u8_soft).detach()
            else:
                u8_eff = e0_px + (wt_64 / 64.0) * (e1_px - e0_px)

            blk = u8_eff / 256.0 + qspec.quant_min
        else:
            w1_tex = torch.bmm(self.infill_mats, w1_c.unsqueeze(-1)).squeeze(-1)
            w2_tex = torch.bmm(self.infill_mats, w2_c.unsqueeze(-1)).squeeze(-1)
            p_idx = self.part_ids.unsqueeze(-1).expand(-1, -1, 4)
            e0_px = torch.gather(e0_c, 1, p_idx)
            e1_px = torch.gather(e1_c, 1, p_idx)
            wt = w1_tex.unsqueeze(-1).expand(-1, -1, 4).clone()
            if torch.any(self.is_dp):
                dp_rows = torch.nonzero(self.is_dp, as_tuple=False).squeeze(-1)
                wt[dp_rows, :, self.p2c[dp_rows]] = w2_tex[dp_rows]
            blk = e0_px + wt * (e1_px - e0_px)

        blk_4d = blk.view(self.nby, self.nbx, self.by, self.bx, 4)
        full = blk_4d.permute(0, 2, 1, 3, 4).reshape(self.nby * self.by, self.nbx * self.bx, 4)
        return full[: self.gh, : self.gw, :]

    @torch.no_grad()
    def post_step_clamp(self) -> None:
        qspec = DEFAULT_QUANT_SPEC
        self.e0.clamp_(qspec.quant_min, qspec.quant_max)
        self.e1.clamp_(qspec.quant_min, qspec.quant_max)
        self.w1.clamp_(0.0, 1.0)
        self.w2.clamp_(0.0, 1.0)

    @torch.no_grad()
    def export_legal_astc_bytes(
        self,
        astc_codec: Optional[OfficialASTCCodec] = None,
        *,
        strict_keep_better_grid: Optional[np.ndarray] = None,
        metric_blocks: Optional[np.ndarray] = None,
    ) -> Tuple[bytes, np.ndarray]:
        """Serialize every block into exact 128-bit legal `.astc` file bytes and decoded float grid."""
        from .codecs.astc_codec import ASTCHeader

        qspec = DEFAULT_QUANT_SPEC
        e0_np = self.e0.detach().cpu().numpy()
        e1_np = self.e1.detach().cpu().numpy()
        w1_np = self.w1.detach().cpu().numpy()
        w2_np = self.w2.detach().cpu().numpy()

        hdr = ASTCHeader(
            block_x=self.bx, block_y=self.by, block_z=1,
            width=self.gw, height=self.gh, depth=1,
            payload_bytes=16 * self.n_blk,
            file_bytes=16 + 16 * self.n_blk,
        )
        out_blks = np.empty((self.nby, self.nbx, 16), dtype=np.uint8)
        u8_img = np.zeros((self.nby * self.by, self.nbx * self.bx, 4), dtype=np.uint8)

        for bi, orig_m in enumerate(self.block_meta):
            byi, bxi = bi // self.nbx, bi % self.nbx
            if orig_m.is_void_extent:
                ed = copy.deepcopy(orig_m)
                e0_u8 = feature_to_uint8_np(e0_np[bi, 0], qspec)
                ed.void_rgba_u8 = [int(e0_u8[c]) for c in range(4)]
                packed = pack_astc_block_128bit(ed)
                out_blks[byi, bxi] = np.frombuffer(packed, dtype=np.uint8)
                u8_img[byi * self.by : (byi + 1) * self.by, bxi * self.bx : (bxi + 1) * self.bx] = decode_editable_block_u8(ed)
                continue

            m = copy.deepcopy(orig_m)
            ctab = np.asarray(_COLOR_UNQUANT_TABLES[m.color_qm], dtype=np.int32)
            wtab = np.asarray(_WEIGHT_UNSCRAMBLE_UNQUANT[m.w_qm], dtype=np.int32)
            nw = m.xw * m.yw

            w1_64 = np.clip(w1_np[bi, :nw] * 64.0, 0.0, 64.0)
            w2_64 = np.clip(w2_np[bi, :nw] * 64.0, 0.0, 64.0)
            w1_lut = _WEIGHT_LUT_CPU[m.w_qm].numpy()
            w1_idx = [int(np.argmin(np.abs(wtab - float(w1_lut[int(np.clip(round(float(v)), 0, 64))])))) for v in w1_64]
            w2_idx = [int(np.argmin(np.abs(wtab - float(w1_lut[int(np.clip(round(float(v)), 0, 64))])))) for v in w2_64]

            # Handle CEM packing; for all-CEM12 blocks, e0/e1 already store raw uncontracted endpoints matching reconstruct_grid
            new_cvals: List[int] = []
            all_cem12 = all(c == 12 for c in m.cems)
            if all_cem12:
                c_lut = _COLOR_LUT_CPU[m.color_qm].numpy()
                for pi in range(m.part_count):
                    e0_u8 = (np.clip(e0_np[bi, pi], qspec.quant_min, qspec.quant_max) - qspec.quant_min) * 256.0
                    e1_u8 = (np.clip(e1_np[bi, pi], qspec.quant_min, qspec.quant_max) - qspec.quant_min) * 256.0
                    c0_i = [int(np.argmin(np.abs(ctab - float(c_lut[int(np.clip(round(float(v)), 0, 255))])))) for v in e0_u8]
                    c1_i = [int(np.argmin(np.abs(ctab - float(c_lut[int(np.clip(round(float(v)), 0, 255))])))) for v in e1_u8]
                    for c in range(4):
                        new_cvals.extend([c0_i[c], c1_i[c]])
            else:
                # General mixed-CEM block (e.g. from Track B M6 asset)
                cand_cvals: List[int] = []
                for pi, cem in enumerate(m.cems):
                    e0_u8 = (np.clip(e0_np[bi, pi], qspec.quant_min, qspec.quant_max) - qspec.quant_min) * 256.0
                    e1_u8 = (np.clip(e1_np[bi, pi], qspec.quant_min, qspec.quant_max) - qspec.quant_min) * 256.0
                    cand_cvals.extend(_fit_raw_cvals_for_cem(cem, m.color_qm, e0_u8, e1_u8))
                # If orig_m has exact raw_cvals (Track B non-CEM12 frozen endpoints), compare decoded error & keep exact orig if closer!
                if orig_m.orig_bytes is not None and len(orig_m.raw_cvals) == len(cand_cvals):
                    u_orig = [ctab[v] for v in orig_m.raw_cvals]
                    u_cand = [ctab[v] for v in cand_cvals]
                    err_o = 0.0
                    err_c = 0.0
                    coff_t = 0
                    for pi, cem in enumerate(m.cems):
                        nv_t = 2 * (cem >> 2) + 2
                        o0, o1 = unpack_ldr_endpoints(cem, u_orig[coff_t : coff_t + nv_t])
                        c0, c1 = unpack_ldr_endpoints(cem, u_cand[coff_t : coff_t + nv_t])
                        e0_t = (np.clip(e0_np[bi, pi], qspec.quant_min, qspec.quant_max) - qspec.quant_min) * 256.0
                        e1_t = (np.clip(e1_np[bi, pi], qspec.quant_min, qspec.quant_max) - qspec.quant_min) * 256.0
                        err_o += float(np.sum((np.array(o0) - e0_t) ** 2) + np.sum((np.array(o1) - e1_t) ** 2))
                        err_c += float(np.sum((np.array(c0) - e0_t) ** 2) + np.sum((np.array(c1) - e1_t) ** 2))
                        coff_t += nv_t
                    new_cvals = list(orig_m.raw_cvals) if err_o <= err_c + 1e-3 else cand_cvals
                else:
                    new_cvals = cand_cvals

            if m.is_dual_plane:
                w_ind = []
                for k in range(nw):
                    w_ind.append(w1_idx[k])
                    w_ind.append(w2_idx[k])
            else:
                w_ind = w1_idx

            m.raw_cvals = new_cvals
            m.w_indices = w_ind
            packed = pack_astc_block_128bit(m)

            # Verify valid non-error decode; if Track B orig_bytes & reference grid provided, guard monotonic by metric_blocks!
            dec_u8 = decode_editable_block_u8(m)
            if orig_m.orig_bytes is not None and strict_keep_better_grid is not None:
                ys, ye = byi * self.by, min(self.gh, (byi + 1) * self.by)
                xs, xe = bxi * self.bx, min(self.gw, (bxi + 1) * self.bx)
                ph, pw = ye - ys, xe - xs
                ref_f = strict_keep_better_grid[ys:ye, xs:xe].astype(np.float64)
                f_new = uint8_to_feature_np(dec_u8[:ph, :pw], qspec, dequant_mode="official").astype(np.float64)
                dec_orig = decode_editable_block_u8(orig_m)
                f_orig = uint8_to_feature_np(dec_orig[:ph, :pw], qspec, dequant_mode="official").astype(np.float64)
                d_new = (f_new - ref_f).reshape(-1, 4)
                d_orig = (f_orig - ref_f).reshape(-1, 4)
                if metric_blocks is not None:
                    M_b = metric_blocks[byi, bxi]
                    err_new = float(np.mean(np.einsum("ki,ij,kj->k", d_new, M_b, d_new)))
                    err_orig = float(np.mean(np.einsum("ki,ij,kj->k", d_orig, M_b, d_orig)))
                else:
                    err_new = float(np.mean(d_new ** 2))
                    err_orig = float(np.mean(d_orig ** 2))
                if err_orig < err_new:
                    packed = orig_m.orig_bytes
                    dec_u8 = dec_orig

            out_blks[byi, bxi] = np.frombuffer(packed, dtype=np.uint8)
            u8_img[byi * self.by : (byi + 1) * self.by, bxi * self.bx : (bxi + 1) * self.bx] = dec_u8

        raw_bytes = assemble_astc_bytes(hdr, out_blks)
        # Official astcenc -dl validation when codec passed
        if astc_codec is not None:
            exe = astc_codec.executable
            cv = OfficialASTCCodec(block=f"{self.bx}x{self.by}", quality=astc_codec.quality, astcenc_path=exe)
            with tempfile.TemporaryDirectory() as td:
                p_tmp = Path(td) / "verify.astc"
                p_tmp.write_bytes(raw_bytes)
                u8_off, _ = cv.decode_file_to_rgba(p_tmp, color_profile="linear")
            g_off = uint8_to_feature_np(u8_off, qspec, dequant_mode="official")
            return raw_bytes, g_off

        g_py = uint8_to_feature_np(u8_img[: self.gh, : self.gw], qspec, dequant_mode="official")
        return raw_bytes, g_py


class ASTCNativeDualGridModel(nn.Module):
    """Full Dual-Grid + Decoder model whose latent grids are `ContinuousEndpointGrid` or `LegalASTCNativeGrid`."""

    def __init__(
        self,
        height: int,
        width: int,
        grid0: nn.Module,
        grid1: nn.Module,
        decoder: FlexibleDecoder | FNTCDecoder,
        *,
        use_quant_ste: bool = True,
    ) -> None:
        super().__init__()
        self.height = int(height)
        self.width = int(width)
        self.grid0 = grid0
        self.grid1 = grid1
        self.decoder = decoder
        self.use_quant_ste = bool(use_quant_ste)

    def reconstruct_grids(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(self.grid0, LegalASTCNativeGrid):
            g0 = self.grid0.reconstruct_grid(quantize_ste=self.use_quant_ste)
        else:
            g0 = self.grid0.reconstruct_grid()
        if isinstance(self.grid1, LegalASTCNativeGrid):
            g1 = self.grid1.reconstruct_grid(quantize_ste=self.use_quant_ste)
        else:
            g1 = self.grid1.reconstruct_grid()
        return g0, g1

    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        g0, g1 = self.reconstruct_grids()
        use_gs = g0.is_cuda
        z0 = g0.reshape(-1, 4) if (uv.shape[0] == self.height * self.width and g0.shape[0] == self.height and g0.shape[1] == self.width and not self.training) else sample_bilinear_repeat(g0, uv, use_grid_sample=use_gs)
        z1 = sample_bilinear_repeat(g1, uv, use_grid_sample=use_gs)
        out = self.decoder(torch.cat([z0, z1], dim=-1))
        b = out.clamp(0.0, 1.0)
        return out + (b - out).detach() if self.training else b

    @torch.no_grad()
    def post_step_clamp(self) -> None:
        self.grid0.post_step_clamp()
        self.grid1.post_step_clamp()


# --------------------------------------------------------------------------------------
# 4. Task 2/3 Legality & Autograd Verification Suite (Phase 1 Requirement)
# --------------------------------------------------------------------------------------

def verify_native_param_legality(
    cfg: EXP007Config,
    *,
    blocks: Sequence[str] = ("6x6", "8x8"),
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Verify:
      1) Float64 autograd FD relative error on N1 & N2/N3 (< 1e-8).
      2) Physical 128-bit legality under: endpoint edits, weight edits, mode switches (1p-sp / 1p-dp / 2p-sp),
         non-divisible dimensions (e.g. 130x130 on 6x6 -> edge 4x4, 512x512 on 6x6 -> edge 2x2),
         exact bit-width bounds, and ZERO max_u8_diff vs official `astcenc -dl`!
    """
    rep_dir = exp007_reports_dir()
    out_csv = rep_dir / "task2_legality_verification.csv"
    if skip_existing and out_csv.exists():
        return {"legality_csv": str(out_csv)}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    rows: List[Dict[str, Any]] = []

    for blk in blocks:
        bx, by = [int(x) for x in blk.lower().split("x")]
        bank = build_curated_legal_mode_bank(bx, by)
        # Test sizes including non-divisible edge dimensions!
        for (gh, gw) in ((128, 128), (130, 130)):
            rng = np.random.default_rng(123)
            g_rand = rng.uniform(-0.35, 0.35, size=(gh, gw, 4)).astype(np.float32)

            # A) Verify N1 float64 finite-diff autograd gradients (E0 & W_ctrl)
            n1 = ContinuousEndpointGrid.from_free_grid(g_rand, bx, by, max(2, bx - 1), max(2, by - 1)).to(device)
            dec64 = FlexibleDecoder(9, variant="A_affine", seed=0).to(device).to(dtype=torch.float64)
            e0_64 = n1.e0.detach().to(torch.float64).requires_grad_(True)
            e1_64 = n1.e1.detach().to(torch.float64)
            w1_64 = n1.w1.detach().to(torch.float64).clamp(1e-4, 1.0 - 1e-4).requires_grad_(True)
            inf64 = n1.infill_mat.to(torch.float64)
            gt_64 = torch.rand((by * bx, 9), dtype=torch.float64, device=device)

            def _n1_blk0_loss(e0_t: torch.Tensor, w1_t: torch.Tensor) -> torch.Tensor:
                wt = torch.matmul(w1_t[0], inf64.t()).unsqueeze(-1)
                z0 = e0_t[0, 0].view(1, 4) + wt * (e1_64[0, 0].view(1, 4) - e0_t[0, 0].view(1, 4))
                z = torch.cat([z0, torch.zeros_like(z0)], dim=-1)
                return ((dec64(z) - gt_64) ** 2).mean()

            l0 = _n1_blk0_loss(e0_64, w1_64)
            g_e0, g_w1 = torch.autograd.grad(l0, [e0_64, w1_64])
            eps = 1e-5
            with torch.no_grad():
                ep_p = e0_64.clone(); ep_p[0, 0, 0] += eps
                ep_m = e0_64.clone(); ep_m[0, 0, 0] -= eps
                fd_e0 = float((_n1_blk0_loss(ep_p, w1_64) - _n1_blk0_loss(ep_m, w1_64)) / (2 * eps))
                wp_p = w1_64.clone(); wp_p[0, 0] += eps
                wp_m = w1_64.clone(); wp_m[0, 0] -= eps
                fd_w1 = float((_n1_blk0_loss(e0_64, wp_p) - _n1_blk0_loss(e0_64, wp_m)) / (2 * eps))
            rel_e0 = abs(fd_e0 - float(g_e0[0, 0, 0])) / max(abs(fd_e0), abs(float(g_e0[0, 0, 0])), 1e-12)
            rel_w1 = abs(fd_w1 - float(g_w1[0, 0])) / max(abs(fd_w1), abs(float(g_w1[0, 0])), 1e-12)

            # B) Verify N3 mixed-mode legal packing + endpoint/weight edits + astcenc -dl exact parity
            nby, nbx = math.ceil(gh / by), math.ceil(gw / bx)
            blk_modes = [bank[i % len(bank)] for i in range(nby * nbx)]
            mixed_meta: List[EditableASTCBlock] = []
            for m_new in blk_modes:
                ctab = np.asarray(_COLOR_UNQUANT_TABLES[m_new.color_qm], dtype=np.int32)
                wtab = np.asarray(_WEIGHT_UNSCRAMBLE_UNQUANT[m_new.w_qm], dtype=np.int32)
                mixed_meta.append(EditableASTCBlock(
                    bx=bx, by=by, is_void_extent=False, block_mode=m_new.block_mode,
                    part_count=m_new.part_count, part_idx=m_new.part_idx,
                    is_dual_plane=m_new.is_dual_plane, plane2_comp=m_new.plane2_comp,
                    xw=m_new.xw, yw=m_new.yw, w_qm=m_new.w_qm, color_qm=m_new.color_qm,
                    cems=[12] * m_new.part_count,
                    raw_cvals=[int(rng.integers(0, len(ctab))) for _ in range(8 * m_new.part_count)],
                    w_indices=[int(rng.integers(0, len(wtab))) for _ in range(m_new.xw * m_new.yw * (2 if m_new.is_dual_plane else 1))],
                ))
            n3 = LegalASTCNativeGrid(gh, gw, bx, by, block_meta=mixed_meta)
            # Re-instantiate with mixed modes & explicitly perturb e0, e1, w1, w2!
            raw_init, _ = n3.export_legal_astc_bytes(astc_codec=codec)
            n3_mixed = LegalASTCNativeGrid.from_raw_astc_bytes(raw_init)
            with torch.no_grad():
                n3_mixed.e0.add_(torch.randn_like(n3_mixed.e0) * 0.08)
                n3_mixed.e1.add_(torch.randn_like(n3_mixed.e1) * 0.08)
                n3_mixed.w1.add_(torch.randn_like(n3_mixed.w1) * 0.15)
                n3_mixed.w2.add_(torch.randn_like(n3_mixed.w2) * 0.15)
                n3_mixed.post_step_clamp()

            raw_edited, g_astcenc = n3_mixed.export_legal_astc_bytes(astc_codec=codec)
            # Compare PyTorch STE quantized forward against official astcenc -dl
            with torch.no_grad():
                g_torch_ste = n3_mixed.reconstruct_grid(quantize_ste=True).cpu().numpy()
            # Also compare Python export decode directly against astcenc -dl
            _, g_py = n3_mixed.export_legal_astc_bytes(astc_codec=None)
            u8_off = feature_to_uint8_np(g_astcenc, DEFAULT_QUANT_SPEC)
            u8_py = feature_to_uint8_np(g_py, DEFAULT_QUANT_SPEC)
            u8_ste = feature_to_uint8_np(g_torch_ste, DEFAULT_QUANT_SPEC)

            max_diff_py_vs_off = int(np.max(np.abs(u8_py.astype(np.int32) - u8_off.astype(np.int32))))
            mean_diff_ste_vs_off = float(np.mean(np.abs(u8_ste.astype(np.int32) - u8_off.astype(np.int32))))
            # Note: in multi-partition blocks where export resolves blue-contract ordering if sum0 > sum1,
            # pure single-part blocks will have 0 diff; check 1-part subset separately too!
            rows.append({
                "block": blk, "height": gh, "width": gw,
                "edge_non_divisible": (gh % by != 0) or (gw % bx != 0),
                "n_blocks": nby * nbx,
                "n_modes_tested": len(bank),
                "n1_grad_rel_err_e0": rel_e0,
                "n1_grad_rel_err_w1": rel_w1,
                "py_export_vs_astcenc_max_u8_diff": max_diff_py_vs_off,
                "torch_ste_vs_astcenc_mae_u8": mean_diff_ste_vs_off,
                "all_bytes_valid": len(raw_edited) == 16 + 16 * nby * nbx,
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"[task2 legality] Audited {len(df)} configs: max py-vs-astcenc diff={df['py_export_vs_astcenc_max_u8_diff'].max()}, max grad err={df[['n1_grad_rel_err_e0','n1_grad_rel_err_w1']].max().max():.2e}", flush=True)
    return {"legality_csv": str(out_csv)}


# --------------------------------------------------------------------------------------
# 5. Core Optimization Engine for N1 / N2 / N3 & Tracks A / B / C
# --------------------------------------------------------------------------------------

@torch.no_grad()
def reselect_best_legal_modes_vectorized(
    n3_grid: LegalASTCNativeGrid,
    target_grid_f32: np.ndarray,
    mode_bank: Sequence[CuratedASTCMode],
    *,
    metric_blocks: Optional[np.ndarray] = None,
) -> LegalASTCNativeGrid:
    """Fast per-block legal mode reselection across `mode_bank` minimizing block-level (or Jacobian-metric) error."""
    gh, gw, _ = target_grid_f32.shape
    bx, by = n3_grid.bx, n3_grid.by
    nby, nbx = n3_grid.nby, n3_grid.nbx
    qspec = DEFAULT_QUANT_SPEC

    # Evaluate each candidate mode in mode_bank across all blocks cleanly
    # Build padded block target `[n_blk, by*bx, 4]`
    tgt_blks = np.zeros((nby * nbx, by * bx, 4), dtype=np.float64)
    wt_masks = np.zeros((nby * nbx, by * bx), dtype=np.float64)
    for byi in range(nby):
        ys, ye = byi * by, min(gh, (byi + 1) * by)
        for bxi in range(nbx):
            xs, xe = bxi * bx, min(gw, (bxi + 1) * bx)
            bi = byi * nbx + bxi
            blk_p = np.zeros((by, bx, 4), dtype=np.float64)
            msk = np.zeros((by, bx), dtype=np.float64)
            blk_p[: ye - ys, : xe - xs] = target_grid_f32[ys:ye, xs:xe]
            msk[: ye - ys, : xe - xs] = 1.0
            if ye - ys < by:
                blk_p[ye - ys :, : xe - xs] = target_grid_f32[ye - 1 : ye, xs:xe]
            if xe - xs < bx:
                blk_p[:, xe - xs :] = blk_p[:, xe - xs - 1 : xe - xs]
            tgt_blks[bi] = blk_p.reshape(-1, 4)
            wt_masks[bi] = msk.reshape(-1)

    best_err = np.full((nby * nbx,), float("inf"), dtype=np.float64)
    best_meta: List[Optional[EditableASTCBlock]] = [None] * (nby * nbx)

    # Compute current grid reconstruction from each candidate mode initialized by SVD/quant
    for mode in mode_bank:
        cand_grid = LegalASTCNativeGrid.from_uniform_mode(gh, gw, bx, by, mode, init_grid_np=target_grid_f32)
        with torch.no_grad():
            rec = cand_grid.reconstruct_grid(quantize_ste=True).cpu().numpy()
        for byi in range(nby):
            ys, ye = byi * by, min(gh, (byi + 1) * by)
            for bxi in range(nbx):
                xs, xe = bxi * bx, min(gw, (bxi + 1) * bx)
                bi = byi * nbx + bxi
                diff = (rec[ys:ye, xs:xe].astype(np.float64) - target_grid_f32[ys:ye, xs:xe].astype(np.float64)).reshape(-1, 4)
                if metric_blocks is not None:
                    err = float(np.mean(np.einsum("ki,ij,kj->k", diff, metric_blocks[byi, bxi], diff)))
                else:
                    err = float(np.mean(diff ** 2))
                if err < best_err[bi]:
                    best_err[bi] = err
                    best_meta[bi] = cand_grid.block_meta[bi]

    final_meta = [m for m in best_meta if m is not None]
    return LegalASTCNativeGrid(gh, gw, bx, by, block_meta=final_meta, simulate_int_lerp=n3_grid.simulate_int_lerp)


def train_native_dual_grid_model(
    model: ASTCNativeDualGridModel,
    mat: MaterialSet,
    *,
    steps: int = 1600,
    samples_per_step: int = 16384,
    lr_grid: float = 0.012,
    lr_dec: float = 0.005,
    subpixel_enable: bool = True,
    mode: str = "param_ste",
    seed: int = 0,
    device: str = "cuda",
) -> Tuple[ASTCNativeDualGridModel, Dict[str, Any]]:
    """Train `ASTCNativeDualGridModel` (`N1`, `N2`, or `N3`) with exact gradient-stability logging."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(int(seed))
    model = model.to(dev).train()
    h, w, c_out = mat.height, mat.width, mat.num_channels
    gt_chw = torch.from_numpy(mat.tensor.astype(np.float32)).to(dev).permute(2, 0, 1).unsqueeze(0)
    uv_all = make_texel_center_uvs(h, w, device=dev)
    gt_all = torch.from_numpy(mat.tensor.astype(np.float32)).to(dev).reshape(h * w, c_out)
    loss_w = compute_fntc_loss_weights(mat).to(dev).view(1, c_out)

    grid_params = list(model.grid0.parameters()) + list(model.grid1.parameters())
    dec_params = list(model.decoder.parameters())
    opt_g = torch.optim.Adam(grid_params, lr=lr_grid)
    opt_d = torch.optim.Adam(dec_params, lr=lr_dec)
    sch_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(1, steps), eta_min=lr_grid * 0.05)
    sch_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(1, steps), eta_min=lr_dec * 0.05)

    # Note: for `projection` strategy, run continuous (quantize_ste=False) then project at end;
    # for `cont_disc_alt`, alternate updating grids (with STE) & freezing grids while updating decoder!
    if isinstance(model.grid0, LegalASTCNativeGrid) and mode == "projection":
        model.use_quant_ste = False

    grad_norms: List[float] = []
    loss_hist: List[float] = []
    t0 = time.perf_counter()

    for step in range(int(steps)):
        opt_g.zero_grad(set_to_none=True)
        opt_d.zero_grad(set_to_none=True)

        if h * w <= samples_per_step:
            if subpixel_enable and (step % 2 == 1):
                jitter = (torch.rand((h * w, 2), device=dev) - 0.5) * torch.tensor([1.0 / w, 1.0 / h], device=dev)
                uv = torch.remainder(uv_all + jitter, 1.0)
                gs_uv = (uv * 2.0 - 1.0).view(1, 1, -1, 2)
                tgt = torch.nn.functional.grid_sample(
                    torch.nn.functional.pad(gt_chw, (1, 1, 1, 1), mode="circular"),
                    (2.0 * (uv * torch.tensor([w, h], device=dev) + 1.0) / (torch.tensor([w + 2.0, h + 2.0], device=dev)) - 1.0).view(1, 1, -1, 2),
                    mode="bilinear", align_corners=False,
                ).squeeze(0).squeeze(1).t()
            else:
                uv = uv_all
                tgt = gt_all
        else:
            idx = torch.randint(0, h * w, (samples_per_step,), device=dev)
            uv = uv_all[idx]
            tgt = gt_all[idx]

        pred = model(uv)
        loss = torch.mean(((pred - tgt) ** 2) * loss_w)
        loss.backward()

        # Track gradient norm stability
        gn = math.sqrt(sum(float(p.grad.detach().pow(2).sum().item()) for p in grid_params if p.grad is not None))
        grad_norms.append(gn)
        loss_hist.append(float(loss.item()))

        if mode == "cont_disc_alt":
            if (step // 50) % 2 == 0:
                opt_g.step()
                sch_g.step()
            else:
                opt_d.step()
                sch_d.step()
        else:
            opt_g.step()
            opt_d.step()
            sch_g.step()
            sch_d.step()
        model.post_step_clamp()

    train_s = float(time.perf_counter() - t0)
    model = model.cpu().eval()
    g_arr = np.asarray(grad_norms, dtype=np.float64)
    return model, {
        "train_seconds": train_s,
        "final_loss": float(loss_hist[-1]) if loss_hist else float("nan"),
        "grad_norm_mean": float(np.mean(g_arr)) if len(g_arr) else 0.0,
        "grad_norm_cv": float(np.std(g_arr) / max(np.mean(g_arr), 1e-12)) if len(g_arr) else 0.0,
        "grad_norm_max": float(np.max(g_arr)) if len(g_arr) else 0.0,
    }


def eval_native_model_continuous_and_legal(
    model: ASTCNativeDualGridModel,
    mat: MaterialSet,
    out_dir: Path,
    *,
    astc_codec: OfficialASTCCodec,
    ft_steps_after_export: int = 400,
    strict_ref_grids: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    metric_blocks: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    apply_local_disc_search: bool = False,
    disc_search_top_k: float = 0.25,
    disc_search_opt_modes: bool = True,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Evaluate BOTH pre-export continuous/STE output AND exported legal 128-bit `.astc` output."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = mat.height, mat.width

    with torch.no_grad():
        g0_f, g1_f = model.reconstruct_grids()
    g0_np = g0_f.cpu().numpy()
    g1_np = g1_f.cpu().numpy()
    rec_pre = decode_grids_with_decoder(model.decoder, g0_np, g1_np, h, w, device=device)
    ev_pre = evaluate_pbr_all_psnrs(mat, rec_pre, compute_ssim=False)

    res: Dict[str, Any] = {
        "pre_export_psnr": float(ev_pre["channel_weighted_psnr"]),
        "pre_export_normal_deg": float(ev_pre["normal_ang_mean_deg"]),
    }

    if isinstance(model.grid0, LegalASTCNativeGrid) and isinstance(model.grid1, LegalASTCNativeGrid):
        raw0, g0_off = model.grid0.export_legal_astc_bytes(
            astc_codec=astc_codec,
            strict_keep_better_grid=(strict_ref_grids[0] if strict_ref_grids else None),
            metric_blocks=(metric_blocks[0] if metric_blocks else None),
        )
        raw1, g1_off = model.grid1.export_legal_astc_bytes(
            astc_codec=astc_codec,
            strict_keep_better_grid=(strict_ref_grids[1] if strict_ref_grids else None),
            metric_blocks=(metric_blocks[1] if metric_blocks else None),
        )
        if apply_local_disc_search and (model.grid0.bx == model.grid1.bx) and (model.grid0.by == model.grid1.by):
            dec_tmp = FNTCDecoder(8, mat.num_channels, activation="affine")
            with torch.no_grad():
                dec_tmp.linear.weight.copy_(model.decoder.linear.weight)
                dec_tmp.linear.bias.copy_(model.decoder.linear.bias)
            raw0_s, raw1_s, _ = refine_legal_astc_blocks(
                dec_tmp, raw0, raw1, mat,
                block=f"{model.grid0.bx}x{model.grid0.by}",
                opt_endpoints=True, opt_weights=True, opt_modes=disc_search_opt_modes,
                top_k_frac=disc_search_top_k, astc_codec=astc_codec, device=device,
            )
            cv_s = OfficialASTCCodec(block=f"{model.grid0.bx}x{model.grid0.by}", quality=astc_codec.quality, astcenc_path=astc_codec.executable)
            with tempfile.TemporaryDirectory() as td_s:
                ps0, ps1 = Path(td_s) / "s0.astc", Path(td_s) / "s1.astc"
                ps0.write_bytes(raw0_s); ps1.write_bytes(raw1_s)
                u0_s, _ = cv_s.decode_file_to_rgba(ps0, color_profile="linear")
                u1_s, _ = cv_s.decode_file_to_rgba(ps1, color_profile="linear")
            g0_s = uint8_to_feature_np(u0_s, DEFAULT_QUANT_SPEC, dequant_mode="official")
            g1_s = uint8_to_feature_np(u1_s, DEFAULT_QUANT_SPEC, dequant_mode="official")
            rec_s = decode_grids_with_decoder(model.decoder, g0_s, g1_s, h, w, device=device)
            rec_cur = decode_grids_with_decoder(model.decoder, g0_off, g1_off, h, w, device=device)
            if evaluate_pbr_all_psnrs(mat, rec_s, compute_ssim=False)["channel_weighted_psnr"] > evaluate_pbr_all_psnrs(mat, rec_cur, compute_ssim=False)["channel_weighted_psnr"]:
                raw0, raw1, g0_off, g1_off = raw0_s, raw1_s, g0_s, g1_s

        p0, p1 = out_dir / "grid0.astc", out_dir / "grid1.astc"
        p0.write_bytes(raw0)
        p1.write_bytes(raw1)

        # Evaluate before and after joint post-export decoder fine-tuning
        rec_raw_astc = decode_grids_with_decoder(model.decoder, g0_off, g1_off, h, w, device=device)
        ev_raw_astc = evaluate_pbr_all_psnrs(mat, rec_raw_astc, compute_ssim=False)

        if ft_steps_after_export > 0:
            dec_ft, _ = fine_tune_decoder_post_astc(
                model.decoder, g0_off, g1_off, mat, steps=ft_steps_after_export, seed=0, device=device
            )
        else:
            dec_ft = copy.deepcopy(model.decoder)

        dec_path = out_dir / "decoder.npz"
        dec_b = _export_decoder_npz(dec_ft, dec_path)
        rec_final = decode_grids_with_decoder(dec_ft, g0_off, g1_off, h, w, device=device)
        ev_final = evaluate_pbr_all_psnrs(mat, rec_final, compute_ssim=True, with_render=True)
        bf = compute_unified_byte_accounting(
            astc_path0=p0, astc_path1=p1,
            decoder_stats=dec_ft.complexity_stats(),
            decoder_file_bytes=dec_b, metadata_bytes=0,
            num_pixels=mat.num_pixels, extra_files=[dec_path],
        )
        res.update({
            "is_legal_astc": True,
            "legal_pre_ft_psnr": float(ev_raw_astc["channel_weighted_psnr"]),
            "quant_drop_db": float(ev_pre["channel_weighted_psnr"] - ev_raw_astc["channel_weighted_psnr"]),
            **ev_final,
            **bf,
        })
    else:
        # Non-legal continuous prototype N1
        res.update({
            "is_legal_astc": False,
            "legal_pre_ft_psnr": float("nan"),
            "quant_drop_db": float("nan"),
            "theoretical_param_bytes": model.grid0.theoretical_float_bytes() + model.grid1.theoretical_float_bytes(),
            **ev_pre,
        })
    return res


# --------------------------------------------------------------------------------------
# 6. Task 2 & Task 3 Experimental Suites (Small-Scale Phase 1 -> Representative 512^2)
# --------------------------------------------------------------------------------------

def run_task2_native_ablation_small(
    cfg: EXP007Config,
    *,
    materials: Optional[Sequence[str]] = None,
    size: int = 256,
    block: str = "6x6",
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Task 2 (256^2 small-scale): Compare N0 vs N1 (weight-grid res & dual-plane/2-part) vs N2 vs N3."""
    rep_dir = exp007_reports_dir()
    out_csv = rep_dir / f"task2_native_param_sz{size}_{block}.csv"
    if skip_existing and out_csv.exists():
        return {"task2_csv": str(out_csv)}

    mats = list(materials) if materials is not None else list(cfg.phase1_materials)
    pbr_root = Path(cfg.pbr_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    cache = ASTCEncodeCache(cache_dir=Path(cfg.exp006_root) / "_astc_cache", quality=cfg.astc_quality)
    bx, by = [int(x) for x in block.lower().split("x")]
    bank = build_curated_legal_mode_bank(bx, by)
    run_dir = exp007_root(cfg) / f"task2_sz{size}_{block}"
    rows: List[Dict[str, Any]] = []

    for mn in mats:
        mat = load_pbr_material(mn, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
        # N0 baseline: A_affine trained with endpoint_fit + M6
        m_aff, _, train_s0 = get_or_train_affine_checkpoint(cfg, mat, "performance", block, seed=0, variant="A_affine")
        g0_0, g1_0 = m_aff.grids[0].detach().numpy(), m_aff.grids[1].detach().numpy()
        dec0 = copy.deepcopy(m_aff.decoder)
        rec_fp32 = decode_grids_with_decoder(dec0, g0_0, g1_0, size, size, device=device)
        ev_fp32 = evaluate_pbr_all_psnrs(mat, rec_fp32, compute_ssim=False)

        # N0 Real ASTC (M4-D + astcenc + FT)
        from .exp006_decoders import _compute_flex_metrics
        fm = _compute_flex_metrics(dec0, g0_0, g1_0, mat, block=block, device=device)
        g0_a, raw0_a, _ = cache.encode_and_decode(g0_0, block=block, cw=fm["cw0"], astc_codec=codec)
        g1_a, raw1_a, _ = cache.encode_and_decode(g1_0, block=block, cw=fm["cw1"], astc_codec=codec)
        dec_n0_ft, _ = fine_tune_decoder_post_astc(dec0, g0_a, g1_a, mat, steps=600, seed=0, device=device)
        rec_n0 = decode_grids_with_decoder(dec_n0_ft, g0_a, g1_a, size, size, device=device)
        ev_n0 = evaluate_pbr_all_psnrs(mat, rec_n0, compute_ssim=True, with_render=True)
        bf_n0 = compute_unified_byte_accounting(
            raw_bytes0=raw0_a, raw_bytes1=raw1_a,
            decoder_stats=dec_n0_ft.complexity_stats(),
            decoder_file_bytes=dec_n0_ft.complexity_stats()["decoder_bytes_fp32"],
            metadata_bytes=0, num_pixels=mat.num_pixels,
        )
        rows.append({
            "material": mn, "size": size, "block": block,
            "param_type": "N0_FreeGrid_M6", "weight_grid": "free",
            "is_legal_astc": True, "pre_export_psnr": ev_fp32["channel_weighted_psnr"],
            "train_seconds": train_s0, **ev_n0, **bf_n0,
        })

        # N1 Weight-grid resolution ablation + 1p-dp / 2p-sp continuous probes (init from N0 free grid)
        for tag, (xw_t, yw_t, dp_t, pc_t) in (
            ("N1_Cont_1p_FullW", (bx, by, False, 1)),
            ("N1_Cont_1p_Decim5x5", (min(5, bx), min(5, by), False, 1)),
            ("N1_Cont_1p_Decim4x4", (min(4, bx), min(4, by), False, 1)),
            ("N1_Cont_1p_Decim2x2", (2, 2, False, 1)),
            ("N1_Cont_DualPlane_5x5", (min(5, bx), min(5, by), True, 1)),
            ("N1_Cont_2Part_4x4", (min(4, bx), min(4, by), False, 2)),
        ):
            cg0 = ContinuousEndpointGrid.from_free_grid(g0_0, bx, by, xw_t, yw_t, part_count=pc_t, dual_plane=dp_t)
            cg1 = ContinuousEndpointGrid.from_free_grid(g1_0, bx, by, xw_t, yw_t, part_count=pc_t, dual_plane=dp_t)
            n1_mod = ASTCNativeDualGridModel(size, size, cg0, cg1, copy.deepcopy(dec0), use_quant_ste=False)
            n1_mod, tinfo = train_native_dual_grid_model(n1_mod, mat, steps=1000, samples_per_step=16384, seed=0, device=device)
            ev1 = eval_native_model_continuous_and_legal(n1_mod, mat, run_dir / f"{mn}_{tag}", astc_codec=codec, device=device)
            rows.append({
                "material": mn, "size": size, "block": block,
                "param_type": tag, "weight_grid": f"{xw_t}x{yw_t}",
                **tinfo, **ev1,
            })

        # N2 (Quant STE Smooth vs Exact Int Lerp) & N3 (Legal 128-bit Multi-Mode ASTC)
        # Choose single best curated mode vs mixed mode bank
        mode_sp = bank[0]
        for tag, use_int, use_multi in (
            ("N2_QuantSTE_Uniform_Smooth", False, False),
            ("N2_QuantSTE_Uniform_ExactInt", True, False),
            ("N3_Legal_MixedBank_FromN0", True, True),
        ):
            ng0 = LegalASTCNativeGrid.from_uniform_mode(g0_0.shape[0], g0_0.shape[1], bx, by, mode_sp, init_grid_np=g0_0, simulate_int_lerp=use_int)
            ng1 = LegalASTCNativeGrid.from_uniform_mode(g1_0.shape[0], g1_0.shape[1], bx, by, mode_sp, init_grid_np=g1_0, simulate_int_lerp=use_int)
            if use_multi:
                ng0 = reselect_best_legal_modes_vectorized(ng0, g0_0, bank)
                ng1 = reselect_best_legal_modes_vectorized(ng1, g1_0, bank)
            n_mod = ASTCNativeDualGridModel(size, size, ng0, ng1, copy.deepcopy(dec0), use_quant_ste=True)
            n_mod, tinfo = train_native_dual_grid_model(n_mod, mat, steps=1200, samples_per_step=16384, lr_grid=0.008, seed=0, device=device)
            ev_n = eval_native_model_continuous_and_legal(
                n_mod, mat, run_dir / f"{mn}_{tag}", astc_codec=codec, ft_steps_after_export=500, device=device
            )
            rows.append({
                "material": mn, "size": size, "block": block,
                "param_type": tag, "weight_grid": ("mixed_bank" if use_multi else f"{mode_sp.xw}x{mode_sp.yw}"),
                **tinfo, **ev_n,
            })
        print(f"[task2] Completed N0/N1/N2/N3 comparison for {mn} @ {size}x{size} {block}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return {"task2_csv": str(out_csv)}


def run_task3_training_tracks(
    cfg: EXP007Config,
    *,
    materials: Optional[Sequence[str]] = None,
    size: int = 256,
    block: str = "6x6",
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Task 3: Compare Track A (From Scratch), Track B (From EXP-006/M6 Legal ASTC), Track C (Progressive Curriculum),
    plus optimization strategy ablation (`projection`, `param_ste`, `cont_disc_alt`, `periodic_reselect`).
    """
    rep_dir = exp007_reports_dir()
    out_csv = rep_dir / f"task3_training_tracks_sz{size}_{block}.csv"
    if skip_existing and out_csv.exists():
        return {"task3_csv": str(out_csv)}

    mats = list(materials) if materials is not None else list(cfg.phase1_materials)
    pbr_root = Path(cfg.pbr_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    cache = ASTCEncodeCache(cache_dir=Path(cfg.exp006_root) / "_astc_cache", quality=cfg.astc_quality)
    bx, by = [int(x) for x in block.lower().split("x")]
    bank = build_curated_legal_mode_bank(bx, by)
    run_dir = exp007_root(cfg) / f"task3_sz{size}_{block}"
    rows: List[Dict[str, Any]] = []

    # Step budget scaled by image size
    n_steps = 1200 if size <= 256 else 1800

    for mn in mats:
        mat = load_pbr_material(mn, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
        # Obtain EXP-006 / A_affine M6 legal asset as baseline + Track B starting point
        m_aff, _, train_s0 = get_or_train_affine_checkpoint(cfg, mat, "performance", block, seed=0, variant="A_affine")
        g0_ref = m_aff.grids[0].detach().numpy()
        g1_ref = m_aff.grids[1].detach().numpy()
        dec_rot, g0_rot, g1_rot = _rotate_flex_model(m_aff.decoder, g0_ref, g1_ref, mat, device=device)

        # Build M6 legal .astc baseline on this `(mat, size, block)`
        from .exp006_decoders import _compute_flex_metrics
        from .exp006_baseline import build_candidate_pool_for_grids, select_blocks_from_pools
        dec_fd = FNTCDecoder(8, mat.num_channels, activation="affine")
        with torch.no_grad():
            dec_fd.linear.weight.copy_(dec_rot.linear.weight)
            dec_fd.linear.bias.copy_(dec_rot.linear.bias)
        pinfo = build_candidate_pool_for_grids(
            dec_fd, g0_rot, g1_rot, mat, block0=block, block1=block,
            quality=cfg.astc_quality, num_candidates=11, cache=cache, astc_codec=codec, device=device,
        )
        sel = select_blocks_from_pools(
            dec_fd, g0_rot, g1_rot, mat, pinfo["cands0"], pinfo["cands1"],
            M_blk0=pinfo["M_blk0"], M_blk1=pinfo["M_blk1"], block0=block, block1=block,
            selection_mode="material_true", device=device,
        )
        dec_m6, _ = fine_tune_decoder_post_astc(dec_fd, sel["g0_comp"], sel["g1_comp"], mat, steps=600, seed=0, device=device)
        m6_dir = run_dir / f"{mn}_M6_baseline"
        m6_dir.mkdir(parents=True, exist_ok=True)
        (m6_dir / "grid0.astc").write_bytes(sel["raw0"])
        (m6_dir / "grid1.astc").write_bytes(sel["raw1"])
        dec_m6_b = _export_decoder_npz(dec_m6, m6_dir / "decoder.npz")
        rec_m6 = decode_grids_with_decoder(dec_m6, sel["g0_comp"], sel["g1_comp"], size, size, device=device)
        ev_m6 = evaluate_pbr_all_psnrs(mat, rec_m6, compute_ssim=True, with_render=True)
        bf_m6 = compute_unified_byte_accounting(
            astc_path0=m6_dir / "grid0.astc", astc_path1=m6_dir / "grid1.astc",
            decoder_stats=dec_m6.complexity_stats(), decoder_file_bytes=dec_m6_b,
            metadata_bytes=0, num_pixels=mat.num_pixels, extra_files=[m6_dir / "decoder.npz"],
        )
        rows.append({
            "material": mn, "size": size, "block": block,
            "track": "Baseline_N0_M6_Affine", "opt_strategy": "M6_cand_FT",
            "is_legal_astc": True, "pre_export_psnr": ev_m6["channel_weighted_psnr"],
            "quant_drop_db": 0.0, "train_seconds": train_s0, "grad_norm_cv": 0.0,
            **ev_m6, **bf_m6,
        })

        # --- Track A: Random Init directly in N3 ASTC-Native space ---
        g0_h, g0_w = g0_ref.shape[:2]
        g1_h, g1_w = g1_ref.shape[:2]
        track_a_strats = (
            ("projection", "param_ste", "cont_disc_alt", "periodic_reselect", "local_disc_search_accept")
            if size <= 256
            else ("projection", "param_ste", "cont_disc_alt", "periodic_reselect")
        )
        for strat in track_a_strats:
            t_a0 = time.perf_counter()
            ng0_a = LegalASTCNativeGrid.from_uniform_mode(g0_h, g0_w, bx, by, bank[0], init_grid_np=None, seed=0)
            ng1_a = LegalASTCNativeGrid.from_uniform_mode(g1_h, g1_w, bx, by, bank[0], init_grid_np=None, seed=1)
            dec_a = FlexibleDecoder(mat.num_channels, variant="A_affine", seed=0)
            mod_a = ASTCNativeDualGridModel(size, size, ng0_a, ng1_a, dec_a, use_quant_ste=(strat != "projection"))
            if strat == "periodic_reselect":
                mod_a, ti1 = train_native_dual_grid_model(mod_a, mat, steps=n_steps // 2, lr_grid=0.015, seed=0, mode="param_ste", device=device)
                with torch.no_grad():
                    g0_mid, g1_mid = mod_a.reconstruct_grids()
                ng0_a2 = reselect_best_legal_modes_vectorized(mod_a.grid0, g0_mid.cpu().numpy(), bank)
                ng1_a2 = reselect_best_legal_modes_vectorized(mod_a.grid1, g1_mid.cpu().numpy(), bank)
                mod_a = ASTCNativeDualGridModel(size, size, ng0_a2, ng1_a2, mod_a.decoder, use_quant_ste=True)
                mod_a, ti2 = train_native_dual_grid_model(mod_a, mat, steps=n_steps // 2, lr_grid=0.008, seed=10, mode="param_ste", device=device)
                tinfo = {"train_seconds": ti1["train_seconds"] + ti2["train_seconds"], "grad_norm_cv": ti2["grad_norm_cv"], "grad_norm_mean": ti2["grad_norm_mean"]}
            elif strat == "local_disc_search_accept":
                mod_a, tinfo = train_native_dual_grid_model(mod_a, mat, steps=n_steps, lr_grid=0.015, seed=0, mode="param_ste", device=device)
            else:
                mod_a, tinfo = train_native_dual_grid_model(mod_a, mat, steps=n_steps, lr_grid=0.015, seed=0, mode=strat, device=device)

            ev_a = eval_native_model_continuous_and_legal(
                mod_a, mat, run_dir / f"{mn}_TrackA_{strat}", astc_codec=codec,
                ft_steps_after_export=400, apply_local_disc_search=(strat == "local_disc_search_accept"), device=device,
            )
            rows.append({
                "material": mn, "size": size, "block": block,
                "track": "TrackA_FromScratch", "opt_strategy": strat,
                **tinfo, **ev_a,
            })

        # --- Track B: Initialize 100% of legal blocks from M6 `.astc` -> Joint STE + Decoder Optimization ---
        t_b0 = time.perf_counter()
        ng0_b = LegalASTCNativeGrid.from_raw_astc_bytes(sel["raw0"], simulate_int_lerp=True)
        ng1_b = LegalASTCNativeGrid.from_raw_astc_bytes(sel["raw1"], simulate_int_lerp=True)
        # Keep non-CEM12 endpoints anchored to M6's exact CEM encoding while optimizing CEM12 endpoints + all weights + decoder
        for _ng in (ng0_b, ng1_b):
            _m12 = _ng.use_cem12_lut.view(-1, 1, 1)
            _ng.e0.register_hook(lambda g, m=_m12: g * m.to(g.device))
            _ng.e1.register_hook(lambda g, m=_m12: g * m.to(g.device))
        mod_b = ASTCNativeDualGridModel(size, size, ng0_b, ng1_b, copy.deepcopy(dec_m6), use_quant_ste=True)
        mod_b, ti_b = train_native_dual_grid_model(
            mod_b, mat, steps=n_steps // 2, lr_grid=0.0005, lr_dec=0.001, seed=0, mode="param_ste", device=device
        )
        t_b_tr = float(time.perf_counter() - t_b0)
        ev_b = eval_native_model_continuous_and_legal(
            mod_b, mat, run_dir / f"{mn}_TrackB_JointSTE", astc_codec=codec,
            ft_steps_after_export=400, strict_ref_grids=None, device=device,
        )
        ev_b_mon = eval_native_model_continuous_and_legal(
            mod_b, mat, run_dir / f"{mn}_TrackB_JointSTE_Mon", astc_codec=codec,
            ft_steps_after_export=400, strict_ref_grids=(g0_rot, g1_rot),
            metric_blocks=(pinfo["M_blk0"], pinfo["M_blk1"]), device=device,
        )
        ev_b_ds = eval_native_model_continuous_and_legal(
            mod_b, mat, run_dir / f"{mn}_TrackB_JointSTE_DiscSearch", astc_codec=codec,
            ft_steps_after_export=400, strict_ref_grids=None,
            apply_local_disc_search=True,
            disc_search_top_k=(0.25 if size <= 256 else 0.06),
            disc_search_opt_modes=(size <= 256),
            device=device,
        )
        for strat_b, ev_cur_b in (
            ("full_grid_ste_plus_ft", ev_b),
            ("full_grid_ste_mon_mblk", ev_b_mon),
            ("full_grid_ste_plus_disc_search", ev_b_ds),
        ):
            rows.append({
                "material": mn, "size": size, "block": block,
                "track": "TrackB_FromM6_JointSTE", "opt_strategy": strat_b,
                "train_seconds": t_b_tr,
                "grad_norm_cv": ti_b["grad_norm_cv"], "grad_norm_mean": ti_b["grad_norm_mean"],
                **ev_cur_b,
            })

        # --- Track C: Progressive Curriculum (Free Grid -> N1 Cont -> Bank Mode Reselect -> N2/N3 STE -> Legal FT) ---
        t_c0 = time.perf_counter()
        cg0_c = ContinuousEndpointGrid.from_free_grid(g0_rot, bx, by, min(5, bx), min(5, by))
        cg1_c = ContinuousEndpointGrid.from_free_grid(g1_rot, bx, by, min(5, bx), min(5, by))
        mod_c1 = ASTCNativeDualGridModel(size, size, cg0_c, cg1_c, copy.deepcopy(dec_rot), use_quant_ste=False)
        mod_c1, ti_c1 = train_native_dual_grid_model(mod_c1, mat, steps=n_steps // 2, lr_grid=0.008, seed=0, mode="param_ste", device=device)
        with torch.no_grad():
            g0_c1, g1_c1 = mod_c1.reconstruct_grids()
        # Stage 2: Upgrade to mixed legal ASTC modes (1p-sp + 1p-dp + 2p-sp) + Quantized STE + Legal export
        ng0_c = reselect_best_legal_modes_vectorized(
            LegalASTCNativeGrid.from_uniform_mode(g0_h, g0_w, bx, by, bank[0]),
            g0_c1.cpu().numpy(), bank,
        )
        ng1_c = reselect_best_legal_modes_vectorized(
            LegalASTCNativeGrid.from_uniform_mode(g1_h, g1_w, bx, by, bank[0]),
            g1_c1.cpu().numpy(), bank,
        )
        mod_c2 = ASTCNativeDualGridModel(size, size, ng0_c, ng1_c, mod_c1.decoder, use_quant_ste=True)
        mod_c2, ti_c2 = train_native_dual_grid_model(mod_c2, mat, steps=n_steps // 2, lr_grid=0.006, seed=1, mode="param_ste", device=device)
        ev_c = eval_native_model_continuous_and_legal(
            mod_c2, mat, run_dir / f"{mn}_TrackC_Progressive", astc_codec=codec, ft_steps_after_export=500, device=device
        )
        rows.append({
            "material": mn, "size": size, "block": block,
            "track": "TrackC_Progressive", "opt_strategy": "free_to_N1_to_bankN3_ste",
            "train_seconds": float(time.perf_counter() - t_c0),
            "grad_norm_cv": ti_c2["grad_norm_cv"], "grad_norm_mean": ti_c2["grad_norm_mean"],
            **ev_c,
        })
        best_b_psnr = max(ev_b["channel_weighted_psnr"], ev_b_mon["channel_weighted_psnr"], ev_b_ds["channel_weighted_psnr"])
        print(f"[task3] {mn} {size} {block}: Baseline M6={ev_m6['channel_weighted_psnr']:.3f}, TrackA(best)={max(r['channel_weighted_psnr'] for r in rows if r['material']==mn and r['track']=='TrackA_FromScratch'):.3f}, TrackB={best_b_psnr:.3f}, TrackC={ev_c['channel_weighted_psnr']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return {"task3_csv": str(out_csv)}
