"""EXP-006 Task 5: Direct Legal 128-bit ASTC Block Parameter Optimization & Prototype Reference."""

from __future__ import annotations

import copy
import math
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
)
from .codecs.astc_codec import ASTCHeader, OfficialASTCCodec
from .codecs.astc_inspector import (
    _BTQ_COUNTS,
    _COLOR_UNQUANT_TABLES,
    _ISE_SIZES,
    _QUANT_MODE_TABLE,
    _QUINTS_OF_INTEGER,
    _TRITS_OF_INTEGER,
    _WEIGHT_UNSCRAMBLE_UNQUANT,
    assemble_astc_bytes,
    decode_block_mode_2d,
    decode_ise,
    extract_astc_block_payloads,
    get_decimation_table_2d,
    get_ise_sequence_bitcount,
    get_partition_map_2d,
    parse_astc_block_128bit,
    unpack_ldr_endpoints,
)
from .data.pbr import MaterialSet, load_pbr_material
from .exp006_baseline import (
    ASTCEncodeCache,
    EXP006Config,
    build_candidate_pool_for_grids,
    compute_unified_byte_accounting,
    evaluate_pbr_all_psnrs,
    get_or_train_m0_checkpoint,
    get_or_train_m2_checkpoint,
    select_blocks_from_pools,
)
from .models.fntc import (
    DEFAULT_QUANT_SPEC,
    FNTCDecoder,
    _export_decoder_npz,
    make_texel_center_uvs,
    sample_bilinear_repeat,
    uint8_to_feature_np,
)


# --------------------------------------------------------------------------------------
# 1. Exact BISE Encoder + Editable 128-bit ASTC Block Parser & Repacker (§7.2)
# --------------------------------------------------------------------------------------

def _build_tq_inverse_tables() -> Tuple[Dict[Tuple[int, Tuple[int, ...]], int], Dict[Tuple[int, Tuple[int, ...]], int]]:
    """Build exact inverse trit/quint byte lookup tables handling partial final groups (`rem = 1..5 / 1..3`)."""
    tbits = (2, 2, 1, 2, 1)
    tshift = (0, 2, 4, 5, 7)
    trit_inv: Dict[Tuple[int, Tuple[int, ...]], int] = {}
    for rem in range(1, 6):
        used_bits = tshift[rem - 1] + tbits[rem - 1]
        max_b = 1 << used_bits
        for b in range(max_b):
            tup = _TRITS_OF_INTEGER[b][:rem]
            key = (rem, tup)
            if key not in trit_inv:
                trit_inv[key] = b

    qbits = (3, 2, 2)
    qshift = (0, 3, 5)
    quint_inv: Dict[Tuple[int, Tuple[int, ...]], int] = {}
    for rem in range(1, 4):
        used_bits = qshift[rem - 1] + qbits[rem - 1]
        max_b = 1 << used_bits
        for b in range(max_b):
            tup = _QUINTS_OF_INTEGER[b][:rem]
            key = (rem, tup)
            if key not in quint_inv:
                quint_inv[key] = b
    return trit_inv, quint_inv


_TRIT_INV_TABLE, _QUINT_INV_TABLE = _build_tq_inverse_tables()


def _write_bits(buf: bytearray, val: int, bitcount: int, bitoffset: int) -> None:
    for k in range(bitcount):
        pos = bitoffset + k
        if (val >> k) & 1:
            buf[pos >> 3] |= 1 << (pos & 7)
        else:
            buf[pos >> 3] &= ~(1 << (pos & 7))


def _write_bits_reversed(buf: bytearray, val: int, bitcount: int, rev_bitoffset: int) -> None:
    """Write bit `k` of `val` into `buf` at physical bit `127 - (rev_bitoffset + k)`."""
    for k in range(bitcount):
        phys = 127 - (rev_bitoffset + k)
        if (val >> k) & 1:
            buf[phys >> 3] |= 1 << (phys & 7)
        else:
            buf[phys >> 3] &= ~(1 << (phys & 7))


def encode_ise(quant_level: int, values: Sequence[int]) -> bytes:
    """Exact bit-exact inverse of `decode_ise` for all 21 ASTC quant levels (0..20)."""
    count = len(values)
    bits, trits, quints = _BTQ_COUNTS[quant_level]
    total_bits = get_ise_sequence_bitcount(count, quant_level)
    out = bytearray((total_bits + 7) // 8 + 4)

    tbits = (2, 2, 1, 2, 1)
    tshift = (0, 2, 4, 5, 7)
    qbits = (3, 2, 2)
    qshift = (0, 3, 5)
    mask_low = (1 << bits) - 1

    bit_offset = 0
    if trits:
        nblk = (count + 4) // 5
        for bi in range(nblk):
            s = 5 * bi
            rem = min(5, count - s)
            tup = tuple((int(values[s + j]) >> bits) % 3 for j in range(rem))
            T = _TRIT_INV_TABLE[(rem, tup)]
            for j in range(rem):
                v = int(values[s + j])
                _write_bits(out, v & mask_low, bits, bit_offset)
                bit_offset += bits
                td = (T >> tshift[j]) & ((1 << tbits[j]) - 1)
                _write_bits(out, td, tbits[j], bit_offset)
                bit_offset += tbits[j]
    elif quints:
        nblk = (count + 2) // 3
        for bi in range(nblk):
            s = 3 * bi
            rem = min(3, count - s)
            tup = tuple((int(values[s + j]) >> bits) % 5 for j in range(rem))
            Q = _QUINT_INV_TABLE[(rem, tup)]
            for j in range(rem):
                v = int(values[s + j])
                _write_bits(out, v & mask_low, bits, bit_offset)
                bit_offset += bits
                qd = (Q >> qshift[j]) & ((1 << qbits[j]) - 1)
                _write_bits(out, qd, qbits[j], bit_offset)
                bit_offset += qbits[j]
    else:
        for v in values:
            _write_bits(out, int(v) & mask_low, bits, bit_offset)
            bit_offset += bits

    return bytes(out[: (total_bits + 7) // 8])


@dataclass
class EditableASTCBlock:
    """Complete legal physical parameter representation of a single 128-bit ASTC block."""

    bx: int
    by: int
    is_void_extent: bool
    block_mode: int
    part_count: int
    part_idx: int
    is_dual_plane: bool
    plane2_comp: int
    xw: int
    yw: int
    w_qm: int
    color_qm: int
    cems: List[int]
    raw_cvals: List[int]    # quantized color ISE indices [0..color_quant_levels-1]
    w_indices: List[int]    # quantized weight ISE indices [0..weight_quant_levels-1]
    void_rgba_u8: Optional[List[int]] = None
    orig_bytes: Optional[bytes] = None
    use_baseclass0: bool = True


def parse_editable_block_128bit(pcb: bytes, bx: int, by: int) -> Optional[EditableASTCBlock]:
    """Parse a 128-bit ASTC block into its exact mutable ISE symbols `(raw_cvals, w_indices)`."""
    from .codecs.astc_inspector import _BITREV8, _read_bits

    block_mode = _read_bits(pcb, 11, 0)
    if (block_mode & 0x1FF) == 0x1FC:
        is_fp16 = bool(block_mode & 0x200)
        if is_fp16:
            return None
        c_u16 = [pcb[8 + 2 * i] | (pcb[9 + 2 * i] << 8) for i in range(4)]
        c_u8 = [(x >> 8) & 0xFF for x in c_u16]
        return EditableASTCBlock(
            bx=bx, by=by, is_void_extent=True, block_mode=block_mode,
            part_count=1, part_idx=0, is_dual_plane=False, plane2_comp=-1,
            xw=0, yw=0, w_qm=0, color_qm=20, cems=[], raw_cvals=[], w_indices=[],
            void_rgba_u8=c_u8, orig_bytes=pcb,
        )

    bm = decode_block_mode_2d(block_mode)
    if bm is None:
        return None
    xw, yw = bm["x_weights"], bm["y_weights"]
    is_dp = bm["is_dual_plane"]
    w_qm = bm["weight_quant_method"]
    w_count = bm["weight_count"]
    real_w_count = 2 * w_count if is_dp else w_count
    w_bits = bm["weight_bits"]

    part_count = _read_bits(pcb, 2, 11) + 1
    if is_dp and part_count == 4:
        return None

    below_weights_pos = 128 - w_bits
    cems = [0] * part_count
    use_baseclass0 = True
    if part_count == 1:
        cems[0] = _read_bits(pcb, 4, 13)
        part_idx = 0
        encoded_type_high_sz = 0
    else:
        encoded_type_high_sz = 3 * part_count - 4
        below_weights_pos -= encoded_type_high_sz
        encoded_type = _read_bits(pcb, 6, 23) | (_read_bits(pcb, encoded_type_high_sz, below_weights_pos) << 6)
        baseclass = encoded_type & 0x3
        if baseclass == 0:
            cem_val = (encoded_type >> 2) & 0xF
            cems = [cem_val] * part_count
            below_weights_pos += encoded_type_high_sz
            encoded_type_high_sz = 0
        else:
            use_baseclass0 = False
            bitpos = 2
            bc = baseclass - 1
            for i in range(part_count):
                cems[i] = (((encoded_type >> bitpos) & 1) + bc) << 2
                bitpos += 1
            for i in range(part_count):
                cems[i] |= (encoded_type >> bitpos) & 3
                bitpos += 2
        part_idx = _read_bits(pcb, 10, 13)

    # Only handle LDR CEMs cleanly (0,1,4,5,6,8,9,10,12,13)
    for cem in cems:
        if cem in (2, 3, 7, 11, 14, 15):
            return None

    plane2_comp = _read_bits(pcb, 2, below_weights_pos - 2) if is_dp else -1
    color_int_count = sum(((c >> 2) + 1) * 2 for c in cems)
    if color_int_count > 18:
        return None
    base_bits = 111 if part_count == 1 else 99
    color_bits = max(0, base_bits - w_bits - encoded_type_high_sz - (2 if is_dp else 0))
    color_qm = _QUANT_MODE_TABLE[color_int_count >> 1][color_bits]
    if color_qm < 4:
        return None

    color_bit_off = 17 if part_count == 1 else 29
    raw_cvals = decode_ise(color_qm, color_int_count, pcb, color_bit_off)
    bswapped = bytes(_BITREV8[pcb[15 - i]] for i in range(16))
    w_indices = decode_ise(w_qm, real_w_count, bswapped, 0)
    return EditableASTCBlock(
        bx=bx, by=by, is_void_extent=False, block_mode=block_mode,
        part_count=part_count, part_idx=part_idx, is_dual_plane=is_dp,
        plane2_comp=plane2_comp, xw=xw, yw=yw, w_qm=w_qm, color_qm=color_qm,
        cems=cems, raw_cvals=raw_cvals, w_indices=w_indices, orig_bytes=pcb,
        use_baseclass0=use_baseclass0,
    )


def pack_astc_block_128bit(blk: EditableASTCBlock) -> bytes:
    """Serialize `EditableASTCBlock` into an exact legal 16-byte (128-bit) ASTC block."""
    if blk.is_void_extent:
        assert blk.void_rgba_u8 is not None
        buf = bytearray(16)
        _write_bits(buf, blk.block_mode, 11, 0)
        # Reserved bits [10..11] = 3 and void-extent all-ones [12..63] = 0xFFFFFFFFFFFFF
        _write_bits(buf, 3, 2, 10)
        for pos in range(12, 64):
            buf[pos >> 3] |= 1 << (pos & 7)
        for i in range(4):
            v16 = int(np.clip(blk.void_rgba_u8[i], 0, 255)) * 257
            buf[8 + 2 * i] = v16 & 0xFF
            buf[9 + 2 * i] = (v16 >> 8) & 0xFF
        return bytes(buf)

    buf = bytearray(16)
    _write_bits(buf, blk.block_mode, 11, 0)
    _write_bits(buf, blk.part_count - 1, 2, 11)

    w_bits = get_ise_sequence_bitcount(len(blk.w_indices), blk.w_qm)
    below_weights_pos = 128 - w_bits
    if blk.part_count == 1:
        _write_bits(buf, blk.cems[0], 4, 13)
        color_bit_off = 17
    else:
        _write_bits(buf, blk.part_idx, 10, 13)
        # Encode partition CEMs
        all_same_b0 = blk.use_baseclass0 and all(c == blk.cems[0] for c in blk.cems)
        if all_same_b0:
            encoded_type = (blk.cems[0] & 0xF) << 2
            _write_bits(buf, encoded_type & 0x3F, 6, 23)
        else:
            # Multi-CEM class: baseclass is 1..3 (bc in 0..2), so cl - bc is in {0, 1}
            classes = [c >> 2 for c in blk.cems]
            bc = min(2, min(classes))
            encoded_type = (bc + 1) & 0x3
            bitpos = 2
            for cl in classes:
                encoded_type |= ((cl - bc) & 1) << bitpos
                bitpos += 1
            for c in blk.cems:
                encoded_type |= (c & 3) << bitpos
                bitpos += 2
            high_sz = 3 * blk.part_count - 4
            below_weights_pos -= high_sz
            _write_bits(buf, encoded_type & 0x3F, 6, 23)
            _write_bits(buf, encoded_type >> 6, high_sz, below_weights_pos)
        color_bit_off = 29

    if blk.is_dual_plane:
        _write_bits(buf, blk.plane2_comp & 0x3, 2, below_weights_pos - 2)

    # Pack color endpoints ISE starting at color_bit_off
    c_ise = encode_ise(blk.color_qm, blk.raw_cvals)
    c_bits_total = get_ise_sequence_bitcount(len(blk.raw_cvals), blk.color_qm)
    for b_i in range(c_bits_total):
        bit_val = (c_ise[b_i >> 3] >> (b_i & 7)) & 1
        if bit_val:
            pos = color_bit_off + b_i
            buf[pos >> 3] |= 1 << (pos & 7)

    # Pack weights ISE into reversed top bits [127 - 0 .. 127 - (w_bits - 1)]
    w_ise = encode_ise(blk.w_qm, blk.w_indices)
    for b_i in range(w_bits):
        bit_val = (w_ise[b_i >> 3] >> (b_i & 7)) & 1
        if bit_val:
            phys = 127 - b_i
            buf[phys >> 3] |= 1 << (phys & 7)

    return bytes(buf)


_W_INFILL_MAT_CACHE: Dict[Tuple[int, int, int, int], np.ndarray] = {}


def _get_infill_matrix(bx: int, by: int, xw: int, yw: int) -> np.ndarray:
    """Cached `[bx*by, xw*yw]` exact integer bilinear infill matrix (`>> 4` after `+8`)."""
    k = (bx, by, xw, yw)
    if k in _W_INFILL_MAT_CACHE:
        return _W_INFILL_MAT_CACHE[k]
    idx_arr, wt_arr, cnt_arr = get_decimation_table_2d(bx, by, xw, yw)
    mat = np.zeros((bx * by, xw * yw), dtype=np.int32)
    for tix in range(bx * by):
        for j in range(int(cnt_arr[tix])):
            mat[tix, idx_arr[tix, j]] = wt_arr[tix, j]
    _W_INFILL_MAT_CACHE[k] = mat
    return mat


def decode_editable_block_u8(blk: EditableASTCBlock) -> np.ndarray:
    """Fast vectorized Python/NumPy decode `[by, bx, 4]` uint8 matching `parse_astc_block_128bit` identically."""
    if blk.is_void_extent:
        assert blk.void_rgba_u8 is not None
        out = np.empty((blk.by, blk.bx, 4), dtype=np.uint8)
        out[..., :] = np.array(blk.void_rgba_u8, dtype=np.uint8)
        return out

    uquant_tab = _COLOR_UNQUANT_TABLES[blk.color_qm]
    unquant_cvals = [uquant_tab[v] for v in blk.raw_cvals]
    n_p = len(blk.cems)
    ep0_arr = np.empty((n_p, 4), dtype=np.int32)
    ep1_arr = np.empty((n_p, 4), dtype=np.int32)
    c_off = 0
    for pi, cem in enumerate(blk.cems):
        n_v = 2 * (cem >> 2) + 2
        e0, e1 = unpack_ldr_endpoints(cem, unquant_cvals[c_off : c_off + n_v])
        ep0_arr[pi] = e0
        ep1_arr[pi] = e1
        c_off += n_v

    wt_tab = np.array(_WEIGHT_UNSCRAMBLE_UNQUANT[blk.w_qm], dtype=np.int32)
    w_count = blk.xw * blk.yw
    W_mat = _get_infill_matrix(blk.bx, blk.by, blk.xw, blk.yw)
    w_idx_np = np.asarray(blk.w_indices, dtype=np.int32)
    if blk.is_dual_plane:
        w1 = wt_tab[w_idx_np[0 : 2 * w_count : 2]]
        w2 = wt_tab[w_idx_np[1 : 2 * w_count : 2]]
        p1_tex = ((W_mat @ w1) + 8) >> 4
        p2_tex = ((W_mat @ w2) + 8) >> 4
    else:
        w1 = wt_tab[w_idx_np[:w_count]]
        p1_tex = ((W_mat @ w1) + 8) >> 4
        p2_tex = None

    pmap = get_partition_map_2d(blk.bx, blk.by, blk.part_count, blk.part_idx).reshape(-1)
    c0_px = ep0_arr[pmap] * 257  # [N, 4]
    c1_px = ep1_arr[pmap] * 257  # [N, 4]
    wt_px = np.repeat(p1_tex[:, None], 4, axis=1)
    if blk.is_dual_plane and p2_tex is not None:
        wt_px[:, blk.plane2_comp] = p2_tex
    col16 = ((c0_px * (64 - wt_px)) + (c1_px * wt_px) + 32) >> 6
    return ((col16 >> 8) & 0xFF).astype(np.uint8).reshape(blk.by, blk.bx, 4)


def _build_legal_single_part_cem12_modes(bx: int, by: int) -> List[int]:
    """Enumerate valid 1-partition single-plane CEM-12 block_mode integers covering `(bx, by)`."""
    modes = []
    for bm_int in range(2048):
        if (bm_int & 0x1FF) == 0x1FC:
            continue
        info = decode_block_mode_2d(bm_int)
        if info is None or info["is_dual_plane"]:
            continue
        if info["x_weights"] <= bx and info["y_weights"] <= by:
            color_bits = 111 - info["weight_bits"]
            c_qm = _QUANT_MODE_TABLE[4][color_bits]
            if c_qm >= 6:
                modes.append(bm_int)
    # Deduplicate by (xw, yw, w_qm) keeping highest weight quant level
    seen = set()
    uniq = []
    for bm_int in modes:
        info = decode_block_mode_2d(bm_int)
        assert info is not None
        k = (info["x_weights"], info["y_weights"], info["weight_quant_method"])
        if k not in seen:
            seen.add(k)
            uniq.append((bm_int, info["weight_quant_levels"], info["x_weights"] * info["y_weights"]))
    uniq.sort(key=lambda t: (-t[1], -t[2]))
    return [t[0] for t in uniq[:4]]


# --------------------------------------------------------------------------------------
# 2. §7.1 Simplified Continuous Prototype (Non-Legal Math Reference + Autograd Check)
# --------------------------------------------------------------------------------------

def run_continuous_astc_prototype(
    decoder_init: FNTCDecoder,
    g0_init: np.ndarray,
    g1_init: np.ndarray,
    mat: MaterialSet,
    *,
    block: str = "6x6",
    steps: int = 1200,
    seed: int = 0,
    device: str = "cuda",
) -> Dict[str, Any]:
    """§7.1 Continuous single-plane `(1-w)E0 + wE1` + Decoder joint optimization (non-legal prototype)."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    bx, by = [int(x) for x in block.lower().split("x")]
    h, w, c_out = mat.height, mat.width, mat.num_channels
    qspec = DEFAULT_QUANT_SPEC

    def _init_ep_w(grid_np: np.ndarray) -> Tuple[nn.Parameter, nn.Parameter, nn.Parameter]:
        gh, gw, _ = grid_np.shape
        nby, nbx = math.ceil(gh / by), math.ceil(gw / bx)
        e0 = np.zeros((nby, nbx, 4), dtype=np.float32)
        e1 = np.zeros((nby, nbx, 4), dtype=np.float32)
        wg = np.zeros((gh, gw), dtype=np.float32)
        for byi in range(nby):
            ys, ye = byi * by, min(gh, (byi + 1) * by)
            for bxi in range(nbx):
                xs, xe = bxi * bx, min(gw, (bxi + 1) * bx)
                patch = grid_np[ys:ye, xs:xe].reshape(-1, 4)
                mu = patch.mean(axis=0)
                xc = patch - mu
                _, _, vt = np.linalg.svd(xc, full_matrices=False)
                d = vt[0]
                proj = xc @ d
                lo, hi = float(proj.min()), float(proj.max())
                span = max(hi - lo, 1e-6)
                e0[byi, bxi] = np.clip(mu + lo * d, qspec.quant_min, qspec.quant_max)
                e1[byi, bxi] = np.clip(mu + hi * d, qspec.quant_min, qspec.quant_max)
                wg[ys:ye, xs:xe] = np.clip(((proj - lo) / span).reshape(ye - ys, xe - xs), 0.0, 1.0)
        return nn.Parameter(torch.from_numpy(e0).to(dev)), nn.Parameter(torch.from_numpy(e1).to(dev)), nn.Parameter(torch.from_numpy(wg).to(dev))

    def _reconstruct_grid(e0: torch.Tensor, e1: torch.Tensor, wg: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        # Tile block endpoints to texel resolution
        e0_t = e0.repeat_interleave(by, dim=0).repeat_interleave(bx, dim=1)[:gh, :gw]
        e1_t = e1.repeat_interleave(by, dim=0).repeat_interleave(bx, dim=1)[:gh, :gw]
        w_t = wg.clamp(0.0, 1.0).unsqueeze(-1)
        return (1.0 - w_t) * e0_t + w_t * e1_t

    e0_0, e1_0, w_0 = _init_ep_w(g0_init)
    e0_1, e1_1, w_1 = _init_ep_w(g1_init)
    dec = copy.deepcopy(decoder_init).to(dev).train()

    # Verify autograd gradient correctness on block (0, 0) in float64 precision (avoids float32 1/N underflow)
    uv_all = make_texel_center_uvs(h, w, device=dev)
    gt_t = torch.from_numpy(mat.tensor.astype(np.float32)).to(dev).reshape(h * w, c_out)

    dec64 = copy.deepcopy(dec).to(dtype=torch.float64)
    e0_64 = e0_0.detach().to(torch.float64).requires_grad_(True)
    e1_64 = e1_0.detach().to(torch.float64)
    w_64 = w_0.detach().to(torch.float64).clamp(1e-4, 1.0 - 1e-4).requires_grad_(True)
    gt_blk0 = gt_t.reshape(h, w, c_out)[:by, :bx].reshape(-1, c_out).to(torch.float64)
    z0_blk0 = ((1.0 - w_64[:by, :bx].unsqueeze(-1)) * e0_64[0, 0].view(1, 1, 4) + w_64[:by, :bx].unsqueeze(-1) * e1_64[0, 0].view(1, 1, 4)).reshape(-1, 4)
    z_blk0 = torch.cat([z0_blk0, torch.zeros((by * bx, 4), dtype=torch.float64, device=dev)], dim=-1)
    loss_blk0 = ((dec64(z_blk0) - gt_blk0) ** 2).mean()
    g_e0, g_w0 = torch.autograd.grad(loss_blk0, [e0_64, w_64], retain_graph=False)
    eps = 1e-5
    with torch.no_grad():
        e0_p = e0_64.clone()
        e0_p[0, 0, 0] += eps
        z_p = torch.cat([(((1.0 - w_64[:by, :bx].unsqueeze(-1)) * e0_p[0, 0].view(1, 1, 4) + w_64[:by, :bx].unsqueeze(-1) * e1_64[0, 0].view(1, 1, 4)).reshape(-1, 4)), torch.zeros((by * bx, 4), dtype=torch.float64, device=dev)], dim=-1)
        l_plus = float(((dec64(z_p) - gt_blk0) ** 2).mean().item())
        e0_m = e0_64.clone()
        e0_m[0, 0, 0] -= eps
        z_m = torch.cat([(((1.0 - w_64[:by, :bx].unsqueeze(-1)) * e0_m[0, 0].view(1, 1, 4) + w_64[:by, :bx].unsqueeze(-1) * e1_64[0, 0].view(1, 1, 4)).reshape(-1, 4)), torch.zeros((by * bx, 4), dtype=torch.float64, device=dev)], dim=-1)
        l_minus = float(((dec64(z_m) - gt_blk0) ** 2).mean().item())
    fd_grad = float((l_plus - l_minus) / (2.0 * eps))
    ag_grad = float(g_e0[0, 0, 0].item())
    grad_rel_err = abs(fd_grad - ag_grad) / max(abs(fd_grad), abs(ag_grad), 1e-8)

    opt = torch.optim.Adam([
        {"params": [e0_0, e1_0, w_0, e0_1, e1_1, w_1], "lr": 0.008},
        {"params": dec.parameters(), "lr": 0.004},
    ])
    t0 = time.perf_counter()
    for step in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        g0_r = _reconstruct_grid(e0_0, e1_0, w_0, g0_init.shape[0], g0_init.shape[1])
        g1_r = _reconstruct_grid(e0_1, e1_1, w_1, g1_init.shape[0], g1_init.shape[1])
        z0 = g0_r.reshape(-1, 4) if (g0_r.shape[0] == h and g0_r.shape[1] == w) else sample_bilinear_repeat(g0_r, uv_all)
        z1 = g1_r.reshape(-1, 4) if (g1_r.shape[0] == h and g1_r.shape[1] == w) else sample_bilinear_repeat(g1_r, uv_all)
        pred = dec(torch.cat([z0, z1], dim=-1)).clamp(0.0, 1.0)
        loss = ((pred - gt_t) ** 2).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for p in (e0_0, e1_0, e0_1, e1_1):
                p.clamp_(qspec.quant_min, qspec.quant_max)
            w_0.clamp_(0.0, 1.0)
            w_1.clamp_(0.0, 1.0)
    with torch.no_grad():
        g0_r = _reconstruct_grid(e0_0, e1_0, w_0, g0_init.shape[0], g0_init.shape[1])
        g1_r = _reconstruct_grid(e0_1, e1_1, w_1, g1_init.shape[0], g1_init.shape[1])
        z0 = g0_r.reshape(-1, 4) if (g0_r.shape[0] == h and g0_r.shape[1] == w) else sample_bilinear_repeat(g0_r, uv_all)
        z1 = g1_r.reshape(-1, 4) if (g1_r.shape[0] == h and g1_r.shape[1] == w) else sample_bilinear_repeat(g1_r, uv_all)
        rec = dec(torch.cat([z0, z1], dim=-1)).clamp(0.0, 1.0).reshape(h, w, c_out).cpu().numpy()
    ev = evaluate_pbr_all_psnrs(mat, rec, compute_ssim=False)
    return {
        "proto_psnr": float(ev["channel_weighted_psnr"]),
        "autograd_rel_err": float(grad_rel_err),
        "seconds": float(time.perf_counter() - t0),
    }


# --------------------------------------------------------------------------------------
# 3. §7.3 Legal Block Coordinate Optimization (Endpoints, Weights, Modes + Decoder FT)
# --------------------------------------------------------------------------------------

def refine_legal_astc_blocks(
    decoder: FNTCDecoder,
    raw_astc0: bytes,
    raw_astc1: bytes,
    mat: MaterialSet,
    *,
    block: str = "6x6",
    opt_endpoints: bool = True,
    opt_weights: bool = True,
    opt_modes: bool = False,
    top_k_frac: float = 0.25,
    astc_codec: Optional[OfficialASTCCodec] = None,
    device: str = "cuda",
) -> Tuple[bytes, bytes, Dict[str, Any]]:
    """Refine physical 128-bit ASTC block parameters (raw_cvals, w_indices, legal modes) directly
    for material-space error on the highest-error blocks, then validate every byte via `astcenc -dl`.
    """
    t0 = time.perf_counter()
    qspec = DEFAULT_QUANT_SPEC
    bx, by = [int(x) for x in block.lower().split("x")]
    h, w, c_out = mat.height, mat.width, mat.num_channels
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    dec_dev = copy.deepcopy(decoder).to(dev).eval()
    gt_np = mat.tensor.astype(np.float32)

    hdr0, blks0_raw = extract_astc_block_payloads(raw_astc0)
    hdr1, blks1_raw = extract_astc_block_payloads(raw_astc1)

    exe = astc_codec.executable if astc_codec is not None else None
    c_ver = OfficialASTCCodec(block=block, quality="medium", astcenc_path=exe)

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p0_t, p1_t = Path(td) / "b0.astc", Path(td) / "b1.astc"
        p0_t.write_bytes(raw_astc0)
        p1_t.write_bytes(raw_astc1)
        u0_init, _ = c_ver.decode_file_to_rgba(p0_t, color_profile="linear")
        u1_init, _ = c_ver.decode_file_to_rgba(p1_t, color_profile="linear")

    g0_cur = uint8_to_feature_np(u0_init, qspec, dequant_mode="official")
    g1_cur = uint8_to_feature_np(u1_init, qspec, dequant_mode="official")
    rec_init = np.clip(decode_grids_with_decoder(dec_dev, g0_cur, g1_cur, h, w, device=device), 0.0, 1.0)
    px_err_init = np.mean((rec_init - gt_np) ** 2, axis=-1)

    # Focus search on the highest-error blocks (where bit-level refinement yields maximal ROI!)
    def _refine_grid0_blocks() -> Tuple[np.ndarray, np.ndarray, int, int, int]:
        nby0, nbx0 = blks0_raw.shape[:2]
        blk_errs = np.zeros((nby0, nbx0), dtype=np.float64)
        for byi in range(nby0):
            ys, ye = byi * by, min(h, (byi + 1) * by)
            for bxi in range(nbx0):
                xs, xe = bxi * bx, min(w, (bxi + 1) * bx)
                blk_errs[byi, bxi] = float(np.mean(px_err_init[ys:ye, xs:xe]))
        thr = np.percentile(blk_errs, 100.0 * (1.0 - top_k_frac))

        # Pre-compute constant Grid 1 latent features at Grid 0 texels (Grid 0 is 1.0R texel-aligned!)
        uv_all = make_texel_center_uvs(h, w, device=dev)
        tg1 = torch.from_numpy(g1_cur).to(dev)
        with torch.no_grad():
            z1_all = (tg1.reshape(-1, 4) if (g1_cur.shape[0] == h and g1_cur.shape[1] == w) else sample_bilinear_repeat(tg1, uv_all)).reshape(h, w, 4).cpu()

        dec_cpu = copy.deepcopy(dec_dev).cpu().eval()
        u8_lut = uint8_to_feature_np(np.arange(256, dtype=np.uint8), qspec, dequant_mode="official")

        out_raw = blks0_raw.copy()
        g0_out = g0_cur.copy()
        ep_updates, w_updates, mode_updates = 0, 0, 0
        legal_alt_modes = _build_legal_single_part_cem12_modes(bx, by) if opt_modes else []

        for byi in range(nby0):
            ys, ye = byi * by, min(h, (byi + 1) * by)
            ph = ye - ys
            for bxi in range(nbx0):
                if blk_errs[byi, bxi] < thr:
                    continue
                xs, xe = bxi * bx, min(w, (bxi + 1) * bx)
                pw = xe - xs
                pcb = bytes(out_raw[byi, bxi])
                ed = parse_editable_block_128bit(pcb, bx, by)
                if ed is None or ed.is_void_extent:
                    continue

                z1_blk = z1_all[ys:ye, xs:xe].reshape(ph * pw, 4)
                gt_blk = torch.from_numpy(gt_np[ys:ye, xs:xe].reshape(ph * pw, c_out))

                def _eval_blk_mse(ed_cand: EditableASTCBlock) -> float:
                    u8_blk = decode_editable_block_u8(ed_cand)[:ph, :pw]
                    g0_b = u8_lut[u8_blk]
                    z0_t = torch.from_numpy(g0_b.reshape(ph * pw, 4))
                    with torch.no_grad():
                        pred = dec_cpu(torch.cat([z0_t, z1_blk], dim=-1)).clamp(0.0, 1.0)
                        return float(torch.mean((pred - gt_blk) ** 2).item())

                best_mse = _eval_blk_mse(ed)
                best_ed = copy.deepcopy(ed)

                # A) Endpoint discrete coordinate search (+/- 1, +/- 2 in raw_cvals)
                if opt_endpoints:
                    max_cq = len(_COLOR_UNQUANT_TABLES[best_ed.color_qm]) - 1
                    for ci in range(len(best_ed.raw_cvals)):
                        orig_v = best_ed.raw_cvals[ci]
                        best_v = orig_v
                        for dv in (-2, -1, 1, 2):
                            nv = orig_v + dv
                            if 0 <= nv <= max_cq:
                                best_ed.raw_cvals[ci] = nv
                                m = _eval_blk_mse(best_ed)
                                if m < best_mse - 1e-8:
                                    best_mse = m
                                    best_v = nv
                        if best_v != orig_v:
                            ep_updates += 1
                        best_ed.raw_cvals[ci] = best_v

                # B) Weight index discrete coordinate search (+/- 1 in w_indices)
                if opt_weights:
                    max_wq = len(_WEIGHT_UNSCRAMBLE_UNQUANT[best_ed.w_qm]) - 1
                    for wi in range(len(best_ed.w_indices)):
                        orig_w = best_ed.w_indices[wi]
                        best_w = orig_w
                        for dw in (-1, 1):
                            nw = orig_w + dw
                            if 0 <= nw <= max_wq:
                                best_ed.w_indices[wi] = nw
                                m = _eval_blk_mse(best_ed)
                                if m < best_mse - 1e-8:
                                    best_mse = m
                                    best_w = nw
                        if best_w != orig_w:
                            w_updates += 1
                        best_ed.w_indices[wi] = best_w

                # C) Legal block mode switch (try alternative CEM-12 single-part modes fitted from current decoded patch)
                if opt_modes and best_ed.part_count == 1 and not best_ed.is_dual_plane:
                    patch_u8 = decode_editable_block_u8(best_ed)
                    ep0_est = np.min(patch_u8.reshape(-1, 4), axis=0)
                    ep1_est = np.max(patch_u8.reshape(-1, 4), axis=0)
                    if int(np.sum(ep0_est[:3])) > int(np.sum(ep1_est[:3])):
                        ep0_est, ep1_est = ep1_est, ep0_est
                    span_sq = max(float(np.sum((ep1_est.astype(np.float64) - ep0_est.astype(np.float64)) ** 2)), 1.0)
                    for bm_alt in legal_alt_modes:
                        if bm_alt == best_ed.block_mode:
                            continue
                        info_a = decode_block_mode_2d(bm_alt)
                        if info_a is None:
                            continue
                        axw, ayw, aw_qm = info_a["x_weights"], info_a["y_weights"], info_a["weight_quant_method"]
                        ac_bits = 111 - info_a["weight_bits"]
                        ac_qm = _QUANT_MODE_TABLE[4][ac_bits]
                        if ac_qm < 6:
                            continue
                        ctab = np.array(_COLOR_UNQUANT_TABLES[ac_qm], dtype=np.int32)
                        raw_cv = []
                        for ch in range(4):
                            raw_cv.append(int(np.argmin(np.abs(ctab - int(ep0_est[ch])))))
                            raw_cv.append(int(np.argmin(np.abs(ctab - int(ep1_est[ch])))))
                        wtab = np.array(_WEIGHT_UNSCRAMBLE_UNQUANT[aw_qm], dtype=np.int32)
                        # Sample weights on (ayw, axw) grid
                        ys_idx = np.round(np.linspace(0, by - 1, ayw)).astype(np.int32)
                        xs_idx = np.round(np.linspace(0, bx - 1, axw)).astype(np.int32)
                        w_ind = []
                        for wy_i in ys_idx:
                            for wx_i in xs_idx:
                                px_v = patch_u8[wy_i, wx_i].astype(np.float64)
                                proj = float(np.dot(px_v - ep0_est, ep1_est.astype(np.float64) - ep0_est)) / span_sq
                                w64 = int(np.clip(round(proj * 64.0), 0, 64))
                                w_ind.append(int(np.argmin(np.abs(wtab - w64))))
                        cand_ed = EditableASTCBlock(
                            bx=bx, by=by, is_void_extent=False, block_mode=bm_alt,
                            part_count=1, part_idx=0, is_dual_plane=False, plane2_comp=-1,
                            xw=axw, yw=ayw, w_qm=aw_qm, color_qm=ac_qm,
                            cems=[12], raw_cvals=raw_cv, w_indices=w_ind,
                        )
                        m = _eval_blk_mse(cand_ed)
                        if m < best_mse - 1e-8:
                            best_mse = m
                            best_ed = cand_ed
                            mode_updates += 1

                packed = pack_astc_block_128bit(best_ed)
                # Safety check: verify parse_astc_block_128bit succeeds without is_error!
                ver = parse_astc_block_128bit(packed, bx, by, decode_pixels=True)
                if not ver.is_error and ver.decoded_rgba_u8 is not None:
                    out_raw[byi, bxi] = np.frombuffer(packed, dtype=np.uint8)
                    g0_out[ys:ye, xs:xe] = uint8_to_feature_np(
                        ver.decoded_rgba_u8[:ph, :pw], qspec, dequant_mode="official"
                    )

        return out_raw, g0_out, ep_updates, w_updates, mode_updates

    out_blks0, g0_ref, ep_u, w_u, m_u = _refine_grid0_blocks()
    new_raw0 = assemble_astc_bytes(hdr0, out_blks0)
    new_raw1 = raw_astc1

    # Strict acceptance against official astcenc -dl!
    with tempfile.TemporaryDirectory() as td:
        p0_n, p1_n = Path(td) / "n0.astc", Path(td) / "n1.astc"
        p0_n.write_bytes(new_raw0)
        p1_n.write_bytes(new_raw1)
        u0_n, _ = c_ver.decode_file_to_rgba(p0_n, color_profile="linear")
        u1_n, _ = c_ver.decode_file_to_rgba(p1_n, color_profile="linear")
    g0_n = uint8_to_feature_np(u0_n, qspec, dequant_mode="official")
    g1_n = uint8_to_feature_np(u1_n, qspec, dequant_mode="official")
    rec_new = np.clip(decode_grids_with_decoder(dec_dev, g0_n, g1_n, h, w, device=device), 0.0, 1.0)

    mse_init = float(np.mean((rec_init - gt_np) ** 2))
    mse_new = float(np.mean((rec_new - gt_np) ** 2))
    accepted = bool(mse_new <= mse_init)
    if not accepted:
        new_raw0 = raw_astc0

    return new_raw0, new_raw1, {
        "accepted": accepted,
        "psnr_before": float(-10.0 * math.log10(max(mse_init, 1e-12))),
        "psnr_after": float(-10.0 * math.log10(max(min(mse_init, mse_new), 1e-12))),
        "ep_updates": ep_u,
        "w_updates": w_u,
        "mode_updates": m_u,
        "seconds": float(time.perf_counter() - t0),
    }


def run_task5_block_opt(
    cfg: EXP006Config,
    root: Path,
    *,
    materials: Optional[Sequence[str]] = None,
    seeds: Sequence[int] = (0,),
    blocks: Sequence[str] = ("6x6", "8x8"),
    size: int = 512,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Task 5: Compare M0, M2, §7.1 Prototype, M6, EndpointOpt, WeightOpt, AltEpWt, and JointBlockDecoder."""
    t5_dir = root / "task5_block_opt"
    t5_dir.mkdir(parents=True, exist_ok=True)
    out_csv = t5_dir / "block_opt_ablation.csv"
    if skip_existing and out_csv.exists():
        return {"block_opt_csv": str(out_csv)}

    mats = list(materials) if materials is not None else list(cfg.phase1_materials)
    pbr_root = Path(cfg.pbr_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = OfficialASTCCodec(quality=cfg.astc_quality)
    cache = ASTCEncodeCache(cache_dir=root / "_astc_cache", quality=cfg.astc_quality)
    qspec = DEFAULT_QUANT_SPEC
    rows: List[Dict[str, Any]] = []

    for mat_name in mats:
        mat = load_pbr_material(mat_name, size=size, pbr_root=pbr_root, seed=cfg.data_seed)
        for seed in seeds:
            for blk in blocks:
                m0_mod, _ = get_or_train_m0_checkpoint(cfg, mat, "performance", seed)
                m2_mod, _ = get_or_train_m2_checkpoint(cfg, mat, "performance", blk, seed)

                # 1) M0 free grid -> ASTC
                g0_0, g1_0 = m0_mod.grids[0].detach().numpy(), m0_mod.grids[1].detach().numpy()
                g0_0a, raw0_0, _ = cache.encode_and_decode(g0_0, block=blk, astc_codec=codec)
                g1_0a, raw1_0, _ = cache.encode_and_decode(g1_0, block=blk, astc_codec=codec)
                rec_0 = decode_grids_with_decoder(m0_mod.decoder, g0_0a, g1_0a, size, size, device=device)
                ev0 = evaluate_pbr_all_psnrs(mat, rec_0, compute_ssim=False)
                rows.append({"material": mat_name, "seed": seed, "block": blk, "method": "1_M0_FreeGrid_ASTC", "is_legal_astc": True, **ev0})

                # 2) M2 endpoint_fit -> ASTC
                g0_2, g1_2 = m2_mod.grids[0].detach().numpy(), m2_mod.grids[1].detach().numpy()
                g0_2a, raw0_2, _ = cache.encode_and_decode(g0_2, block=blk, astc_codec=codec)
                g1_2a, raw1_2, _ = cache.encode_and_decode(g1_2, block=blk, astc_codec=codec)
                rec_2 = decode_grids_with_decoder(m2_mod.decoder, g0_2a, g1_2a, size, size, device=device)
                ev2 = evaluate_pbr_all_psnrs(mat, rec_2, compute_ssim=False)
                rows.append({"material": mat_name, "seed": seed, "block": blk, "method": "2_M2_EndpointFit_ASTC", "is_legal_astc": True, **ev2})

                # 3) §7.1 Continuous single-plane prototype (non-legal math reference)
                proto = run_continuous_astc_prototype(
                    m2_mod.decoder, g0_2, g1_2, mat, block=blk, steps=800, seed=seed, device=device
                )
                rows.append({
                    "material": mat_name, "seed": seed, "block": blk, "method": "3_Proto7_1_Continuous_NONLEGAL",
                    "is_legal_astc": False, "channel_weighted_psnr": proto["proto_psnr"],
                    "global_mse_psnr": proto["proto_psnr"], "autograd_rel_err": proto["autograd_rel_err"],
                    "opt_seconds": proto["seconds"],
                })

                # 4) M6 legal starting point (M2 + M4-D + M4-C + M1)
                dec_d, g0_d, g1_d, _ = apply_latent_basis_transform(
                    m2_mod.decoder, g0_2, g1_2, method="decoder_metric_rotation", mat=mat, device=device
                )
                pinfo = build_candidate_pool_for_grids(
                    dec_d, g0_d, g1_d, mat, block0=blk, block1=blk,
                    quality=cfg.astc_quality, num_candidates=11, cache=cache, astc_codec=codec, device=device,
                )
                sel = select_blocks_from_pools(
                    dec_d, g0_d, g1_d, mat, pinfo["cands0"], pinfo["cands1"],
                    M_blk0=pinfo["M_blk0"], M_blk1=pinfo["M_blk1"],
                    block0=blk, block1=blk, selection_mode="material_true", device=device,
                )
                dec_m6, _ = fine_tune_decoder_post_astc(
                    dec_d, sel["g0_comp"], sel["g1_comp"], mat, steps=800, seed=seed, device=device
                )
                raw0_m6, raw1_m6 = sel["raw0"], sel["raw1"]

                def _eval_legal_raw(m_tag: str, r0: bytes, r1: bytes, dec_u: FNTCDecoder, extra_info: Dict[str, Any]) -> None:
                    adir = t5_dir / "assets" / f"{mat_name}_s{seed}_{blk}_{m_tag}"
                    adir.mkdir(parents=True, exist_ok=True)
                    p0, p1 = adir / "grid0.astc", adir / "grid1.astc"
                    p0.write_bytes(r0)
                    p1.write_bytes(r1)
                    dec_path = adir / "decoder.npz"
                    dec_b = _export_decoder_npz(dec_u, dec_path)
                    cv = OfficialASTCCodec(block=blk, quality=cfg.astc_quality, astcenc_path=codec.executable)
                    u0v, _ = cv.decode_file_to_rgba(p0, color_profile="linear")
                    u1v, _ = cv.decode_file_to_rgba(p1, color_profile="linear")
                    g0v = uint8_to_feature_np(u0v, qspec, dequant_mode="official")
                    g1v = uint8_to_feature_np(u1v, qspec, dequant_mode="official")
                    rec = decode_grids_with_decoder(dec_u, g0v, g1v, size, size, device=device)
                    ev = evaluate_pbr_all_psnrs(mat, rec, compute_ssim=True, with_render=True)
                    bf = compute_unified_byte_accounting(
                        astc_path0=p0, astc_path1=p1, decoder_stats=dec_u.complexity_stats(),
                        decoder_file_bytes=dec_b, metadata_bytes=0, num_pixels=mat.num_pixels, extra_files=[dec_path],
                    )
                    rows.append({
                        "material": mat_name, "seed": seed, "block": blk, "method": m_tag,
                        "is_legal_astc": True, **ev, **bf, **extra_info,
                    })

                _eval_legal_raw("4_M6_Start", raw0_m6, raw1_m6, dec_m6, {"opt_seconds": 0.0})

                # 5) Fixed modes & weights, optimize endpoints
                r0_ep, r1_ep, info_ep = refine_legal_astc_blocks(
                    dec_m6, raw0_m6, raw1_m6, mat, block=blk,
                    opt_endpoints=True, opt_weights=False, opt_modes=False,
                    top_k_frac=0.25, astc_codec=codec, device=device,
                )
                _eval_legal_raw("5_T5_EndpointOpt", r0_ep, r1_ep, dec_m6, {"opt_seconds": info_ep["seconds"], "ep_updates": info_ep["ep_updates"]})

                # 6) Fixed endpoints, optimize weights
                r0_wt, r1_wt, info_wt = refine_legal_astc_blocks(
                    dec_m6, raw0_m6, raw1_m6, mat, block=blk,
                    opt_endpoints=False, opt_weights=True, opt_modes=False,
                    top_k_frac=0.25, astc_codec=codec, device=device,
                )
                _eval_legal_raw("6_T5_WeightOpt", r0_wt, r1_wt, dec_m6, {"opt_seconds": info_wt["seconds"], "w_updates": info_wt["w_updates"]})

                # 7) Alternating endpoints + weights + mode switch
                r0_ewm, r1_ewm, info_ewm = refine_legal_astc_blocks(
                    dec_m6, raw0_m6, raw1_m6, mat, block=blk,
                    opt_endpoints=True, opt_weights=True, opt_modes=True,
                    top_k_frac=0.25, astc_codec=codec, device=device,
                )
                _eval_legal_raw("7_T5_EpWtModeOpt", r0_ewm, r1_ewm, dec_m6, {
                    "opt_seconds": info_ewm["seconds"], "ep_updates": info_ewm["ep_updates"],
                    "w_updates": info_ewm["w_updates"], "mode_updates": info_ewm["mode_updates"],
                })

                # 8) Joint with Decoder fine-tuning (2 rounds alternating legal block refinement <-> decoder FT)
                cv = OfficialASTCCodec(block=blk, quality=cfg.astc_quality, astcenc_path=codec.executable)
                import tempfile
                with tempfile.TemporaryDirectory() as td:
                    p0t, p1t = Path(td) / "j0.astc", Path(td) / "j1.astc"
                    p0t.write_bytes(r0_ewm)
                    p1t.write_bytes(r1_ewm)
                    u0j, _ = cv.decode_file_to_rgba(p0t, color_profile="linear")
                    u1j, _ = cv.decode_file_to_rgba(p1t, color_profile="linear")
                g0j = uint8_to_feature_np(u0j, qspec, dequant_mode="official")
                g1j = uint8_to_feature_np(u1j, qspec, dequant_mode="official")
                dec_j, _ = fine_tune_decoder_post_astc(dec_m6, g0j, g1j, mat, steps=400, seed=seed + 77, device=device)
                r0_j, r1_j, info_j2 = refine_legal_astc_blocks(
                    dec_j, r0_ewm, r1_ewm, mat, block=blk,
                    opt_endpoints=True, opt_weights=True, opt_modes=False,
                    top_k_frac=0.25, astc_codec=codec, device=device,
                )
                with tempfile.TemporaryDirectory() as td:
                    p0t, p1t = Path(td) / "j0b.astc", Path(td) / "j1b.astc"
                    p0t.write_bytes(r0_j)
                    p1t.write_bytes(r1_j)
                    u0j2, _ = cv.decode_file_to_rgba(p0t, color_profile="linear")
                    u1j2, _ = cv.decode_file_to_rgba(p1t, color_profile="linear")
                dec_j2, _ = fine_tune_decoder_post_astc(
                    dec_j,
                    uint8_to_feature_np(u0j2, qspec, dequant_mode="official"),
                    uint8_to_feature_np(u1j2, qspec, dequant_mode="official"),
                    mat, steps=400, seed=seed + 99, device=device,
                )
                _eval_legal_raw("8_T5_JointBlockDecoder", r0_j, r1_j, dec_j2, {
                    "opt_seconds": info_ewm["seconds"] + info_j2["seconds"],
                })
                print(
                    f"[task5] {mat_name} {blk} s{seed}: proto_grad_err={proto['autograd_rel_err']:.2e}, "
                    f"M6={info_ep['psnr_before']:.3f} -> JointLegal={rows[-1]['channel_weighted_psnr']:.3f} dB",
                    flush=True,
                )

    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return {"block_opt_csv": str(out_csv)}
