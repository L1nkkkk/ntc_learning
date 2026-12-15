"""CPU address replay of exp012.comp. A model of reads, not measured GPU transactions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

# Width and height in texels, payload bytes. One RGBA8 unit is one texel.
FORMATS = {
    "rgba8": (1, 1, 4), "bc7_reencoded": (4, 4, 16), "astc4x4": (4, 4, 16),
    "astc6x6": (6, 6, 16), "astc8x5": (8, 5, 16),
    "astc8x6": (8, 6, 16), "astc8x8": (8, 8, 16),
}


@dataclass(frozen=True)
class Profile:
    l1_kib: int = 32          # Per private cache
    l2_kib: int = 2048        # Shared
    line: int = 64
    layout: str = "linear"
    slices: int = 8
    ways: int = 8


# Each change is relative to the same reference. No hardware parameters inferred.
PROFILES = {
    "ref": Profile(), "l1_8": Profile(l1_kib=8), "l1_128": Profile(l1_kib=128),
    "l2_256": Profile(l2_kib=256), "l2_8192": Profile(l2_kib=8192),
    "line128": Profile(line=128), "morton8": Profile(layout="morton8"),
}


def surfaces(side, dual, fmt):
    """Rows use absolute mip levels. Coarse chain starts at physical level 1."""
    if not 32 <= side <= 4096 or side & (side-1):
        raise ValueError("Need a power of two in [32,4096] for the packed addresses")
    bw, bh, unit = FORMATS[fmt]
    n = side.bit_length()
    meta = np.zeros((n*(1+int(dual)), 5), dtype=np.int64)
    dense, linear, tiled = 0, 0, 0
    align = 256 // unit
    for ix in range(len(meta)):
        if ix == n:
            continue
        s = side >> (ix % n)
        nx, ny = (s+bw-1)//bw, (s+bh-1)//bh
        # Align each base to 256 B. Padding only affects address mapping.
        linear = (linear+align-1)//align*align
        tiled = (tiled+align-1)//align*align
        meta[ix] = nx, ny, dense, linear, tiled
        dense += nx*ny
        linear += nx*ny
        tiled += ((nx+7)//8)*((ny+7)//8)*64
    return meta, dense, linear, tiled


@njit(cache=True)
def sample_slots(level, fraction, dual, levels):
    """Slot order follows shader calls. -1 means no additional mip."""
    if dual:
        b = max(1, level)
        return (level, level+1 if fraction > 0 else -1,
                levels+b, levels+b+1 if level >= 1 and fraction > 0 else -1)
    base = level & ~1
    if level & 1 and fraction > 0:
        return base, base+1, base+2, base+3
    return base, base+1, -1, -1


@njit(cache=True)
def screen(x, y, width, height, pattern, fixed, k):
    """Exact uint32 overflow and float32 UV/LOD operations from EXP-012."""
    u = np.float32(x+.5) / np.float32(width)
    v = np.float32(y+.5) / np.float32(height)
    lod = np.float32(fixed)
    if pattern == 1:
        lod = np.float32(5.) * u
    elif pattern == 2 or pattern == 3:
        bucket = ((x >> 3) if pattern == 2 else x) & 3
        lod = np.float32(1.5 if bucket < k else .5)
    elif pattern == 4:
        h = ((y*width+x)*747796405 + 2891336453) & 0xffffffff
        h = ((h ^ (h >> ((h >> 28)+4))) * 277803737) & 0xffffffff
        h ^= h >> 22
        u = np.float32((h & 65535)+.5) / np.float32(65536)
        v = np.float32((h >> 16)+.5) / np.float32(65536)
    return u, v, lod


@njit(cache=True, nogil=True)
def _blocks(side, width, height, dual, bw, bh, levels, meta, capacity, pattern, fixed, k):
    # A stamp per block deduplicates requests only within the current 8x8
    # group. Store unique identifiers in deterministic first-touch order.
    seen = np.zeros(capacity, dtype=np.int32)
    ng = (width//8)*(height//8)
    keys = np.empty(ng*64*16, dtype=np.int32)
    offsets = np.empty(ng+1, dtype=np.int32)
    used = distinct = bilinear = crosses = active = mixed = 0
    offsets[0] = 0
    for g in range(ng):
        x0, y0 = (g % (width//8))*8, (g // (width//8))*8
        odd_count = 0
        for lane in range(64):
            x, y = x0+(lane & 7), y0+(lane >> 3)
            u, v, lod = screen(x, y, width, height, pattern, fixed, k)
            level = int(lod)
            frac = lod - level
            odd_count += int((level & 1) and frac > 0)
            for slot in sample_slots(level, frac, dual, levels):
                if slot < 0:
                    continue
                bilinear += 1
                s = side >> (slot if slot < levels else slot-levels)
                tx = int(np.floor(u*np.float32(s)-np.float32(.5)))
                ty = int(np.floor(v*np.float32(s)-np.float32(.5)))
                # Repeat addressing on power-of-two mips, including the seam.
                ax, bx = (tx & (s-1))//bw, ((tx+1) & (s-1))//bw
                ay, by = (ty & (s-1))//bh, ((ty+1) & (s-1))//bh
                for dy in range(1 + int(by != ay)):
                    py = by if dy else ay
                    row = meta[slot, 2]+py*meta[slot, 0]
                    for dx in range(1 + int(bx != ax)):
                        px = bx if dx else ax
                        idx = row+px
                        stamp = seen[idx]
                        if stamp != g+1:
                            distinct += int(stamp == 0)
                            seen[idx] = g+1
                            keys[used] = (slot << 24) | (py << 12) | px
                            used += 1
        offsets[g+1] = used
        crosses += odd_count
        active += int(odd_count > 0)
        mixed += int(0 < odd_count < 64)
    return keys[:used], offsets, distinct, bilinear, crosses, active, mixed


def blocks(side, width, height, dual, fmt, scene):
    if width % 8 or height % 8 or min(width, height) <= 0 or width*height > 4096**2:
        raise ValueError("Expected full 8x8 groups and at most 4096² pixels")
    pattern, fixed, k = scene
    if pattern not in range(5) or not 0 <= fixed <= 5 or k not in range(5):
        raise ValueError("Unknown EXP-012 trace")
    bw, bh, unit = FORMATS[fmt]
    meta, count, linear, tiled = surfaces(side, dual, fmt)
    result = _blocks(side, width, height, dual, bw, bh, side.bit_length(),
                     meta, count, pattern, fixed, k)
    ids, offsets, unique, samples, crosses, active, mixed = result
    common = dict(payload_bytes=count*unit, groups=len(offsets)-1, pixels=width*height,
                  cross_pixels=crosses, cross_groups=active, mixed_groups=mixed,
                  bilinear=samples, taps=4*samples, group_blocks=len(ids),
                  unique_blocks=unique, unit_bytes=unit)
    return common, (ids, offsets, meta, linear, tiled, unit)


@njit(cache=True, nogil=True)
def _lines(keys, offsets, meta, capacity, per_line, morton):
    # A line touched by several different blocks in a group issues once.
    seen = np.zeros((capacity+per_line-1)//per_line, dtype=np.int32)
    lines = np.empty(len(keys), dtype=np.int32)
    ends = np.empty_like(offsets)
    ends[0] = 0
    spread = (0, 1, 4, 5, 16, 17, 20, 21)
    used = distinct = 0
    for g in range(1, len(offsets)):
        for i in range(offsets[g-1], offsets[g]):
            key = keys[i]
            slot, y, x = key >> 24, (key >> 12) & 4095, key & 4095
            if morton:
                tile = (y//8)*((meta[slot, 0]+7)//8) + x//8
                index = meta[slot, 4] + 64*tile + spread[x&7] + 2*spread[y&7]
            else:
                index = meta[slot, 3]+meta[slot, 0]*y+x
            line = index//per_line
            stamp = seen[line]
            if stamp != g:
                distinct += int(stamp == 0)
                seen[line] = g
                lines[used] = line
                used += 1
        ends[g] = used
    return lines[:used], ends, distinct


def line_stream(trace, profile):
    ids, offsets, meta, linear, tiled, unit = trace
    if profile.line not in (64, 128) or profile.layout not in ("linear", "morton8"):
        raise ValueError("Unsupported line geometry")
    morton = profile.layout == "morton8"
    return _lines(ids, offsets, meta, tiled if morton else linear, profile.line//unit, morton)


@njit(inline="always")
def _touch(tags, row, line):
    # Set-associative true LRU. Most recently used line at way 0.
    last = line
    for way in range(tags.shape[1]):
        old = tags[row, way]
        tags[row, way] = last
        if old == line:
            return True
        if old == -1:
            return False
        last = old
    return False


@njit(cache=True, nogil=True)
def _cache(lines, ends, l1sets, l2sets, ways, slices):
    l1 = np.full((slices*l1sets, ways), -1, dtype=np.int32)
    l2 = np.full((l2sets, ways), -1, dtype=np.int32)
    stats = np.zeros((2, 2), dtype=np.int64)
    for replay in range(2):
        miss1 = miss2 = 0
        for group in range(len(ends)-1):
            home = group % slices * l1sets
            for i in range(ends[group], ends[group+1]):
                line = lines[i]
                if not _touch(l1, home + line % l1sets, line):
                    miss1 += 1
                    if not _touch(l2, line % l2sets, line):
                        miss2 += 1
        stats[replay, 0] = miss1
        stats[replay, 1] = miss2
    return stats


def replay(stream, profile):
    lines, ends, distinct = stream
    stride = profile.line*profile.ways
    sizes = (profile.l1_kib*1024, profile.l2_kib*1024)
    if min(*sizes, profile.ways, profile.slices) < 1 or any(n % stride for n in sizes):
        raise ValueError("Invalid set geometry")
    stats = _cache(lines, ends, sizes[0]//stride, sizes[1]//stride, profile.ways, profile.slices)
    row = dict(group_lines=len(lines), unique_lines=distinct)
    for name, (m1, m2) in zip(("cold", "warm"), stats.tolist()):
        row.update({name+"_l1_miss": m1, name+"_l2_miss": m2,
                    name+"_l1_hit_rate": 1-m1/len(lines),
                    name+"_l2_hit_rate": 1-m2/m1 if m1 else None,
                    name+"_dram_read_bytes": m2*profile.line})
    return row


def simulate(side, width, height, dual, fmt, scene, profiles=PROFILES):
    common, trace = blocks(side, width, height, dual, fmt, scene)
    geometry = None
    for name, profile in profiles.items():
        if (profile.layout, profile.line) != geometry:
            stream = line_stream(trace, profile)
            geometry = (profile.layout, profile.line)
        yield dict(profile=name, **common, **replay(stream, profile))
