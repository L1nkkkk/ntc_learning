"""Post hoc D1 address replay only. No change to the EXP-013 protocol or timing fits."""

import sys

import numpy as np
from numba import njit

from analyze import ASTC, MIB, OUT, ROOT, axis_count, change, read_inputs, save

sys.path.insert(0, str(ROOT.parents[1] / "src"))
from ntc_lab import exp013_cache as cache
from ntc_lab.exp013_trace import LARGE_SCENES, inputs

SIDE, W, H = 4096, 1920, 1080
LEVELS = SIDE.bit_length()


def schedule(arch):
    """Five open LOD intervals. All seven scenes have strictly fractional LODs."""
    slots = []
    for i in range(5):
        if arch == "B0":
            # Two chains. Coarse slots have an offset of LEVELS and begin at level 1.
            row = [i, i + 1, LEVELS + max(1, i)]
            if i:
                row.append(LEVELS + i + 1)
        elif arch == "G2":
            row = list(range(i - i % 2, i + 2 + i % 2))
        elif arch == "D1":
            # EXP-008 SampleLevel path in HLSL order. Shared A or B is fetched once.
            row = [i + 1, i, i + 2] if i % 2 else [i, i + 2, i + 1]
        else:
            raise ValueError(arch)
        slots.append(row + [-1] * (4 - len(row)))
    return np.array(slots, dtype=np.int32)


@njit(cache=True)
def trace_blocks(pattern, fixed, k, slots, meta, count):
    groups = W * H // 64
    seen = np.zeros(count, dtype=np.int32)
    keys = np.empty(W * H * 16, dtype=np.int32)
    offsets = np.zeros(groups + 1, dtype=np.int32)
    n = distinct = samples = 0
    for group in range(groups):
        for lane in range(64):
            x = 8 * (group % (W // 8)) + lane % 8
            y = 8 * (group // (W // 8)) + lane // 8
            u, v, lod = cache.screen(x, y, W, H, pattern, fixed, k)
            if lod == int(lod) or not 0 < lod < 5:
                raise ValueError("The schedule requires an open interval in (0,5)")
            for slot in slots[int(lod)]:
                if slot < 0:
                    break
                samples += 1
                size = SIDE >> (slot % LEVELS)
                x0 = int(np.floor(u * size - .5))
                y0 = int(np.floor(v * size - .5))
                for tap in range(4):
                    bx = ((x0 + tap % 2) % size) // 6
                    by = ((y0 + tap // 2) % size) // 6
                    block = meta[slot, 2] + by * meta[slot, 0] + bx
                    if seen[block] != group + 1:
                        distinct += int(seen[block] == 0)
                        seen[block] = group + 1
                        keys[n] = (slot << 24) | (by << 12) | bx
                        n += 1
        offsets[group + 1] = n
    return keys[:n], offsets, distinct, samples


def d1_expected(scene):
    """An independent rectangular support count for the fixed and ramp probes."""
    if scene == "ramp":
        # Mip i is active on intervals i-2, i-1 and i, clipped to the visible range.
        regions = [(i, 384 * max(i - 2, 0), 384 * min(i + 1, 5)) for i in range(7)]
    elif scene.startswith("lod_"):
        start = int(float(scene[4:]))
        regions = [(i, 0, W) for i in range(start, start + 3)]
    else:
        return None
    return sum(axis_count(W, SIDE >> i, 6, range(left, right)) *
               axis_count(H, SIDE >> i, 6, range(H)) for i, left, right in regions)


def replay(scene, args, arch):
    meta, count, linear, tiled = cache.surfaces(SIDE, arch == "B0", ASTC)
    ids, ends, unique, samples = trace_blocks(*args, schedule(arch), meta, count)
    if arch == "D1":
        expected = d1_expected(scene)
        if samples != 3 * W * H or (expected is not None and unique != expected):
            raise ValueError(f"Unexpected D1 support in {scene}")
    trace = ids, ends, meta, linear, tiled, 16
    geometry = None
    for name, profile in cache.PROFILES.items():
        if geometry != (profile.layout, profile.line):
            geometry = profile.layout, profile.line
            stream = cache.line_stream(trace, profile)
        row = dict(payload_bytes=count * 16, bilinear=samples, group_blocks=len(ids),
                   unique_blocks=unique, **cache.replay(stream, profile))
        yield name, {k: v for k, v in row.items() if not k.endswith("_rate")}


def main():
    scenes = inputs()["protocol"]["scenes"]
    _, data = read_inputs()
    raw = {(r["scene"], r["arch"], r["profile"]): r for r in data["traffic"]
           if int(r["side"]) == SIDE and r["format"] == ASTC and int(r["height"]) == H}
    controls = set()
    rows = []
    for scene in LARGE_SCENES:
        for arch in ("B0", "G2", "D1"):
            for profile, counts in replay(scene, scenes[scene], arch):
                key = scene, arch, profile
                if arch != "D1":
                    for field, value in counts.items():
                        if int(raw[key][field]) != value:
                            raise ValueError(f"Original replay mismatch: {key}/{field}")
                    controls.add(key)
                    continue
                row = dict(scene=scene, profile=profile, **counts)
                for candidate in ("B0", "G2"):
                    ref = raw[scene, candidate, profile]
                    suffix = "_vs_" + candidate.lower()
                    for field in ("unique_blocks", "group_blocks", "warm_dram_read_bytes"):
                        row[field + suffix + "_pct"] = change(int(ref[field]), counts[field])
                    delta = counts["warm_dram_read_bytes"] - int(ref["warm_dram_read_bytes"])
                    row["delta_warm_mib" + suffix] = delta / MIB
                rows.append(row)
        print("Validated controls and replayed D1:", scene, flush=True)
    if controls != set(raw) or len(rows) * 2 != len(controls):
        raise ValueError("Incomplete control coverage")
    OUT.mkdir(exist_ok=True)
    save("d1_replay", rows)


if __name__ == "__main__":
    main()
