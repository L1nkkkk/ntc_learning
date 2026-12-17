"""List shared TRAIN-001 / EXP-024 model budgets without importing CUDA or training."""
import argparse
import json
from pathlib import Path

MATERIALS = Path(__file__).resolve().parents[2] / "pc/exp021b/materials.json"
# FP16 weights in the deployed files, before Godot uniform padding.
WEIGHTS = {"B0": 81 * 2, "G2": 372 * 2}


def chain_bytes(side):
    """One square BC7 chain, including the final sub-block mips."""
    return sum(16 * (((side >> level) + 3) // 4) ** 2
               for level in range(side.bit_length()))


def budget(source, arch, grid):
    if arch not in WEIGHTS or not 32 <= grid <= source:
        raise ValueError("Expected six or more feature levels and a known architecture")
    bc7 = chain_bytes(grid) + (chain_bytes(grid >> 1) if arch == "B0" else 0)
    # Three RGBA16F textures start at source mip 6, independent of feature resolution.
    tail = 24 * sum((source >> i) ** 2 for i in range(6, source.bit_length()))
    return dict(arch=arch, grid=grid, bc7=bc7, fp16=WEIGHTS[arch], tail=tail,
                total=bc7 + WEIGHTS[arch] + tail)


def variants(source):
    """Use the same G2 for the full-grid and nearest-byte comparisons."""
    full = budget(source, "B0", source)
    single = budget(source, "G2", source)
    candidates = (budget(source, "B0", grid) for grid in range(32, source + 1))
    matched = min(candidates, key=lambda b: (abs(b["total"] - single["total"]), b["grid"]))
    return full, single, matched


def plan():
    materials = json.loads(MATERIALS.read_text(encoding="utf-8"))
    by_side = {}
    for item in materials:
        by_side.setdefault(item["side"], []).append(item["name"])
    rows = []
    for side, names in sorted(by_side.items()):
        full, single, matched = variants(side)
        rows.append(dict(source=side, materials=names, b0_full=full, g2_full=single,
                         b0_matched=matched, g2_minus_matched_bytes=single["total"]-matched["total"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print the proposed per-seed matrix")
    args = parser.parse_args()
    rows = plan()
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print("TRAIN-001 / EXP-024 | planned payloads in bytes per material")
    print("source   materials   B0 full    G2 full    B0 grid    B0 matched    G2 vs matched")
    for r in rows:
        b, g, m = r["b0_full"], r["g2_full"], r["b0_matched"]
        diff = r["g2_minus_matched_bytes"] / m["total"]
        print(f"{r['source']:>6}   {len(r['materials']):>9}   {b['total']:>8}   {g['total']:>8}"
              f"   {m['grid']:>8}   {m['total']:>11}    {diff:>+9.3%}")
    print(f"{sum(len(r['materials']) for r in rows) * 3} planned models per seed. No training run.")


if __name__ == "__main__":
    main()
