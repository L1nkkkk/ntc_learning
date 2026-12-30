"""Pure checks and reproducible, validation-only recipe selection."""

import math
import statistics
import plan4 as cfg
import exports4 as ex
from plan3 import require, SHA, signature, p as exp28, metrics, L, d, np, DEV, SEEDS, NEW, TARGETS
import verify3 as prior


def check_history(key, record):
    hist = cfg.historical(key)
    plain = record["float"]
    return dict(
        fit=hist["initial"] == plain["fit"]["final"],
        payloads={k: r == plain["outputs"][k]["fp"]["sha"] for k, r in hist["words"].items()},
    )


def check_fp(row, split):
    fp = row["fp"]
    require(
        fp["size"] == (cfg.split.SIZE if split else d.BYTES)
        and len(fp["levels"]) == 11
        and all(prior.valid_hash(fp[k]) for k in ("head", "sha", "base_head", "affine"))
        and all(map(prior.valid_hash, fp["levels"])),
        "deployment fingerprint",
    )
    if split:
        cfg.split.matrix(fp["gain"])
    else:
        require(fp["gain"] == [] and fp["affine"] == fp["head"], "fixed F6 head")
    require(set(row["package"]) == {"original", "group8"}, "incomplete compression")
    for desc in row["package"].values():
        require(
            0 < desc["bytes"] <= 2 * fp["size"]
            and prior.valid_hash(desc["sha"])
            and all(prior.nonnegative(desc[t]) for t in ("encode_s", "decode_s")),
            "packaging",
        )


def scope(fp, base, levels, keep_head=True):
    require(
        fp["base_head"] == base["base_head"] and (not keep_head or fp["head"] == base["head"]),
        "forbidden head edit",
    )
    require(
        all(x == y for i, (x, y) in enumerate(zip(fp["levels"], base["levels"])) if i not in levels),
        "changed a frozen mip",
    )


def fixed(arm, bank, logs, smoke):
    safe = bank["five_safe"]
    search = ex._search(arm)
    require(set(logs) == {"bank", *search, *ex._transforms(arm)}, "encoding record set")
    parent = logs["bank"]
    origin = parent["origin"]
    require(
        origin["d0"] == bank["raw"]["sha"]
        and origin["gt1"] == bank["fast"]["sha"]
        and origin["gt"]["sha"] == safe["levels"][6]
        and len(parent["levels"]) == 6,
        "five_safe parent",
    )
    scope(bank["fast"], bank["raw"], range(7))
    for i, row in enumerate(parent["levels"]):
        n = 65536 // 4**i
        counts = row["choices"]["five_safe"]["n"]
        require(
            row["blocks"] == n
            and len(counts) == 5
            and min(counts) >= 0
            and sum(counts) == n
            and len(row["gain"]) == 2
            and np.isfinite(row["gain"]).all()
            and 0 <= row["rate"] <= 1
            and all(prior.nonnegative(row[t]) for t in ("bank_s", "index_s")),
            "incomplete bank",
        )
    for k in ("raw_s", "fast_s", "export_s"):
        require(prior.nonnegative(parent[k]), "bank clock")
    for k in ("five_safe", "index_all"):
        scope(bank[k], bank["fast"], range(6))
    for tag in search:
        rec = logs[tag]
        cfg.search.check(tag, rec, smoke)
        require(
            rec["input_sha"] == bank[rec["parent"]]["sha"] and rec["payload"] == bank[tag]["sha"],
            "search chain",
        )
        scope(bank[tag], bank[rec["parent"]], rec["spec"]["order"])
    for tag in ex._transforms(arm):
        rec = logs[tag]
        if tag in cfg.fields.FIELDS:
            cfg.fields.check(tag, rec, smoke)
            require(
                rec["parent"] == safe["sha"] and rec["payload"] == bank[tag]["sha"], "wrong field bytes"
            )
            scope(bank[tag], safe, rec["levels"], tag != "f05_wr")
        else:
            steps = 4 if smoke else 128
            cover = tag == "qat_cover"
            require(
                rec["steps"] == steps
                and rec["batch"] == 4096
                and rec["pool"] == prior.transform_pool(cover, smoke)
                and rec["sampler"] == ("full_cover" if cover else "fixed")
                and prior.nonnegative(rec["seconds"])
                and prior.nonnegative(rec["peak_allocated"])
                and [x[0] for x in rec["trace"]] == sorted({1, steps, *range(32, steps + 1, 32)})
                and all(prior.nonnegative(x[1]) for x in rec["trace"]),
                "QAT/refit budget",
            )
            if tag in cfg.FIXED_REL:
                scope(bank[tag], bank[cfg.FIXED_REL[tag]], (), False)
            else:
                scope(bank[tag], safe, range(6))


def split_checks(bank, logs, smoke):
    require(set(logs) == {"bank"}, "extra SBR stages")
    r = logs["bank"]
    require(
        r["side"] == (16 if smoke else 128)
        and prior.nonnegative(r["initial"])
        and prior.nonnegative(r["seconds"])
        and prior.nonnegative(r["export_s"])
        and set(r["scores"]) == set(cfg.split.SBR[2:-1]),
        "SBR metadata",
    )
    base = bank["cal"]
    require(
        base["gain"] == r["gains"]
        and bank["raw"]["gain"] == list(map(float, np.array(cfg.split.TRAIN_GAIN, dtype="<f2"))),
        "gain calibration",
    )
    for k, v in bank.items():
        if k == "mode6":
            continue
        levels = {"raw": (), "cal": (), "f3": (3,), "f5": (5,)}.get(k, (3, 5))
        scope(v, base, levels, k != "raw")
        require(v["affine"] == base["affine"], "changed SBR affine")
    for f in (3, 5):
        require(bank["independent"]["levels"][f] == bank[f"f{f}"]["levels"][f], "independent join")
    for tag, item in r["scores"].items():
        require(prior.nonnegative(item["loss"]), "SBR loss")
        if tag != "independent":
            lods = {"guard": [3, 3.5], "guard56": [3, 3.5, 5, 5.5]}.get(tag, [])
            require(
                [(j, k) for j, k, a, b in item["guards"]]
                == [(j, k) for j in lods for k in (("all", "normal") if j in (3, 5) else ("all",))]
                and all(0 <= b <= a + 1e-8 for j, k, a, b in item["guards"]),
                "SBR protected losses",
            )
            order = {"f3": (3, 3), "f5": (5, 5)}.get(tag, cfg.split.ORDER)
            require(
                len(item["steps"]) == len(order)
                and all(0 <= k <= L.sizes[i] // 16 for i, k in zip(order, item["steps"]))
                and item["loss"] <= r["initial"] + 1e-7,
                "SBR edit",
            )


def branches(key, record, source, smoke=False):
    require(set(record) == set(cfg.TRAIN), "missing training arms")
    for arm, row in record.items():
        log = row["fit"]
        cfg.timeplan.check(log, key, arm, smoke)
        require(log["source"] == source, "physical chain mismatch")
        require(set(row["outputs"]) == set(cfg.BRANCHES[arm]), "missing exports")
        split = arm in cfg.timeplan.SBR_TIMING
        for v in row["outputs"].values():
            check_fp(v, split)
        bank = {k: v["fp"] for k, v in row["outputs"].items()}
        train6 = row["logs"]["bank"]["mode6"]
        require(
            bank["mode6"]["head"] == bank["raw"]["head"]
            and train6["sha"] == bank["mode6"]["sha"]
            and prior.valid_hash(train6["rgba"])
            and prior.nonnegative(train6["seconds"]),
            "mode6 diagnostic",
        )
        if split:
            split_checks(bank, row["logs"], smoke)
        else:
            fixed(arm, bank, row["logs"], smoke)
        require(
            set(row["diagnostic"]) == {"float", "half", "u8", "mode6", "raw"}, "lost quantization stage"
        )
        for t in row["diagnostic"].values():
            metrics.summarize(t)
    logs = {k: r["fit"] for k, r in record.items()}
    require(
        logs["late"]["bc_uv"] == logs["spread"]["bc_uv"]
        and logs["float_swap"]["uv"] == logs["spread"]["uv"]
        and len({logs[t]["uv"] for t in ("float", "late", "full", "sbr_float", "sbr_full")}) == 1,
        "unpaired BC schedule",
    )
    for a, b in (("float", "sbr_float"), ("full", "sbr_full"), ("late", "float")):
        require(logs[a]["pca_initial"] == logs[b]["pca_initial"], "warm start changed")


def curves(table, outputs):
    require(set(table) == set(outputs) == set(cfg.LABELS), "missing curves")
    result = {}
    seen = {}
    for tag, rows in table.items():
        summary = metrics.summarize(rows)
        require(seen.setdefault(outputs[tag]["sha"], rows) == rows, "same bytes, different scores")
        arm, b = tag.split(".")
        if b not in ("raw", "mode6"):
            anchor = "cal" if arm in cfg.timeplan.SBR_TIMING else "fast"
            require(rows[48:] == table[arm + "." + anchor][48:], "near edit affected coarse levels")
        result[tag] = dict(summary, l3=rows[24][0], n3=rows[24][2])
    return result


def compare(table, arm, names, seeds):
    """Differences are seed-paired, averaged per material before reducing over materials."""
    rows = {}
    for name in names:
        pair = []
        for seed in seeds:
            t = table[f"{name}-{seed}"]
            pair.append(
                {
                    metric: t[arm][metric] - t[cfg.BASELINE][metric]
                    for metric in cfg.GATES
                    if metric != "worst_q35"
                }
            )
        rows[name] = metrics.mean_dict(pair)
    avg = metrics.mean_dict(list(rows.values()))
    avg["worst_q35"] = min(r["q35"] for r in rows.values())
    failed = [
        k
        for k, x in avg.items()
        if (x > cfg.GATES[k] if k.startswith("n") else x <= 0 if k == "q35" else x < cfg.GATES[k])
    ]
    return dict(mean=avg, failed=sorted(failed))


def select(val, digests):
    require(
        set(val) == set(digests) == set(cfg.p.REUSE), "discovery must have the original eight cases"
    )
    ranked = {k: compare(val, k, DEV, SEEDS[:2]) for k in cfg.ELIGIBLE}
    passing = [k for k, v in ranked.items() if not v["failed"]]
    key = lambda k: (-ranked[k]["mean"]["q35"], -ranked[k]["mean"]["l0"], k)
    return dict(
        winner=min(passing, key=key, default=cfg.FALLBACK),
        eligible=bool(passing),
        scores=ranked,
        bindings=signature(digests),
        protocol=signature(cfg.protocol()),
    )


def decide(seal, held):
    screens = {}
    for split in ("holdA", "holdB"):
        tab = held[split]
        require(set(tab) == set(cfg.CASES), "missing holdout cells")
        for label, names, seeds in [
            ("all", tuple(TARGETS), SEEDS),
            ("external", NEW, SEEDS),
            ("seed3", DEV, SEEDS[2:]),
        ]:
            screens[split + "/" + label] = compare(tab, seal["winner"], names, seeds)
    return dict(
        winner=seal["winner"],
        gates=screens,
        quality_pass=seal["eligible"]
        and all(not v["failed"] for k, v in screens.items() if not k.endswith("/seed3")),
    )


def effects(held):
    """Matched effects, not a comparison of speed or independent copies of the material."""
    contrasts = {
        "late": {"late": 1, "float": -1},
        "spread": {"spread": 1, "float_swap": -1},
        "spread_minus_late": {"spread": 1, "float_swap": -1, "late": -1, "float": 1},
        "full": {"full": 1, "float": -1},
    }
    terms = ("l0", "q35", "l3", "l5", "n0", "n3", "q56", "far")
    out = {}
    for name, weights in contrasts.items():
        out[name] = {}
        for end in cfg.COMMON:
            rows = {}
            for mat in TARGETS:
                cells = [held[split][f"{mat}-{seed}"] for split in ("holdA", "holdB") for seed in SEEDS]
                rows[mat] = {
                    t: statistics.mean(
                        sum(v * r[k + "." + end][t] for k, v in weights.items()) for r in cells
                    )
                    for t in terms
                }
            values = np.array([[row[k] for k in terms] for row in rows.values()])
            # Same bootstrap draws for every contrast and metric. Material is the resampling unit.
            ids = np.random.default_rng(43408).integers(len(rows), size=(2000, len(rows)))
            low, high = np.percentile(values[ids].mean(1), [2.5, 97.5], axis=0)
            out[name][end] = dict(
                mean=metrics.mean_dict(list(rows.values())),
                positive_q35=int((values[:, 1] > 0).sum()),
                ci95={k: [float(a), float(b)] for k, a, b in zip(terms, low, high)},
            )
    return out
