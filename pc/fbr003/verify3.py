"""Pure archive checks. Freeze the decoder recipe using old materials on validation UV only."""

import math
from plan3 import (
    np,
    m,
    d,
    require,
    archives,
    signature,
    metrics,
    DEV,
    TARGETS,
    NEW,
    SEEDS,
    CASES,
    REUSE,
    GUARDS,
    MAIN,
    BUDGET,
    STEPS,
    REFIT,
    ELIGIBLE,
    DIAG,
    MOBILE,
    L,
    fit,
    pool,
    coverage,
)
from functools import lru_cache


def valid_hash(v):
    return isinstance(v, str) and len(v) == 64 and all(q in "0123456789abcdef" for q in v)


def gate(table, arm, names, seeds):
    stats = {}
    for n in names:
        values = []
        for s in seeds:
            x = table[f"{n}-{s}"]
            values.append({k: v - x["fast"][k] for k, v in x[arm].items()})
        stats[n] = metrics.mean_dict(values)
    avg = metrics.mean_dict(list(stats.values()))
    worst = max(z["n0"] for z in stats.values())
    failures = []
    if avg["l0"] < GUARDS["l0"]:
        failures.append("l0")
    if avg["q35"] < GUARDS["q35"]:
        failures.append("q35")
    if worst > GUARDS["n0"]:
        failures.append("normal")
    for name, v in stats.items():
        if v["q56"] < GUARDS["interval"]:
            failures.append(name + " fade")
        if name == "floor" and v["i1"] < GUARDS["interval"]:
            failures.append("floor i1")
        # Tail gate uses worst individual endpoint and normal, not only the mean.
        if v["tail_worst"] < GUARDS["tail"] or v["tail_normal"] > GUARDS["tail_n"]:
            failures.append(name + " tail")
    return dict(materials=stats, mean=avg, worst_n=worst, failures=failures)


def summaries(curves):
    out = {}
    base = np.array(curves["fast"])
    for name, rows in curves.items():
        tail = np.asarray(rows)[56::8] - base[56::8]
        out[name] = dict(
            metrics.summarize(rows), tail_worst=float(tail[:, 0].min()), tail_normal=float(tail[:, 2].max())
        )
    return out


def lock(curves, digests):
    require(set(curves) == set(digests) == set(REUSE), "eight discovery rows required")
    table = {key: summaries(curves[key]) for key in REUSE}
    scores = {a: gate(table, a, DEV, SEEDS[:2]) for a in ELIGIBLE}
    passing = [a for a in ELIGIBLE if not scores[a]["failures"]]
    # Fixed candidate remains diagnostic when no arm passes. No second choice on holdout.
    winner = (
        max(passing, key=lambda k: (scores[k]["mean"]["q35"], scores[k]["mean"]["l0"]))
        if passing
        else "five_safe"
    )
    return dict(
        winner=winner,
        eligible=bool(passing),
        scores=scores,
        validation=signature(curves),
        payloads=signature(digests),
    )


def decision(seal, tables):
    groups = {}
    for budget in ("2048", "9000"):
        for split in ("holdA", "holdB"):
            tab = tables[budget, split]
            for title, names, seeds in [
                ("original", DEV, SEEDS[:2]),
                ("seed3", DEV, SEEDS[2:]),
                ("external", NEW, SEEDS),
                ("all", tuple(TARGETS), SEEDS),
            ]:
                groups[f"{budget}/{split}/{title}"] = gate(tab, seal["winner"], names, seeds)
    return dict(
        recipe=seal["winner"],
        quality_pass=seal["eligible"]
        and all(not v["failures"] for k, v in groups.items() if not k.endswith("/seed3")),
        groups=groups,
    )


def fpcheck(fp):
    require(
        fp["size"] == d.BYTES
        and len(fp["levels"]) == 11
        and all(valid_hash(x) for x in [fp["sha"], fp["head"], *fp["levels"]]),
        "malformed deployment",
    )


def nonnegative(x):
    return isinstance(x, (int, float)) and math.isfinite(x) and x >= 0


def gradient(values, eps):
    if len(values) != 3:
        return False
    a, b, cosine = values
    if not nonnegative(a) or not nonnegative(b):
        return False
    if a * b <= eps:
        return cosine is None
    # Norms and inner products are independently reduced in FP32.
    return cosine is not None and math.isfinite(cosine) and abs(cosine) <= 1.0001


@lru_cache(None)
def initial_hash(seed):
    return fit.fingerprint(*m.init(seed, L))


def check_train(key, record, smoke=False):
    first = record["initial"]
    require(key in CASES and first["reused"] is (key in REUSE), "wrong reuse cohort")
    name, s = key.split("-")
    seed = int(s)
    fit_key = key
    count = 4 if smoke else 1024
    if key in REUSE:
        prior = archives()[1]
        old = prior["runs"][key]
        require(
            first["P"] == old["arms"]["P"]["fit"] and first["warm"] == old["warm"],
            "trained instead of reusing",
        )
        fit_key = signature([prior["spec"], name, seed, L.describe()])
        pca = old["pca"]["initial"]
        count = 1024
    else:
        pca = first.get("pca_initial")
        require(0 <= first["clip"] <= 1, "invalid PCA clip rate")
    require(
        valid_hash(pca) and first["P"]["initial"] == pca and first["warm"]["initial"] == initial_hash(seed),
        "wrong warm or PCA start",
    )
    for tag in ("warm", "P"):
        z = first[tag]
        ident = signature([fit_key, tag, seed, count, z["initial"], L.describe()])
        require(
            z["arm"] == tag
            and z["steps"] == count
            and z["identity"] == ident
            and all(valid_hash(z[k]) for k in ("final", "base_initial", "base_final"))
            and nonnegative(z["seconds"])
            and nonnegative(z["peak_allocated"])
            and [q["step"] for q in z["trace"]] == [i * count // 4 for i in range(5)],
            "P budget",
        )
        require(z["uv"] == stream_hash(seed, tag, count), "warm/P stream")
        for row in z["trace"]:
            require(
                all(gradient(row[k], 1.0e-20) for k in ("F5", "WB", "bias"))
                and all(nonnegative(row[k]) for k in ("anchor", "detail", "near", "post_free"))
                and math.isfinite(row["cross"])
                and (row["step"] == 0 or nonnegative(row["loss_before"])),
                "warm/P diagnostic",
            )
    prev = first["P"]["final"]
    for total in STEPS[1:]:
        seg = record[str(total)]
        check_seg(seg, key, prev, total, 6, smoke)
        prev = seg["final"]


@lru_cache(None)
def stream_hash(seed, tag, count):
    return m.SHA(m.stream(seed, tag == "warm", count, L).tobytes())


@lru_cache(None)
def continuation_hashes(uvseed, steps):
    """Replay the permutation and jitter independently. The last 9000-step chunk has 40 batches."""
    rng = np.random.default_rng(uvseed)
    hashes = []
    for start in range(0, steps, 256):
        ids = rng.permutation(L.side**2)
        points = rng.random((len(ids), 2), dtype="f4")
        points[:, 0] += (ids % L.side).astype("f4")
        points[:, 1] += (ids // L.side).astype("f4")
        points /= L.side
        stop = min(256, steps - start) * L.batch
        hashes.append(m.SHA(points[:stop].tobytes()))
    return tuple(hashes)


def check_seg(s, key, origin, total, distance, smoke):
    steps = 4 if smoke else BUDGET[total]
    uvseed = int(key.split("-")[1]) + (420000 if total == 4096 else 970000)
    ident = signature([key, total, distance, steps, uvseed, origin])
    trace = s["trace"]
    require(
        s["steps"] == steps
        and s["total"] == total
        and s["initial"] == origin
        and s["seed"] == uvseed
        and s["distance"] == distance
        and s["identity"] == ident
        and valid_hash(s["final"])
        and nonnegative(s["seconds"])
        and nonnegative(s["peak_allocated"])
        and [x["step"] for x in trace] == list(range(256, steps, 256)) + [steps],
        "continuation identity or schedule",
    )
    require(tuple(s["streams"]) == continuation_hashes(uvseed, steps), "continuation stream")
    for row in trace:
        roles = row["roles"]
        require(
            [q[0] for q in roles] == list(range(distance, 6))
            and all(gradient(q[1:], 1.0e-18) for q in roles)
            and nonnegative(row["loss"])
            and len(row["clip"]) == 11
            and all(0 <= v <= 1 for v in row["clip"]),
            "continuation gradients or clip",
        )


REFIT_PARENTS = {
    "ridge": "five_safe",
    "refit": "five_safe",
    "index_refit": "index_all",
    "joint_refit": "joint",
    "qat_refit": "qat",
    "qat_cover_refit": "qat_cover",
}


@lru_cache(None)
def transform_pool(cover, smoke):
    uv = coverage(smoke) if cover else pool("refit", smoke)
    size = (4 if smoke else REFIT) * 4096 if cover else (16 if smoke else 256) ** 2
    require(uv.shape == (size, 2), "incorrect QAT/refit pool size")
    return m.SHA(uv.tobytes())


def check_transforms(transforms, smoke):
    require(
        set(transforms) == {"refit", "index_refit", "qat", "qat_refit", "qat_cover", "qat_cover_refit"},
        "missing QAT or refit",
    )
    steps = 4 if smoke else REFIT
    checkpoints = sorted({1, steps, *range(32, steps + 1, 32)})
    for name, t in transforms.items():
        cover = name == "qat_cover"
        require(
            t["steps"] == steps
            and t["batch"] == 4096
            and [row[0] for row in t["trace"]] == checkpoints
            and all(len(row) == 2 and nonnegative(row[1]) for row in t["trace"])
            and nonnegative(t["seconds"])
            and nonnegative(t["peak_allocated"]),
            "QAT or refit budget",
        )
        require(
            t["sampler"] == ("full_cover" if cover else "fixed")
            and t["pool"] == transform_pool(cover, smoke),
            "QAT or refit sampler",
        )


def check_dependencies(arms):
    fp = {k: x["fp"] for k, x in arms.items()}
    for tag, parent in REFIT_PARENTS.items():
        require(fp[tag]["levels"] == fp[parent]["levels"], "refit changed blocks")
    f = fp["five_safe"]["levels"]
    require(fp["index12"]["levels"] == f[:1] + fp["index_all"]["levels"][1:3] + f[3:], "index12 scope")
    for tag, front in [("joint", "five_safe"), ("joint_refit", "refit")]:
        require(
            fp[tag]["levels"] == f[:7] + fp["tail_safe"]["levels"][7:]
            and fp[tag]["head"] == fp[front]["head"],
            "joint parent mismatch",
        )


def check_curves(curves, arms):
    require(set(curves) == set(arms), "score count")
    by_sha = {}
    for tag, curve in curves.items():
        h = arms[tag]["fp"]["sha"]
        require(by_sha.setdefault(h, curve) == curve, "same deployment, different scores")
        if tag.startswith("tail_"):
            require(curve[:49] == curves["fast"][:49], "tail moved near")
        elif tag in ("joint", "joint_refit"):
            front = "refit" if tag == "joint_refit" else "five_safe"
            require(
                curve[:49] == curves[front][:49] and curve[48:] == curves["tail_safe"][48:],
                "joint scores inconsistent with parents",
            )
        else:
            require(curve[48:] == curves["fast"][48:], "detail moved far")
    require(
        curves["index12"][0] == curves["five_safe"][0]
        and curves["index12"][8:17] == curves["index_all"][8:17]
        and curves["index12"][24:] == curves["five_safe"][24:],
        "index12 scores outside edited levels",
    )


def check_tail(row):
    names = {"DP", "lock10", "safe", "F.D0", "integer", "greedy"}
    states = row["states"]
    paths = row["paths"]
    scores = row["scores"]
    require(
        len(states) == 5
        and states[0] == 1
        and all(isinstance(v, int) and 1 <= v <= cap for v, cap in zip(states, [1, 9**4, 9, 9, 9])),
        "invalid tail candidate counts",
    )
    require(
        len(row["eligible"]) == 4
        and row["eligible"][-1] == 1
        and all(1 <= v <= n for v, n in zip(row["eligible"], states[1:])),
        "tail protection set",
    )
    require(
        set(paths) == set(scores) == names
        and all(
            len(route) == 5 and all(isinstance(i, int) and 0 <= i < n for i, n in zip(route, states))
            for route in paths.values()
        ),
        "tail DP coverage",
    )
    require(
        paths["F.D0"] == [0] * 5
        and paths["lock10"][-1] == paths["safe"][-1] == 0
        and all(nonnegative(x) for x in scores.values())
        and nonnegative(row["seconds"])
        and scores["DP"] <= min(scores.values()) + 1.0e-12
        and scores["lock10"] <= scores["safe"] + 1.0e-12
        and scores["safe"] <= scores["F.D0"] + 1.0e-12,
        "tail objective or endpoint lock",
    )


def check_record(key, r, smoke=False):
    name = key.split("-")[0]
    require(
        r["key"] == key
        and r["source"] == archives()[0]["materials"][name]["source"]
        and len(r["physical"]) == 11
        and all(valid_hash(x) for x in r["physical"]),
        "source",
    )
    check_train(key, r["training"], smoke)
    require(set(r["steps"]) == set(map(str, STEPS)), "all budgets required")
    tables = {}
    for num, z in r["steps"].items():
        b = z["codec"]
        arms = b["outputs"]
        require(set(arms) == set(MAIN), "missing exports")
        base = arms["fast"]["fp"]
        parent = b["parent"]
        require(
            all(valid_hash(parent[k]) for k in ("d0", "d1", "gt0", "gt1"))
            and base["sha"] == parent["gt1"]
            and base["levels"][6] == parent["gt"]["sha"],
            "wrong fast",
        )
        if key in REUSE and num == "2048":
            hist = archives()[2]["exports"][key + "/P"]["payloads"]
            require(
                base == hist["GT.1"]
                and parent["gt0"] == hist["GT.0"]["sha"]
                and parent["d0"] == hist["D0.0"]["sha"]
                and parent["d1"] == hist["3T.0"]["sha"],
                "different historical bytes",
            )
        require(len(b["levels"]) == 6, "missing near level")
        for i, x in enumerate(b["levels"]):
            require(
                x["blocks"] == 65536 // 4**i
                and set(x["choices"])
                == {"three", "five", "five_n2", "five_safe", "nine", "nine_n2", "nine_safe", "guard"}
                and len(x["index_gain_pct"]) == 2
                and all(math.isfinite(v) for v in x["index_gain_pct"])
                and 0 <= x["index_change"] <= 1
                and 0 <= x["clip"] <= 1
                and nonnegative(x["tau"]),
                "partial block coverage or index sweep",
            )
            for label, a in x["choices"].items():
                n = a["n"]
                require(
                    len(n) == 9
                    and all(isinstance(q, int) and q >= 0 for q in n)
                    and sum(n) == x["blocks"]
                    and 0 <= a["changed"] <= x["blocks"] - n[0]
                    and (not label.startswith("five") or not any(n[5:]))
                    and (label != "three" or not any(n[1:7])),
                    "invalid candidate counts",
                )
        check_tail(b["tail"])
        check_transforms(b["transforms"], smoke)
        for name, rec in arms.items():
            fp = rec["fp"]
            fpcheck(fp)
            require(
                set(rec["package"]) == {"original", "group8"}
                and all(k["bytes"] > 0 and valid_hash(k["sha"]) for k in rec["package"].values()),
                "file compression",
            )
            require(fp["levels"][6] == base["levels"][6], "base must not move")
            if name.startswith("tail_"):
                require(fp["levels"][:7] == base["levels"][:7], "tail scope")
            if name not in ("joint", "joint_refit") and not name.startswith("tail_"):
                require(fp["levels"][6:] == base["levels"][6:], "coarse change")
            if name in ("tail_lock", "tail_safe", "joint", "joint_refit"):
                require(fp["levels"][-1] == base["levels"][-1], "F10 not locked")
            if name not in REFIT_PARENTS:
                require(fp["head"] == base["head"], "unexpected head")
        check_dependencies(arms)
        require(set(z["diagnostic"]) == set(DIAG), "missing stage")
        for stage, curve in z["diagnostic"].items():
            metrics.summarize(curve)
            if stage != "float":
                require(curve[48:] == z["diagnostic"]["fast"][48:], "diagnostic tail")
        require(set(z["curves"]) == {"val", "holdA", "holdB"}, "missing point set")
        for split, curves in z["curves"].items():
            check_curves(curves, arms)
            tables[num, split] = summaries(curves)
    return tables


def check_mobile(key, z, parent, smoke=False):
    require(
        key in CASES and z["key"] == key and set(z["distances"]) == {"1", "2", "6"},
        "incomplete mobility test",
    )
    require(smoke or set(parent.get("d0", {})) == set(map(str, STEPS)), "missing direct encoder controls")
    for dist, modes in z["distances"].items():
        origin = parent["initial"]["P"]["final"]
        require(set(modes) == {"4096", "9000"}, "mobility budgets")
        for t in ("4096", "9000"):
            r = modes[t]
            fitrec = r["fit"]
            check_seg(fitrec, key, origin, int(t), int(dist), smoke)
            require(
                fitrec["streams"] == parent[t]["streams"] and (dist != "6" or fitrec == parent[t]),
                "unpaired training",
            )
            origin = fitrec["final"]
            require(
                set(r["exports"]) == set(MOBILE[1:]) and set(r["curves"]) == {"val", "holdA", "holdB"},
                "mobility arms",
            )
            zero = r["exports"]["zero"]
            # The mobility controls use direct BC7 throughout. Only zero at d=6
            # is byte-identical to D0. GT.1 has its own F6 and feedback.
            if dist == "6" and "d0" in parent:
                require(zero["fp"]["sha"] == parent["d0"][t], "d=6 direct encoder mismatch")
            for arm, rec in r["exports"].items():
                fpcheck(rec["fp"])
                fixed = zero["fp"]
                require(
                    rec["fp"]["levels"][6:] == fixed["levels"][6:] and rec["fp"]["head"] == fixed["head"],
                    "mobile suffix",
                )
                diagnostic = rec["diagnostic"]
                require(
                    set(diagnostic) == set(map(str, range(11))) and nonnegative(rec["seconds"]),
                    "missing mobility diagnostics",
                )
                for i, row in diagnostic.items():
                    require(
                        0 <= row["clip"] <= 1 and nonnegative(row["rms"]) and nonnegative(row["shift"]),
                        "invalid mobility diagnostics",
                    )
                    if int(i) >= 6 or arm == "zero":
                        require(
                            row["shift"] == 0 and row == zero["diagnostic"][i],
                            "unexpected mobile correction",
                        )
            for curves in r["curves"].values():
                require(set(curves) == set(MOBILE), "missing alpha")
                by_sha = {}
                for arm, curve in curves.items():
                    metrics.summarize(curve)
                    # The six scalar/color channels leave exactly three normal components.
                    data = np.asarray(curve)
                    normal = 9 * data[:, 1] - 3 * data[:, 4] ** 2 - (data[:, [3, 5, 6]] ** 2).sum(1)
                    require(
                        normal.min() >= -1.0e-10 and normal.max() <= 1 + 1.0e-6,
                        "inconsistent channel errors",
                    )
                    if arm != "float":
                        h = r["exports"][arm]["fp"]["sha"]
                        require(by_sha.setdefault(h, curve) == curve, "inconsistent mobility scores")
                        require(curve[48:] == curves["zero"][48:], "mobile far")
