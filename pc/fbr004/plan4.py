"""FBR-004 / BCNet. One immutable formal population, independent of smoke."""

import sys
from pathlib import Path
from functools import lru_cache

HERE = Path(__file__).resolve().parent
PC = HERE.parent
sys.path.insert(0, str(PC / "fbr003"))
import plan3 as p
from plan3 import require, SHA, signature, read, m, np, d, L
import timing4 as timeplan
import fields4 as fields
import search4 as search
import sbr4 as split

BASE = "38b7c2da17fecc0dc6e9276266f6c13cbfb19a02"
ARCHIVE = "280f8c820b1cd4d1bf67c869ecf14a9642783794245ea86406d594a544007765"
EVAL_UV = {"val": 43411, "holdA": 43412, "holdB": 43413, "diagnostic": 43414}


def eval_uv(key, smoke=False):
    return m.points(16 if smoke else 128, EVAL_UV[key] + (900 if smoke else 0))


WORK = PC / "runs/fbr004-fast"
PACKAGE = HERE / "data"
PHASES = ("quality", "validation", "benchmark")
CASES = p.CASES
TRAIN = timeplan.TIMING + timeplan.SBR_TIMING
COMMON = (
    "raw",
    "mode6",
    "fast",
    "five_safe",
    "index_all",
    "index_refit",
    "dual",
    "dual_adj",
    "dual_adj_refit",
)
FIELD_REFIT = ("f0_dense", "f05_active", "f3_ste", "f3_softmax", "f0_wrap")
EXTRA = (
    ("refit", "qat", "qat_cover")
    + fields.FIELDS
    + tuple(a + "_refit" for a in FIELD_REFIT)
    + tuple(x for x in search.SEARCH if x not in COMMON)
)
BRANCHES = {a: COMMON + (EXTRA if a == "float" else ()) for a in timeplan.TIMING}
BRANCHES.update({a: split.SBR for a in timeplan.SBR_TIMING})
LABELS = tuple(a + "." + b for a in TRAIN for b in BRANCHES[a])
BASELINE = "float.index_refit"
FALLBACK = "float.dual_adj_refit"
ELIGIBLE = tuple(
    k
    for k in LABELS
    if k != BASELINE
    and k.split(".")[0] in ("float", "late", "spread", "full")
    and (k.endswith("_refit") or k.split(".")[1] in ("f05_wr", "dual_adj", "five_safe", "index_all"))
)
SBR_PROBES = ("sbr_float.guard", "sbr_full.guard")
GATES = dict(
    q35=0.0,
    l0=-0.05,
    l3=-0.05,
    l5=-0.05,
    q56=-0.05,
    far=-0.05,
    n0=0.10,
    n3=0.10,
    n5=0.10,
    worst_q35=-0.20,
)
HISTORY = ("fast", "five_safe", "index_all", "index_refit", "qat", "qat_cover", "refit")
FIXED_REL = {a: a.removesuffix("_refit") for a in COMMON + EXTRA if a.endswith("_refit")}
FIXED_REL["refit"] = "five_safe"
FIXED_REL["index_refit"] = "index_all"


@lru_cache(None)
def upstream():
    doc = read(p.PACKAGE / "quality/manifest.json")
    require(
        doc.pop("receipt") == signature(doc) == ARCHIVE
        and set(doc["parts"]) == set(CASES)
        and doc["freeze"]["winner"] == "index_refit"
        and p.code() == doc["code"],
        "FBR-003 code or quality manifest changed",
    )
    return doc


@lru_cache(None)
def historical(key):
    """No old holdout scores accessed. Match only independent input and output fingerprints."""
    from pipeline3 import load_piece

    old = load_piece(p.PACKAGE / "quality", key, upstream()["parts"][key])
    require(old["key"] == key, "history case")
    b = old["steps"]["9000"]["codec"]["outputs"]
    return dict(initial=old["training"]["9000"]["final"], words={k: b[k]["fp"]["sha"] for k in HISTORY})


@lru_cache(None)
def code():
    paths = sorted(HERE.glob("*.py")) + sorted(HERE.glob("*.ps1"))
    return signature([p.code(), {v.name: p.normhash(v) for v in paths}])


def matrix():
    rows = ["material,slot,seed,train,steps,batch,bc_steps,export,bytes"]
    for name, slot in p.TARGETS.items():
        for seed in p.SEEDS:
            for a in TRAIN:
                n = len(timeplan.schedule(a))
                size = split.SIZE if a in timeplan.SBR_TIMING else d.BYTES
                rows.extend(f"{name},{slot},{seed},{a},9000,4096,{n},{b},{size}" for b in BRANCHES[a])
    return ("\n".join(rows) + "\n").encode()


@lru_cache(None)
def protocol():
    import tune4

    upstream()
    require(p.normhash(HERE / "matrix.csv") == SHA(matrix()), "changed deployment matrix")
    require(
        len(CASES) == 63 and len(set(LABELS)) == len(LABELS) and FALLBACK in ELIGIBLE,
        "invalid cases or duplicate exports",
    )
    extra_uv = {"sbr_cal": m.points(128, split.CAL_SEED), "sbr_pick": m.points(128, split.PICK_SEED)}
    p.prev.old.disjoint(
        {
            **extra_uv,
            **{"fresh_" + k: eval_uv(k) for k in EVAL_UV},
            **{"smoke_" + k: eval_uv(k, True) for k in EVAL_UV},
            "cover": p.coverage(),
            **{k: p.pool(k) for k in p.POOLS},
            **{"old_" + k: d.pool(k) for k in d.PLAN["uv"]},
        }
    )
    return dict(
        experiment="FBR-004",
        acceleration_policy=tune4.policy(),
        code=code(),
        base=BASE,
        archive=ARCHIVE,
        cases=list(CASES),
        old_plan=signature(p.describe()),
        layout=L.describe(),
        matrix=SHA(matrix()),
        steps=9000,
        batch=L.batch,
        columns=p.COLS,
        bc_steps={a: len(timeplan.schedule(a)) for a in TRAIN},
        labels=list(LABELS),
        fields=fields.describe(),
        refit=p.REFIT,
        search=search.describe(),
        gates=GATES,
        baseline=BASELINE,
        eligible=list(ELIGIBLE),
        fallback=FALLBACK,
        discovery=list(p.REUSE),
        sbr_probes=list(SBR_PROBES),
        sbr_uv={k: SHA(v.tobytes()) for k, v in extra_uv.items()},
        pools={k: [EVAL_UV[k], SHA(eval_uv(k).tobytes())] for k in EVAL_UV},
    )
