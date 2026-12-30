"""Isolated, measured selection of ONE exact FBR-004 engine before any formal training."""

import argparse
import gc
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback

import plan4 as cfg
from plan3 import fit, m, L, torch, np, require, signature, material_hash, source, put, read, SHA
import accelerate4 as acc
import timing4 as t
import sbr4

REFERENCE = "6858ccb911376a7059cd6ec5f0df6f70998f9637"
KEY = "floor-1701"
# Plain F6 (2), intermittent F6 (2), always-on F6 (1), and the two split paths.
WINDOWS = {"float": 2, "spread": 2, "full": 1, "sbr_float": 1, "sbr_full": 1}
FINAL = {"float": 3, "spread": 2, "sbr_full": 2}
STEPS = 96
ROUNDS = 3
MIN_RATIO = 1.02
PARITY = ((0, False), (1, False), (2, False), (1, True), (3, True))
TRACES = (False, True, False, True)
REJECT = ("mismatch", "cuda_906", "capture", "memory", "runtime", "driver_exit")


def policy():
    return dict(
        reference=REFERENCE,
        trial=KEY,
        candidates=list(acc.CANDIDATES),
        windows=WINDOWS,
        final=FINAL,
        window_steps=STEPS,
        rounds=ROUNDS,
        min_ratio=MIN_RATIO,
        parity_steps=len(PARITY) * len(TRACES),
        require="exact",
        phase_steps=list(t._counts(False)),
    )


class Different(Exception):
    """Exact equality was lost. Disqualify this engine even for small ULP differences."""


def same_tensor(a, b, tag):
    if (
        a.dtype != b.dtype
        or a.shape != b.shape
        or not torch.equal(
            a.detach().reshape(-1).contiguous().view(torch.uint8),
            b.detach().reshape(-1).contiguous().view(torch.uint8),
        )
    ):
        raise Different(tag)


def compare_step(x, y, loss0, loss1):
    same_tensor(loss0, loss1, "loss")
    for name in acc.NAMES:
        p, q = getattr(x.model, name), getattr(y.model, name)
        same_tensor(p.grad, q.grad, "gradient " + name)
        same_tensor(p, q, "weight " + name)
        a, b = x.optim.state[p], y.optim.state[q]
        if a["step"].item() != b["step"].item():
            raise Different("Adam step")
        for k in ("exp_avg", "exp_avg_sq"):
            same_tensor(a[k], b[k], k + " " + name)


def make(pair, engine, context, phase, sbr):
    dims, physical, maps = context
    model = m.Model(*pair, physical.device, False, L)
    return acc.Stepper(model, acc.optimizer(model, engine), dims, physical, phase, sbr, maps, engine)


def parity(engine, pair, context, uv):
    """Repeated inputs and live weight updates, including switches in both directions."""
    for phase, sbr in PARITY:
        left = make(pair, "eager", context, phase, sbr)
        right = make(pair, engine, context, phase, sbr)
        for i, bc in enumerate(TRACES):
            losses = [s.step(uv[i], bc, i, t._counts(False)[phase]) for s in (left, right)]
            compare_step(left, right, *losses)
        del left, right, losses
    return len(PARITY) * len(TRACES)


def window(engine, arm, pair, context, uv):
    """Fixed work, warm both required graph paths. Clocks exclude preparation here only."""
    stepper = make(pair, engine, context, 3, arm in t.SBR_TIMING)
    mask = set(t.schedule(arm))
    phase_length = t._counts(False)[3]
    start = sum(t._counts(False)[:3])
    pattern = [start + i in mask for i in range(STEPS)]
    warm = [pattern[0], any(pattern)] * 2
    for i, bc in enumerate(warm):
        stepper.step(uv[i], bc, i, phase_length)
    fit.sync("cuda")
    start_s = perf_counter()
    for i, bc in enumerate(pattern):
        loss = stepper.step(uv[len(warm) + i], bc, i + len(warm), phase_length)
    fit.sync("cuda")
    elapsed = perf_counter() - start_s
    weights = fit.fingerprint(*stepper.model.arrays())
    return dict(seconds=elapsed, weights=weights, loss=float(loss))


def order(engine, i):
    return ("eager", engine) if i % 2 == 0 else (engine, "eager")


def speed(row, weights):
    return sum(weights[k] * row[k]["eager"]["seconds"] for k in weights) / sum(
        weights[k] * row[k]["candidate"]["seconds"] for k in weights
    )


def hours(rec):
    """Single-cell extrapolation of training only. Excludes qualification and encoding."""
    row = rec["confirmations"][rec["selected"]]["pairs"]
    return len(cfg.CASES) * sum(FINAL[k] * row[k]["candidate"]["seconds"] for k in FINAL) / 3600


def profile(engine, phys, emit):
    context = (m.constants("cuda", L), fit.data_device(phys, "cuda"), t._maps("cuda"))
    pair = m.init(1701, L)
    batches = t._template(1701, False)
    uv = m.tensor(batches[: STEPS + 4].copy(), "cuda")
    count = parity(engine, pair, context, uv)
    emit(f"{engine} passed {count} paired updates (loss, gradients, parameters, Adam)")
    rounds = []
    for j in range(ROUNDS):
        start = 4096 + 256 * j
        uv = m.tensor(batches[start : start + STEPS + 4].copy(), "cuda")
        record = {}
        for i, arm in enumerate(WINDOWS):
            row = {}
            for mode in order(engine, j + i):
                row["eager" if mode == "eager" else "candidate"] = window(mode, arm, pair, context, uv)
            if not exact_window(row):
                raise Different(f"{arm} window {j+1}")
            record[arm] = row
        emit(f"{engine} windows {j+1}/{ROUNDS} ratio {speed(record,WINDOWS):.3f}x")
        rounds.append(record)
    return dict(state="ok", parity=count, rounds=rounds)


def evidence(state, log, arm):
    """Independent terminal BC7 packs and fingerprints of the full training trajectory."""
    grid, w = state
    proxy, fields = t._mode6(m.tensor(grid, "cuda"), t._maps("cuda"))
    chain = t._pack(fields)
    require(np.array_equal(proxy.cpu().numpy() * 256 + 127.5, t._decode(chain)), "terminal validation")
    tail = np.asarray(sbr4.TRAIN_GAIN, "<f2").tobytes() if arm in t.SBR_TIMING else b""
    return dict(
        steps=log["steps"],
        bc_steps=log["bc_steps"],
        uv=log["uv"],
        bc_uv=log["bc_uv"],
        trace=signature([{k: x[k] for k in ("initial", "final", "trace")} for x in log["stages"]]),
        proof=signature(log["proof"]),
        final=log["final"],
        raw=SHA(sbr4.simple(grid, w) + tail),
        mode6=SHA(chain + w.astype("<f2").tobytes() + tail),
    )


def confirm(engine, phys, emit, scratch):
    """Cold model pairs. Count graph construction, PCA, optimizer and checkpoint I/O."""
    # Pay the one-time UV stream hashing, library initialization and first
    # CUDA dispatch outside both clocks. Actual graphs are rebuilt per run.
    t._initial(1701)
    for arm in FINAL:
        t._streams(1701, arm, False)
    context = (m.constants("cuda", L), fit.data_device(phys, "cuda"), t._maps("cuda"))
    uv = m.tensor(t._template(1701, False)[:4].copy(), "cuda")
    parity(engine, m.init(1701, L), context, uv)
    del context, uv
    fit.sync("cuda")
    pairs = {}
    for i, arm in enumerate(FINAL):
        row = {}
        for mode in order(engine, i):
            gc.collect()
            torch.cuda.empty_cache()
            with TemporaryDirectory(dir=scratch) as tmp:
                emit(f"full calibration {arm} {mode} 9000 steps")
                fit.sync("cuda")
                started = perf_counter()
                state, log = t.train(Path(tmp), KEY, phys, "cuda", emit, arm, engine=mode)
                fit.sync("cuda")
                wall = perf_counter() - started
                row["eager" if mode == "eager" else "candidate"] = dict(
                    seconds=wall,
                    loop_s=log["seconds"],
                    allocated=log["peak_allocated"],
                    evidence=evidence(state, log, arm),
                )
                del state, log
        if row["eager"]["evidence"] != row["candidate"]["evidence"]:
            raise Different("9k trajectory or BC7 bytes " + arm)
        emit(
            f"matched {arm} 9000 steps, training {row['eager']['seconds']:.2f}s -> {row['candidate']['seconds']:.2f}s"
        )
        pairs[arm] = row
    return dict(state="ok", pairs=pairs)


def exact_window(row):
    a, b = row["eager"], row["candidate"]
    return a["weights"] == b["weights"] and a["loss"] == b["loss"]


def positive(v):
    return type(v) in (int, float) and v > 0 and math.isfinite(v)


def digest(x):
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def valid_pairs(row, weights, complete):
    require(set(row) == set(weights), "speed gate arms")
    for k, obj in row.items():
        require(set(obj) == {"eager", "candidate"}, "missing pair")
        for item in obj.values():
            require(positive(item["seconds"]), "training clock")
            if not complete:
                require(
                    digest(item["weights"]) and math.isfinite(item["loss"]) and item["loss"] >= 0,
                    "window scores",
                )
                continue
            e = item["evidence"]
            require(
                positive(item["loop_s"])
                and positive(item["allocated"])
                and e["steps"] == 9000
                and e["bc_steps"] == len(t.schedule(k))
                and (e["uv"], e["bc_uv"]) == t._streams(1701, k, False)[:2]
                and all(digest(e[n]) for n in ("trace", "proof", "final", "raw", "mode6")),
                "confirmation budget or proof",
            )
        require(
            obj["eager"]["evidence"] == obj["candidate"]["evidence"] if complete else exact_window(obj),
            "unequal accelerator result",
        )


def success(row):
    require(row["state"] == "ok" or row["state"] in REJECT, "unknown accelerator state")
    if row["state"] != "ok":
        require(
            set(row) == {"state", "detail_sha"} and digest(row["detail_sha"]), "missing failure detail"
        )
        return False
    return True


def shortlist(profiles):
    require(set(profiles) == set(acc.CANDIDATES), "incomplete accelerator sweep")
    scores = {}
    for name, rec in profiles.items():
        if not success(rec):
            continue
        require(
            rec["parity"] == policy()["parity_steps"] and len(rec["rounds"]) == ROUNDS, "step parity"
        )
        ratios = []
        for row in rec["rounds"]:
            valid_pairs(row, WINDOWS, False)
            ratios.append(speed(row, WINDOWS))
        if median(ratios) >= MIN_RATIO:
            scores[name] = median(ratios)
    return sorted(scores, key=lambda k: (-scores[k], k))


def passed(rec):
    if not success(rec):
        return False
    valid_pairs(rec["pairs"], FINAL, True)
    return speed(rec["pairs"], FINAL) >= MIN_RATIO


def verify(rec, base):
    obj = {k: v for k, v in rec.items() if k != "receipt"}
    require(
        rec["receipt"] == signature(obj)
        and obj["machine"] == signature(base)
        and obj["policy"] == policy(),
        "accelerator record does not match environment",
    )
    ranked = shortlist(obj["profiles"])
    selected = "eager"
    expected = []
    for name in ranked:
        expected.append(name)
        if passed(obj["confirmations"][name]):
            selected = name
            break
    require(
        set(obj["confirmations"]) == set(expected) and obj["selected"] == selected,
        "wrong or unconfirmed accelerator",
    )
    return selected


def classify(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        msg = str(exc).lower()
        if (
            getattr(exc, "error_code", None) == 906
            or "streamcaptureimplicit" in msg
            or "legacy stream depend" in msg
        ):
            return "cuda_906"
        exc = exc.__cause__ or exc.__context__
    return "runtime"


def rejected(kind, text):
    return dict(state=kind, detail_sha=SHA(text.encode("utf8")))


def child():
    args = argparse.ArgumentParser()
    args.add_argument("stage", choices=("profile", "confirm"))
    args.add_argument("engine", choices=acc.CANDIDATES)
    args.add_argument("work", type=Path)
    args.add_argument("assets", type=Path)
    args.add_argument("out", type=Path)
    args.add_argument("key")
    args.add_argument("physical")
    arg = args.parse_args()

    def emit(msg):
        if (arg.work / "pause").exists():
            raise KeyboardInterrupt()
        print(msg, flush=True)

    require(
        torch.cuda.is_available() and "5060 ti" in torch.cuda.get_device_name().lower(),
        "qualification needs original CUDA device",
    )
    fit.configure("cuda")
    phys = source("floor", arg.assets, pinned=True)
    require(signature(material_hash(phys)) == arg.physical, "qualification source")
    # Separate unexpected interpreter errors from a driver terminating a live CUDA trial.
    put(arg.out.with_suffix(".started"), dict(key=arg.key))
    try:
        if arg.stage == "profile":
            rec = profile(arg.engine, phys, emit)
        else:
            rec = confirm(arg.engine, phys, emit, arg.out.parent)
    except (Different, RuntimeError) as exc:
        msg = traceback.format_exc()
        kind = "mismatch" if isinstance(exc, Different) else classify(exc)
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            kind = "memory"
        if kind == "runtime" and "captur" in msg.lower():
            kind = "capture"
        arg.out.with_suffix(".error.log").write_bytes(msg.encode("utf8"))
        rec = rejected(kind, msg)
        emit(f"{arg.engine} disqualified: {kind} ({str(exc)[:180]})")
    put(arg.out, dict(key=arg.key, value=rec))


def launch(arg, spec, stage, engine, emit):
    machine = signature(spec)
    key = signature([machine, policy(), stage, engine])
    folder = arg.work / "qualification" / machine[:16]
    folder.mkdir(exist_ok=True, parents=True)
    cache = folder / f"{stage}-{engine}.json"
    if not cache.exists():
        emit(f"isolated CUDA {stage} {engine}")
        # A capture error may leave CUDA in a sticky failed state. Do not run another
        # candidate or the formal queue in that process.
        with TemporaryDirectory(dir=folder) as tmp:
            path = Path(tmp) / "trial.json"
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                stage,
                engine,
                str(arg.work),
                str(arg.assets),
                str(path),
                key,
                signature(spec["materials"]["floor"]),
            ]
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace"
            )
            try:
                with proc.stdout:
                    for line in proc.stdout:
                        emit(f"pilot {engine} {line.rstrip()}")
                code = proc.wait()
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait()
                raise
            if (arg.work / "pause").exists() or code in (75, 130, -2, -1073741510, 3221225786):
                raise KeyboardInterrupt()
            if code:
                started = path.with_suffix(".started")
                require(
                    started.is_file()
                    and read(started) == dict(key=key)
                    and (code < 0 or code >= 2**31),
                    f"qualification worker exited {code}",
                )
                rec = rejected("driver_exit", str(code))
            else:
                result = read(path)
                require(result["key"] == key, "stale accelerator worker")
                rec = result["value"]
                if not success(rec):
                    err = path.with_suffix(".error.log").read_bytes()
                    require(SHA(err) == rec["detail_sha"], "failure fingerprint")
                    fit.atomic(cache.with_suffix(".error.log"), err)
        put(cache, dict(key=key, result=rec, digest=signature(rec)))
    data = read(cache)
    require(
        data["key"] == key and data["digest"] == signature(data["result"]), "changed accelerator trial"
    )
    rec = data["result"]
    text = rec["state"]
    if success(rec):
        if stage == "profile":
            ratio = median(speed(z, WINDOWS) for z in rec["rounds"])
        else:
            ratio = speed(rec["pairs"], FINAL)
        text += f" weighted training {ratio:.3f}x"
    emit(f"{stage} {engine}: {text}")
    return rec


def qualify(arg, spec, emit):
    path = arg.work / "acceleration.json"
    if not path.is_file():
        require(arg.action == "check", "run check to qualify acceleration first")
        require(
            not any((arg.work / k).exists() for k in ("check.json", "formal.json", "smoke.json")),
            "missing engine selection in existing run; restore the original work folder",
        )
        profiles = {k: launch(arg, spec, "profile", k, emit) for k in acc.CANDIDATES}
        confirmations = {}
        selected = "eager"
        for k in shortlist(profiles):
            confirmations[k] = launch(arg, spec, "confirm", k, emit)
            if passed(confirmations[k]):
                selected = k
                break
        out = dict(
            machine=signature(spec),
            policy=policy(),
            selected=selected,
            profiles=profiles,
            confirmations=confirmations,
        )
        out["receipt"] = signature(out)
        verify(out, spec)
        put(path, out)
    rec = read(path)
    selected = verify(rec, spec)
    if selected == "eager":
        emit("ENGINE eager (no accelerator cleared parity and speed gates)")
    else:
        ratio = speed(rec["confirmations"][selected]["pairs"], FINAL)
        emit(f"ENGINE {selected} training pilot {ratio:.3f}x (not end-to-end)")
        emit(
            f"Single-material projection {hours(rec):.2f} h training only. Encoding and validation additional."
        )
    return rec


if __name__ == "__main__":
    try:
        child()
    except KeyboardInterrupt:
        sys.exit(75)
