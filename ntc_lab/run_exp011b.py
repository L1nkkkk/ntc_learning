"""Short commands for a local EXP-011B run. Uses the current Python environment."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
EXPERIMENT = "exp011b"
LABEL = "EXP-011B"
JOBS = ROOT / "runs" / "exp011b_job"
CURRENT = JOBS / "current.json"


@contextmanager
def job_lock():
    """The OS releases this lock even on forced exit. Never signal a PID from an old file."""
    JOBS.mkdir(parents=True, exist_ok=True)
    with (JOBS / "worker.lock").open("a+b") as f:
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError):
            yield False
        else:
            yield True


def current():
    return json.loads(CURRENT.read_text(encoding="utf-8")) if CURRENT.exists() else {}


def worker(key, opts):
    with job_lock() as acquired:
        if not acquired:
            print(f"Another {LABEL} worker is running.")
            return 2
        job = dict(key=key, pid=os.getpid(), started=time.time(), options=opts)

        def mark(state):
            job.update(state=state, updated=time.time())
            tmp = CURRENT.with_suffix(".tmp")
            tmp.write_text(json.dumps(job, indent=2), encoding="utf-8")
            tmp.replace(CURRENT)

        os.environ["NTC_EXP011B_PAUSE_FILE"] = str(JOBS / f"{key}.pause")
        os.environ.setdefault("NTC_ASTCENC_TIMEOUT", "120")
        mark("running")
        print(f"pid={os.getpid()} loading {LABEL}", flush=True)
        try:
            module = import_module("ntc_lab." + EXPERIMENT)
            parser = argparse.ArgumentParser(prog=EXPERIMENT)
            module.add_arguments(parser)
            rc = module.run(parser.parse_args(opts))
        except KeyboardInterrupt:
            print("Paused. Start again with the same options to reuse saved work.", flush=True)
            mark("paused")
            return 130
        except SystemExit as exc:
            rc = exc.code
        except Exception:
            traceback.print_exc()
            mark("failed")
            return 1
        mark("completed" if rc == 0 else "failed")
        return rc


def status(pause=False):
    with job_lock() as free:
        job = current()
    if not job:
        print("No background run recorded.")
        return 0
    key, state = job["key"], job["state"]
    flag = JOBS / f"{key}.pause"
    if state == "running":
        if free:
            state = "interrupted (worker exited without a final status)"
        elif pause:
            flag.touch()
        if not free and flag.exists():
            state = "pause requested (waiting for next safe point)"
    log = JOBS / f"{key}.log"
    end = job["updated"] if job["state"] != "running" else time.time()
    print(f"{LABEL} {state} | pid={job['pid']} | elapsed={end-job['started']:.0f}s")
    print(f"Log: {log}")
    if log.is_file():
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 8192))
            print("\n".join(f.read().decode("utf-8", errors="replace").splitlines()[-12:]))
    return 0


def start(opts):
    with job_lock() as free:
        if not free:
            print("Already running. No new worker started.")
            return status()
    key = uuid4().hex
    log = JOBS / f"{key}.log"
    cmd = [sys.executable, "-u", str(ROOT / f"run_{EXPERIMENT}.py"), "_worker", key, *opts]
    if os.name == "nt":
        platform = dict(creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
    else:
        platform = dict(start_new_session=True)
    with log.open("xb") as output:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=output,
                                stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUTF8="1"), **platform)
    # Wait for registration only. Imports, model recovery and evaluation run in the child.
    for _ in range(50):
        if current().get("key") == key:
            return status()
        if proc.poll() is not None:
            print(log.read_text(encoding="utf-8", errors="replace"))
            return proc.returncode
        time.sleep(.1)
    print(f"Worker {proc.pid} still starting. Check status or {log}")
    return 0


def main(argv, experiment="exp011b"):
    global EXPERIMENT, JOBS, CURRENT, LABEL
    LABEL = {"exp011b": "EXP-011B", "exp012": "EXP-012", "exp013": "EXP-013",
             "exp014": "EXP-014"}[experiment]
    EXPERIMENT = experiment
    JOBS = ROOT / "runs" / (experiment + "_job")
    CURRENT = JOBS / "current.json"
    if argv[:1] == ["_worker"]:
        return worker(argv[1], argv[2:])
    parser = argparse.ArgumentParser(description=f"Background commands for {LABEL}")
    parser.add_argument("action", choices=["start", "status", "pause"])
    parser.add_argument("options", nargs=argparse.REMAINDER, help="explicit arguments replace defaults")
    args = parser.parse_args(argv)
    if args.action == "start":
        defaults = [] if experiment == "exp013" else [
            "--device", "cuda", "--prepare-missing", "--output", "reports/" + experiment]
        return start(args.options or defaults)
    return status(pause=args.action == "pause")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
