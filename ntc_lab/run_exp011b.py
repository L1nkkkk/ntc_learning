"""Short commands for a local EXP-011B run. Uses the current Python environment."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
JOBS = ROOT / "runs" / "exp011b_job"
CURRENT = JOBS / "current.json"
DEFAULTS = ["--device", "cuda", "--prepare-missing", "--output", "reports/exp011b"]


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
            print("Another EXP-011B worker is running.")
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
        print(f"pid={os.getpid()} loading PyTorch and EXP-011B", flush=True)
        try:
            from ntc_lab import exp011b
            parser = argparse.ArgumentParser(prog="exp011b")
            exp011b.add_arguments(parser)
            rc = exp011b.run(parser.parse_args(opts))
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
    print(f"EXP-011B {state} | pid={job['pid']} | elapsed={end-job['started']:.0f}s")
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
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "_worker", key, *opts]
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


def main(argv):
    if argv[:1] == ["_worker"]:
        return worker(argv[1], argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "status", "pause"])
    parser.add_argument("options", nargs=argparse.REMAINDER, help="explicit EXP-011B arguments replace defaults")
    args = parser.parse_args(argv)
    if args.action == "start":
        return start(args.options or DEFAULTS)
    return status(pause=args.action == "pause")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
