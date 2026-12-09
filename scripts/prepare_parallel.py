"""Prepare remaining Hub resources concurrently, with separate logs and status."""

import argparse
import concurrent.futures
import os
import subprocess
import sys
import threading

from tfm.io import write_json
from tfm.paths import Paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    if not 1 <= args.workers <= 4:
        p.error("workers must be between 1 and 4")
    paths = Paths.resolve()
    logs = paths.data / "preparation-logs"
    logs.mkdir(parents=True, exist_ok=True)
    jobs = [("models", name) for name in ["causilo", "kumo", "tabpfn", "limix"]]
    jobs += [("datasets", "beyondarena")]
    state = {name: {"status": "queued"} for _, name in jobs}
    lock = threading.Lock()

    def update(name, **values):
        with lock:
            state[name].update(values)
            write_json(paths.data / "parallel-preparation.json", state)
        print(name, values, flush=True)

    def run(job):
        kind, name = job
        log = logs / f"{name}.log"
        update(name, status="running", log=str(log))
        with log.open("a") as stream:
            result = subprocess.run(
                [sys.executable, "-u", "-m", "tfm.data.prepare", kind, name, "--execute"],
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
                stdout=stream,
                stderr=stream,
            )
        update(
            name,
            status="completed" if result.returncode == 0 else "failed",
            exit_code=result.returncode,
        )
        return result.returncode

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        codes = list(pool.map(run, jobs))
    raise SystemExit(1 if any(codes) else 0)


if __name__ == "__main__":
    main()
