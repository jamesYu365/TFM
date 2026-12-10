"""One reusable evaluation queue for small selections and full official suites."""

import argparse
import concurrent.futures
import contextlib
import fcntl
import gc
import hashlib
import importlib
import importlib.metadata
import io
import json
import os
import queue
import random
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter, deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tfm.data import evaluation_split
from tfm.evaluation.metrics import task_metrics
from tfm.io import read_yaml, resources, sha256, write_json
from tfm.models.adapters import AdapterSession, create_adapter
from tfm.paths import PROJECT_ROOT, Paths
from tfm.tracking.external import loaded_repositories
from tfm.tracking.run import Run, code_state

MARKER = "TFM_RESULT "
PACKAGES = {
    "tabicl": "tabicl",
    "causilo": "causilo",
    "kumo": "structured-data-models",
    "tabpfn": "tabpfn",
    "limix": "ldm-limix",
}
MODULES = {"kumo": "sdm", "limix": "ldm_limix"}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def external_state(strict, session=None):
    if session is not None and getattr(session, "module_count", None) == len(sys.modules):
        return session.external
    repositories = loaded_repositories()
    for value in repositories.values():
        state = code_state(value["path"])
        if strict and (state["status"] or state["head"] != value["spec"]["rev"]):
            raise ValueError("Strict evaluation requires clean, pinned loaded external source")
        value["path"] = str(value["path"])
    if session is not None:
        session.module_count, session.external = len(sys.modules), repositories
    return repositories


def configure_worker_memory():
    """Refresh capacity at task boundaries without stealing parallel peers' shares."""
    free, total = torch.cuda.mem_get_info()
    reserve = int(float(os.environ.get("TFM_GPU_RESERVE_GIB", "4")) * 2**30)
    parallelism = int(os.environ.get("TFM_GPU_WORKERS", "1"))
    available = free + torch.cuda.memory_reserved() - reserve
    if parallelism == 1:
        # Cached tensors already belong to this process. Include them when refreshing
        # its total allowance; the coordinator's startup snapshot can become stale.
        budget = available
    else:
        # Peers can still grow into their assigned shares. Do not divide remaining
        # free memory again, or let an early worker claim peers' unused capacity.
        assigned = int(os.environ["TFM_GPU_BUDGET_BYTES"])
        budget = min(assigned, available)
    if budget < 2**30:
        raise RuntimeError("Not enough free GPU memory for this worker")
    torch.cuda.set_per_process_memory_fraction(budget / total)
    return budget, reserve, parallelism


def worker(job, session=None):
    job_started = time.perf_counter()
    random.seed(job["seed"])
    np.random.seed(job["seed"])
    torch.manual_seed(job["seed"])
    torch.set_num_threads(job["threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Each evaluation worker requires exactly one visible GPU")
    budget, reserve, parallelism = configure_worker_memory()
    train, test, y_train, y_test, regression, categorical, data_meta = evaluation_split(
        job["dataset"]
    )
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    started = time.perf_counter()
    factory = create_adapter if session is None else session.get
    adapter, model_meta = factory(
        job["family"], job["model"], regression, categorical, job["seed"], job["threads"]
    )
    if job["family"] == "tabicl":
        model_meta["effective_preprocess_jobs"] = adapter.preprocess_jobs
    torch.cuda.synchronize()
    load_ms = (time.perf_counter() - started) * 1000
    external_state(job["strict"], session)
    with torch.inference_mode():
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        adapter.fit(train, y_train)
        torch.cuda.synchronize()
        fit_ms = (time.perf_counter() - started) * 1000
        if job["family"] == "tabpfn":
            model_meta["effective_n_estimators"] = adapter.model.n_estimators_
            model_meta["max_features_per_estimator"] = [
                transform.max_features_per_estimator
                for transform in adapter.model.inference_config_.PREPROCESS_TRANSFORMS
            ]
        if hasattr(adapter, "stypes"):
            model_meta["training_stypes"] = {
                key: str(value) for key, value in adapter.stypes.items()
            }
        started = time.perf_counter()
        prediction = np.asarray(adapter.predict(test))
        torch.cuda.synchronize()
        predict_ms = (time.perf_counter() - started) * 1000
        if job["family"] == "limix":
            model_meta.update(adapter.inference_metadata())
    repositories = external_state(job["strict"], session)
    classes = None if regression else np.arange(len(np.unique(y_train)))
    metrics = task_metrics(y_test, prediction, classes)
    if not regression and len(classes) > 2:
        from sklearn.metrics import roc_auc_score

        if len(np.unique(y_test)) == len(classes):
            metrics["auroc_ovr_macro"] = float(roc_auc_score(y_test, prediction, multi_class="ovr"))
    package = importlib.metadata.distribution(PACKAGES[job["family"]])
    module = importlib.import_module(MODULES.get(job["family"], job["family"]))
    return {
        "status": "completed",
        "metrics": metrics,
        "model": model_meta,
        "dataset_metadata": data_meta,
        "shapes": {"train": list(train.shape), "test": list(test.shape)},
        "timing": {
            "constructor_ms": load_ms,
            "fit_ms": fit_ms,
            "model_load_ms": None,
            "stage_note": "Weights may load lazily; timings follow public API boundaries",
            "first_predict_ms": predict_ms,
            "predict_e2e_ms": [predict_ms],
            "warmup": 0,
            "scope": "refitted context prediction; worker/model may be warm",
            "worker_mode": "isolated" if session is None else "persistent",
            "worker_job_ms": (time.perf_counter() - job_started) * 1000,
            "limix_context_in_predict": job["family"] == "limix",
        },
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "environment": {
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "compile_cache": {
                name: os.environ.get(name)
                for name in ["TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"]
            },
            "gpu": torch.cuda.get_device_name(),
            "visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "memory_budget_mib": budget / 2**20,
            "memory_reserve_mib": reserve / 2**20,
            "memory_budget_policy": "live_single_worker_or_coordinated_parallel_share",
            "gpu_sharing": "allowed; allocated by currently free memory",
            "workers_per_gpu": parallelism,
            "driver_version": subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    os.environ["CUDA_VISIBLE_DEVICES"],
                    "--query-gpu=driver_version",
                    "--format=csv,noheader",
                ],
                text=True,
            ).strip(),
            "package": PACKAGES[job["family"]],
            "worker_pid": os.getpid(),
            "version": package.version,
            "module_file": module.__file__,
            "direct_url": json.loads(package.read_text("direct_url.json") or "{}"),
        },
        "external": repositories,
        "y_true": y_test.tolist(),
        "predictions": prediction.tolist(),
    }


def available_gpus():
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    reserve_mib = float(os.environ.get("TFM_GPU_RESERVE_GIB", "4")) * 1024
    return [
        int(parts[0])
        for line in output.splitlines()
        if (parts := [part.strip() for part in line.split(",")])
        and int(parts[1]) > reserve_mib + 1024
    ]


def device_memory_budget(gpu, workers):
    """Assign equal caps from one device snapshot while all our device peers are stopped."""
    free_mib = int(
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(gpu),
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
    )
    reserve = int(float(os.environ.get("TFM_GPU_RESERVE_GIB", "4")) * 2**30)
    return max(0, (free_mib * 2**20 - reserve) // workers)


def execute_job(job, gpu, timeout, session=None):
    if session is not None:
        return session.run(job, timeout)
    deadline = time.monotonic() + 5
    while gpu not in available_gpus():
        if time.monotonic() >= deadline:
            return {
                "status": "failed",
                "error": f"GPU {gpu} has insufficient remaining memory; task was not started",
            }, "Insufficient free memory"
        time.sleep(0.5)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "HF_HUB_OFFLINE": "1",
        "OMP_NUM_THREADS": str(job["threads"]),
        "MKL_NUM_THREADS": str(job["threads"]),
        "OPENBLAS_NUM_THREADS": str(job["threads"]),
        "NUMBA_NUM_THREADS": str(job["threads"]),
        "NUMEXPR_NUM_THREADS": str(job["threads"]),
        "TOKENIZERS_PARALLELISM": "false",
        "TABPFN_DISABLE_TELEMETRY": "1",
    }
    try:
        process = subprocess.Popen(
            [sys.executable, "-m", "tfm.evaluation.evaluate", "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            start_new_session=True,
        )
        try:
            stdout, stderr = process.communicate(json.dumps(job), timeout=timeout)
        except BaseException:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise
        lines = stdout.splitlines()
        records = [line[len(MARKER) :] for line in lines if line.startswith(MARKER)]
        log = "\n".join(line for line in lines if not line.startswith(MARKER)) + stderr
        if records:
            return json.loads(records[-1]), log
        return {
            "status": "failed",
            "error": f"Worker exit {process.returncode}: {log[-2000:]}",
        }, log
    except subprocess.TimeoutExpired:
        return {"status": "failed", "error": f"Timeout after {timeout} seconds"}, "worker timeout"


class PersistentWorker:
    """A single sequential JSON request stream per GPU, restarted after timeout/OOM/crash."""

    def __init__(self, gpu, threads, parallelism=1):
        self.gpu, self.threads = gpu, threads
        self.parallelism = parallelism
        self.memory_budget = None
        self.process = None

    def start(self):
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": str(self.gpu),
            "TFM_GPU_WORKERS": str(self.parallelism),
            "HF_HUB_OFFLINE": "1",
            "TABPFN_MODEL_CACHE_SIZE": "1",
            "TABPFN_DISABLE_TELEMETRY": "1",
            "TOKENIZERS_PARALLELISM": "false",
            **{
                name: str(self.threads)
                for name in [
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "NUMBA_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                ]
            },
        }
        if self.memory_budget is not None:
            env["TFM_GPU_BUDGET_BYTES"] = str(self.memory_budget)
        self.process = subprocess.Popen(
            [sys.executable, "-u", "-m", "tfm.evaluation.evaluate", "--worker-loop"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=env,
            start_new_session=True,
        )
        self.messages = queue.Queue()
        process, messages = self.process, self.messages

        def read():
            try:
                for line in process.stdout:
                    messages.put(line)
            except (OSError, ValueError):
                pass
            finally:
                messages.put(None)

        threading.Thread(target=read, daemon=True).start()

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            self.process.wait()
            self.process.stdin.close()
            self.process.stdout.close()
            self.process = None

    def run(self, job, timeout):
        started = time.perf_counter()
        try:
            if self.process is None or self.process.poll() is not None:
                self.close()
                self.start()
            self.process.stdin.write(json.dumps(job) + "\n")
            self.process.stdin.flush()
            deadline = None if timeout is None else time.monotonic() + timeout
            while True:
                line = self.messages.get(
                    timeout=None if deadline is None else max(0, deadline - time.monotonic())
                )
                if line is None:
                    raise RuntimeError("Persistent worker exited before returning a result")
                if line.startswith(MARKER):
                    result = json.loads(line[len(MARKER) :])
                    log = result.pop("worker_log", "")
                    result["worker_wall_ms"] = (time.perf_counter() - started) * 1000
                    if result["status"] not in {"completed", "unsupported"}:
                        self.close()
                    return result, log
        except (queue.Empty, BrokenPipeError, OSError, RuntimeError) as error:
            self.close()
            return {
                "status": "failed",
                "error": str(error) or f"Timeout after {timeout} seconds",
            }, str(error)


def is_cuda_oom(error):
    """Some model libraries re-raise CUDA OOM as RuntimeError, keeping its cause/text."""
    visited = set()
    while error is not None and id(error) not in visited:
        visited.add(id(error))
        if isinstance(error, torch.OutOfMemoryError):
            return True
        if isinstance(error, RuntimeError) and "cuda" in str(error).lower():
            if "out of memory" in str(error).lower() or "out_of_memory" in str(error).lower():
                return True
        error = error.__cause__ or error.__context__
    return False


def worker_loop():
    session = AdapterSession()
    for line in sys.stdin:
        if not line.strip():
            continue
        log = io.StringIO()
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                result = worker(json.loads(line), session)
            except Exception as error:
                result = {
                    "status": "unsupported"
                    if isinstance(error, NotImplementedError)
                    else "oom"
                    if is_cuda_oom(error)
                    else "failed",
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                }
                session.clear()
                gc.collect()
        result["worker_log"] = log.getvalue()[-20000:]
        print(MARKER + json.dumps(result, allow_nan=False), flush=True)


def selected_datasets(args, config):
    catalog = pd.read_parquet(Paths.resolve().data / "catalog.parquet")
    suites = args.suite or (["tabarena", "beyondarena", "talent"] if args.all else ["beyondarena"])
    catalog = catalog[catalog.suite.isin(suites)].copy()
    # Interleave suites by table size, rather than blocking the entire queue on large tables.
    catalog = catalog.sort_values(["n_rows", "n_cols"], kind="stable")
    tasks = (
        args.tasks.split(",")
        if args.tasks
        else None
        if args.all
        else config["tier0_smoke"]["tasks"]
    )
    if tasks is not None:
        catalog = catalog[catalog.task_id.astype(str).isin(tasks)]
        missing = set(tasks) - set(catalog.task_id.astype(str))
        if missing:
            raise ValueError(f"Unprepared tasks in requested suites: {sorted(missing)}")
    selected = []
    for row in catalog.to_dict("records"):
        item = {"suite": row["suite"], "task": str(row["task_id"]), "repeat": 0, "fold": 0}
        if row["suite"] == "beyondarena":
            item["text_modality"] = None if pd.isna(row["has_text"]) else bool(row["has_text"])
            if item["text_modality"] is not False or row.get("has_datetime") is True:
                item["input_policy"] = "official-text-cache-skrub-datetime-v1"
        if row["suite"] == "talent":
            item["subset"] = row["subset"]
        if args.all_splits and row["suite"] == "tabarena":
            receipt = read_yaml(Path(row["path"]) / "receipt.json")
            for split in receipt["split_sha256"]:
                repeat, fold = split.split("-")
                selected.append({**item, "repeat": int(repeat[1:]), "fold": int(fold[1:])})
        elif args.all_splits and row["suite"] == "beyondarena":
            splits = json.loads(
                (
                    Path(row["path"]) / "experiment_metadata.predictive-ml-splits-mold-v1.json"
                ).read_text()
            )["splits"]
            selected.extend(
                {**item, "repeat": int(r), "fold": int(f)}
                for r, folds in splits.items()
                for f in folds
            )
        else:
            selected.append(item)
    return selected


def read_results(path):
    if not path.exists():
        return {}
    records = {}
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            record.pop("predictions", None)
            record.pop("y_true", None)
            records[record["job_id"]] = record
    return records


def reuse_results(previous, jobs, executions):
    """Explicit opt-in for older executions whose predictions were compared numerically."""
    for job in jobs:
        if previous.get(job["job_id"], {}).get("status") == "completed":
            continue
        for execution in executions:
            old_job = {k: v for k, v in job.items() if k != "job_id"}
            old_job["execution"] = execution
            old = previous.get(fingerprint(old_job))
            if old is None and job["family"] == "tabicl" and "preprocess_jobs" in job["model"]:
                # Explicit reuse only: column fits are independent and were compared exactly.
                old_job["model"] = {k: v for k, v in job["model"].items() if k != "preprocess_jobs"}
                old = previous.get(fingerprint(old_job))
            if (
                old is None
                and job["family"] == "tabpfn"
                and job["model"].get("ignore_pretraining_limits") is True
            ):
                # Passing the guard never changed predictions of already successful jobs.
                old_job["model"] = {
                    k: v for k, v in job["model"].items() if k != "ignore_pretraining_limits"
                }
                old = previous.get(fingerprint(old_job))
            if old and old["status"] == "completed":
                # Keep the record's original execution/commit provenance; never rewrite it.
                previous[job["job_id"]] = old
                break


def evaluate(args):
    configuration = read_yaml(args.config)
    config = configuration["evaluation"]
    os.environ["TFM_GPU_RESERVE_GIB"] = str(config.get("gpu_memory_reserve_gib", 4))
    families = args.models.split(",") if args.models else list(config["models"])
    if set(families) - set(config["models"]):
        raise ValueError("Unknown model family")
    datasets = selected_datasets(args, configuration)
    if not datasets:
        raise ValueError("No datasets selected")
    free = available_gpus()
    gpus = [int(g) for g in args.gpus.split(",")] if args.gpus else free
    if not gpus or len(set(gpus)) != len(gpus) or set(gpus) - set(free):
        raise ValueError(f"Select distinct GPUs with enough free memory; available: {free}")
    source = {
        str(p.relative_to(PROJECT_ROOT)): sha256(p) for p in (PROJECT_ROOT / "src").rglob("*.py")
    }
    execution = fingerprint(
        {"source": source, "lock": sha256(PROJECT_ROOT / "uv.lock"), "resources": resources()}
    )
    jobs = []
    for dataset in datasets:
        for family in families:
            job = {
                "family": family,
                "model": config["models"][family],
                "dataset": dataset,
                "seed": config["seed"],
                "threads": config["threads"],
                "strict": args.strict,
                "execution": execution,
            }
            job["job_id"] = fingerprint(job)
            jobs.append(job)
    tables = {
        (d["suite"], d.get("subset"), d["task"]): index
        for index, d in reversed(list(enumerate(datasets)))
    }
    jobs.sort(
        key=lambda j: (
            tables[(j["dataset"]["suite"], j["dataset"].get("subset"), j["dataset"]["task"])],
            families.index(j["family"]),
            j["dataset"].get("repeat", 0),
            j["dataset"].get("fold", 0),
        )
    )
    root = Paths.resolve().outputs / "evaluation"
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resume = args.resume
        if not resume and not args.new_run:
            existing = sorted(root.glob("*/metadata.json"), key=lambda p: p.stat().st_mtime)
            resume = str(existing[-1].parent) if existing else None
        if resume and Path(resume).resolve().parent != root.resolve():
            raise ValueError("Resume must refer to a run inside outputs/evaluation")
        reuse_executions = getattr(args, "reuse_execution", None) or []
        run = Run(
            {
                **config,
                "datasets": datasets,
                "families": families,
                "reuse_executions": reuse_executions,
            },
            sweep_id="evaluation",
            strict=args.strict,
            resume=resume,
        )
        path = run.path / "results.jsonl"
        previous = read_results(path)
        reuse_results(previous, jobs, reuse_executions)
        pending = deque(
            j
            for j in jobs
            if previous.get(j["job_id"], {}).get("status") not in {"completed", "unsupported"}
        )
        total = sum(previous.get(j["job_id"], {}).get("status") == "completed" for j in jobs)
        print(f"Output: {run.path}; completed {total}/{len(jobs)}; GPUs {gpus}", flush=True)

        def save_progress():
            current = [previous[j["job_id"]] for j in jobs if j["job_id"] in previous]
            counts = dict(Counter(r["status"] for r in current))
            write_json(
                run.path / "metrics.json",
                {
                    "total": len(jobs),
                    "finished": len(current),
                    "pending": len(jobs) - len(current),
                    "status_counts": counts,
                },
            )
            pd.DataFrame(
                [
                    {
                        "family": r["family"],
                        "execution": r["execution"],
                        **r["dataset"],
                        "status": r["status"],
                        **r.get("metrics", {}),
                        "error": r.get("error"),
                    }
                    for r in current
                ]
            ).to_csv(run.path / "summary.csv", index=False)

        save_progress()
        added = 0
        workers_per_gpu = int(config.get("workers_per_gpu", 1))
        if workers_per_gpu < 1 or workers_per_gpu > 4:
            raise ValueError("workers_per_gpu must be between 1 and 4")
        if workers_per_gpu > 1 and not config.get("persistent_workers", True):
            raise ValueError("Multiple GPU workers require persistent_workers")
        slots = [(gpu, index) for gpu in gpus for index in range(workers_per_gpu)]
        sessions = (
            {slot: PersistentWorker(slot[0], config["threads"], workers_per_gpu) for slot in slots}
            if config.get("persistent_workers", True)
            else {}
        )
        parallelism = dict.fromkeys(gpus, workers_per_gpu)
        retries = {gpu: deque() for gpu in gpus}
        serial_tables = set()
        table_peaks = {}

        def table_key(job):
            dataset = job["dataset"]
            return (job["family"], dataset["suite"], dataset.get("subset"), dataset["task"])

        # Previously measured peaks avoid repeating a known oversized parallel request.
        parallel_limit_mib = config.get("parallel_max_peak_gib", 24) * 1024
        for record in previous.values():
            key = table_key(record)
            table_peaks[key] = max(table_peaks.get(key, 0), record.get("peak_allocated_mib", 0))
            if (
                record.get("status") == "oom"
                or record.get("retry_single_worker")
                or is_cuda_oom(RuntimeError(record.get("error", "")))
            ):
                serial_tables.add(key)
        stopping = threading.Event()
        previous_signal = signal.signal(signal.SIGUSR1, lambda *_: stopping.set())
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(slots)) as pool:
                active = {}

                def submit(gpu):
                    if stopping.is_set():
                        return
                    busy = {slot for slot, _ in active.values()}
                    for index in range(workers_per_gpu):
                        candidates = retries[gpu] or pending
                        if not candidates:
                            break
                        job = candidates[0]
                        key = table_key(job)
                        peak = table_peaks.get(key, 0)
                        desired = (
                            1
                            if key in serial_tables or peak > parallel_limit_mib
                            else min(2, workers_per_gpu)
                            if peak > parallel_limit_mib / 2
                            else workers_per_gpu
                        )
                        desired = min(
                            desired,
                            config.get("model_workers_per_gpu", {}).get(
                                job["family"], workers_per_gpu
                            ),
                        )
                        needs_budget = bool(sessions) and sessions[(gpu, 0)].memory_budget is None
                        if desired != parallelism[gpu] or needs_budget:
                            if any(slot[0] == gpu for slot in busy):
                                return
                            # Switch budgets only after peers drain, releasing cached weights.
                            for slot, session in sessions.items():
                                if slot[0] == gpu:
                                    session.close()
                                    session.parallelism = desired
                            if sessions:
                                budget = device_memory_budget(gpu, desired)
                                for slot, session in sessions.items():
                                    if slot[0] == gpu:
                                        session.memory_budget = budget
                            parallelism[gpu] = desired
                        if index >= desired:
                            break
                        slot = (gpu, index)
                        if slot in busy:
                            continue
                        candidates.popleft()
                        print(
                            f"Start GPU {gpu} worker {slot[1]}: "
                            f"{job['family']} / {job['dataset']['task']}",
                            flush=True,
                        )
                        active[
                            pool.submit(
                                execute_job, job, gpu, config["timeout_seconds"], sessions.get(slot)
                            )
                        ] = (
                            slot,
                            job,
                        )
                        busy.add(slot)

                for gpu in gpus:
                    submit(gpu)
                while active:
                    done, _ = concurrent.futures.wait(
                        active, return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    for future in done:
                        slot, job = active.pop(future)
                        gpu = slot[0]
                        result, log = future.result()
                        key = table_key(job)
                        table_peaks[key] = max(
                            table_peaks.get(key, 0), result.get("peak_allocated_mib", 0)
                        )
                        if result["status"] == "oom" and parallelism[gpu] > 1:
                            serial_tables.add(table_key(job))
                            retries[gpu].append(job)
                            result["retry_note"] = "Drain device and retry with one worker"
                        record = {**job, **result, "gpu": gpu, "attempt_id": run.attempt_id}
                        if record.get("external"):
                            run.capture_external(record["external"])
                        with path.open("a") as stream:
                            stream.write(json.dumps(record, allow_nan=False) + "\n")
                            stream.flush()
                        with (run.path / "workers.log").open("a") as stream:
                            stream.write(f"\n{job['family']} / {job['dataset']}\n{log}\n")
                        previous[job["job_id"]] = {
                            key: value
                            for key, value in record.items()
                            if key not in {"predictions", "y_true"}
                        }
                        total += result["status"] == "completed"
                        added += 1
                        if added % 25 == 0:
                            save_progress()
                        print(
                            f"{result['status']} {job['family']} / {job['dataset']['task']}: "
                            f"{result.get('metrics', result.get('error'))} ({total}/{len(jobs)})",
                            flush=True,
                        )
                        submit(gpu)
            save_progress()
            if stopping.is_set():
                run.finish(
                    "stopped",
                    {
                        "total": len(jobs),
                        "completed": total,
                        "note": "Queue drained on SIGUSR1; pending jobs remain resumable",
                    },
                )
                return 0
            current = [previous[j["job_id"]] for j in jobs]
            failed = sum(r["status"] != "completed" for r in current)
            run.finish(
                "failed" if failed else "completed",
                {"completed": len(jobs) - failed, "failed": failed},
            )
            print(f"Results: {run.path}; completed {len(jobs) - failed}/{len(jobs)}", flush=True)
            return int(bool(failed))
        except Exception as error:
            save_progress()
            run.finish("failed", error=str(error))
            raise
        finally:
            signal.signal(signal.SIGUSR1, previous_signal)
            for session in sessions.values():
                session.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--worker-loop", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--config", default=str(PROJECT_ROOT / "configs/experiments/tiers.yaml"))
    p.add_argument(
        "--gpus", help="Physical GPU indices; sharing allowed if free memory is sufficient"
    )
    p.add_argument("--models", help="Comma-separated model family keys")
    p.add_argument("--suite", action="append", choices=["beyondarena", "tabarena", "talent"])
    p.add_argument("--tasks", help="Comma-separated task IDs; default: configured eight tasks")
    p.add_argument("--all", action="store_true", help="All prepared tasks in selected suites")
    p.add_argument("--all-splits", action="store_true", help="All published outer repeats/folds")
    continuation = p.add_mutually_exclusive_group()
    continuation.add_argument("--resume", help="Continue this run; default: most recent evaluation")
    continuation.add_argument(
        "--new-run", action="store_true", help="Explicitly create another run"
    )
    p.add_argument("--strict", action="store_true")
    p.add_argument(
        "--reuse-execution",
        action="append",
        help="Reuse a numerically verified older execution fingerprint",
    )
    args = p.parse_args()
    if args.worker_loop:
        worker_loop()
    elif args.worker:
        try:
            result = worker(json.load(sys.stdin))
        except Exception as error:
            result = {
                "status": "unsupported"
                if isinstance(error, NotImplementedError)
                else "oom"
                if is_cuda_oom(error)
                else "failed",
                "error": str(error),
                "traceback": traceback.format_exc(),
            }
        print(MARKER + json.dumps(result, allow_nan=False), flush=True)
    else:
        raise SystemExit(evaluate(args))


if __name__ == "__main__":
    main()
