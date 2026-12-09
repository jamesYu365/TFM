"""One real-data vertical slice with explicit timing and provenance."""

import argparse
import json
import os
import subprocess
import time
import traceback

import numpy as np
import torch

from tfm.data.beyondarena import load_split
from tfm.evaluation.metrics import task_metrics
from tfm.io import read_yaml, resources, verify_receipt, write_json
from tfm.models.tabicl import TabICLAdapter, checkpoint_path
from tfm.paths import PROJECT_ROOT, Paths
from tfm.tracking.run import Run


def execute(config, run, profile):
    measure = config["measurement"]
    if measure["device"] != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("This initial benchmark requires CUDA")
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise RuntimeError("Check GPU occupancy and set CUDA_VISIBLE_DEVICES explicitly")
    torch.set_num_threads(measure["threads"])
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = measure["tf32"]
    torch.backends.cudnn.allow_tf32 = measure["tf32"]
    if config["model"]["family"] != "tabicl" or config["dataset"]["suite"] != "beyondarena":
        raise ValueError(
            "Only TabICL/BeyondArena is integrated; other resources are preparation plans"
        )
    path, model_meta = checkpoint_path(config["model"])
    X_train, X_test, y_train, y_test, dataset_meta = load_split(config["dataset"])
    from pathlib import Path

    data_root = Paths.resolve().data / "beyond_arena"
    table_path = Path(dataset_meta["table_path"])
    spec = resources()["datasets"]["beyondarena"]
    for resource in [table_path, *table_path.parent.glob("*.json")]:
        verify_receipt(data_root, str(resource.relative_to(data_root)), spec)
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    adapter = TabICLAdapter(
        config["model"],
        path,
        dataset_meta["problem_type"],
        "cuda",
        measure["threads"],
        config["seed"],
    )
    run.capture_external()
    run.metadata.update(
        {
            "model": model_meta,
            "dataset": dataset_meta,
            "train_shape": list(X_train.shape),
            "test_shape": list(X_test.shape),
            "gpu": torch.cuda.get_device_name(),
            "cuda_runtime": torch.version.cuda,
            "visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "gpu_state": subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,driver_version,memory.used,utilization.gpu",
                    "--format=csv",
                ],
                text=True,
            ),
            "query_repetition": "same query table on every iteration",
            "stage_timing_note": "Internal stages are null; fit includes checkpoint load",
        }
    )

    def timed(fn):
        torch.cuda.synchronize()
        start = time.perf_counter()
        value = fn()
        torch.cuda.synchronize()
        return value, (time.perf_counter() - start) * 1000

    with torch.inference_mode():
        torch.cuda.reset_peak_memory_stats()
        _, context_ms = timed(lambda: adapter.fit(X_train, y_train))
        run.capture_external()
        context_peak = torch.cuda.max_memory_allocated() / 2**20
        resident = torch.cuda.memory_allocated() / 2**20
        predictions, first_ms = timed(lambda: adapter.predict(X_test))
        run.capture_external()
        for _ in range(measure["warmup"]):
            adapter.predict(X_test)
        torch.cuda.synchronize()
        run.capture_external()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(measure["repeats"]):
            predictions, elapsed = timed(lambda: adapter.predict(X_test))
            times.append(elapsed)
        peak = torch.cuda.max_memory_allocated() / 2**20
        reserved = torch.cuda.max_memory_reserved() / 2**20
        if profile:
            if run.path is None:
                raise ValueError("Profiling requires a tracked output directory")
            folder = run.path / "profiles"
            folder.mkdir()
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=True,
                profile_memory=True,
            ) as prof:
                with torch.profiler.record_function("predict_e2e"):
                    adapter.predict(X_test)
                    torch.cuda.synchronize()
            prof.export_chrome_trace(str(folder / "trace.json"))
            (folder / "operators.txt").write_text(
                prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=40)
            )
    classes = None if adapter.regression else adapter.model.classes_
    run.capture_external()
    result = task_metrics(y_test, predictions, classes)
    result.update(
        {
            "predict_median_ms": float(np.median(times)),
            "predict_p95_ms": float(np.percentile(times, 95)),
            "query_rows_per_second": float(len(X_test) / (np.median(times) / 1000)),
            "context_peak_allocated_mib": context_peak,
            "resident_after_fit_mib": resident,
            "warm_peak_allocated_mib": peak,
            "warm_peak_reserved_mib": reserved,
        }
    )
    if run.path:
        write_json(
            run.path / "timings.json",
            {
                "unit": "ms",
                "clock": "perf_counter with CUDA synchronize before/after",
                "context_prepare_ms": context_ms,
                "model_load_ms": None,
                "context_includes_model_load": True,
                "first_predict_ms": first_ms,
                "predict_e2e_ms": times,
                "warmup": measure["warmup"],
                "preprocess_ms": None,
                "h2d_transfer_ms": None,
                "forward_ms": None,
                "d2h_transfer_ms": None,
                "postprocess_ms": None,
            },
        )
        folder = run.path / "predictions"
        folder.mkdir()
        np.save(folder / "predictions.npy", predictions)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", default=str(PROJECT_ROOT / "configs/experiments/tabicl_blood_transfusion.yaml")
    )
    p.add_argument("--sweep-id")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--strict", action="store_true")
    group.add_argument("--no-track", action="store_true")
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    if args.profile and args.no_track:
        p.error("--profile requires tracked outputs")
    config = read_yaml(args.config)
    m = config["measurement"]
    if min(m["warmup"], m["repeats"], m["threads"]) < 1:
        p.error("warmup, repeats and threads must be positive")
    run = Run(config, args.sweep_id, args.strict, args.no_track)
    try:
        result = execute(config, run, args.profile)
        run.finish("completed", result=result)
    except Exception as e:
        if run.path:
            (run.path / "error.log").write_text(traceback.format_exc())
        run.finish("failed", error=str(e))
        raise
    print(json.dumps({"output": str(run.path) if run.path else None, "metrics": result}, indent=2))


if __name__ == "__main__":
    main()
