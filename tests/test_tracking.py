import subprocess

import pytest

from tfm.tracking.run import code_state, snapshot


def test_strict_rejects_dirty_source(monkeypatch):
    from tfm.tracking.run import Run

    monkeypatch.setattr("tfm.tracking.run.code_state", lambda: {"status": " M src/tfm/x.py"})
    with pytest.raises(ValueError, match="clean Git"):
        Run({"name": "example"}, strict=True)


def test_strict_cannot_disable_tracking():
    from tfm.tracking.run import Run

    with pytest.raises(ValueError, match="mutually exclusive"):
        Run({"name": "example"}, strict=True, no_track=True)


def test_snapshot_includes_staged_unstaged_and_untracked(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()

    def command(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])

    command("init", "-b", "main")
    command("config", "user.name", "Test")
    command("config", "user.email", "test@example.invalid")
    (repo / "a.py").write_text("x = 1\n")
    (repo / "b.py").write_text("y = 1\n")
    command("add", ".")
    command("commit", "-m", "initial")
    (repo / "a.py").write_text("x = 2\n")
    command("add", "a.py")
    (repo / "b.py").write_text("y = 3\n")
    (repo / "c.py").write_text("z = 4\n")
    (repo / "kernel.cu").write_text("// kernel source\n")
    destination = tmp_path / "snapshot"
    snapshot(destination, code_state(repo), root=repo)
    patch = (destination / "uncommitted.patch").read_text()
    assert "+x = 2" in patch
    assert "+y = 3" in patch
    assert (destination / "untracked/c.py").read_text() == "z = 4\n"
    assert (destination / "untracked/kernel.cu").read_text() == "// kernel source\n"
    command("reset", "--hard", "HEAD")
    command("apply", "--check", str(destination / "uncommitted.patch"))


@pytest.mark.parametrize("workers,oom", [(1, False), (2, False), (2, True), (4, False), (4, True)])
def test_evaluation_resume_and_bounded_workers(tmp_path, monkeypatch, workers, oom):
    import threading
    import time
    from types import SimpleNamespace

    import yaml

    from tfm.evaluation import evaluate

    monkeypatch.setenv("TFM_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setattr(evaluate, "available_gpus", lambda: [0, 1])
    monkeypatch.setattr(
        evaluate, "device_memory_budget", lambda gpu, workers: 80 * 2**30 // workers
    )
    monkeypatch.setattr(
        evaluate,
        "selected_datasets",
        lambda *args: [{"suite": "beyondarena", "task": name} for name in ["one", "two"]],
    )
    config = tmp_path / "evaluation.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "evaluation": {
                    "name": "evaluation",
                    "models": {"tabicl": {}, "kumo": {}},
                    "seed": 42,
                    "threads": 1,
                    "timeout_seconds": 10,
                    "workers_per_gpu": workers,
                }
            }
        )
    )
    mutex = threading.Lock()
    active = {0: 0, 1: 0}
    calls = []
    max_active = {0: 0, 1: 0}

    def execute(job, gpu, timeout, session=None):
        with mutex:
            active[gpu] += 1
            parallelism = session.parallelism
            assert active[gpu] <= parallelism <= workers
            max_active[gpu] = max(max_active[gpu], active[gpu])
            calls.append((job["family"], job["dataset"]["task"]))
        time.sleep(0.01)
        with mutex:
            active[gpu] -= 1
        if oom and parallelism > 1 and job["dataset"]["task"] == "one":
            return {"status": "oom", "error": "simulated capacity limit"}, "test OOM"
        return {"status": "completed", "metrics": {"accuracy": 1.0}}, "test log"

    monkeypatch.setattr(evaluate, "execute_job", execute)
    args = SimpleNamespace(
        config=config,
        models=None,
        gpus="0,1",
        resume=None,
        new_run=False,
        strict=False,
    )
    assert evaluate.evaluate(args) == 0
    runs = list((tmp_path / "outputs/evaluation").glob("*/metadata.json"))
    assert len(runs) == 1
    results = runs[0].parent / "results.jsonl"
    original = results.read_bytes()
    call_count = len(calls)
    assert call_count == (6 if oom else 4)
    assert max(max_active.values()) == workers
    import json

    rows = [json.loads(line) for line in original.splitlines()]
    completed = [r for r in rows if r["status"] == "completed"]
    assert len(completed) == 4
    assert len({r["job_id"] for r in completed}) == 4
    if oom:
        assert sum("retry_note" in r for r in rows) == 2
    assert evaluate.evaluate(args) == 0
    assert len(list((tmp_path / "outputs/evaluation").glob("*/metadata.json"))) == 1
    assert results.read_bytes() == original
    assert len(calls) == call_count


def test_gpu_selection_allows_sharing_when_memory_available(monkeypatch):
    from tfm.evaluation.evaluate import available_gpus

    def query(command, **kwargs):
        assert "--query-gpu=index,memory.free" in command
        return "0, 97000\n1, 77000\n2, 4000\n3, 90000\n"

    monkeypatch.setattr("tfm.evaluation.evaluate.subprocess.check_output", query)
    assert available_gpus() == [0, 1, 3]


def test_persistent_worker_reuses_process_and_recovers_from_timeout(monkeypatch):
    import sys

    from tfm.evaluation.evaluate import PersistentWorker

    original = subprocess.Popen
    program = """
import json,os,sys,time
for line in sys.stdin:
    job=json.loads(line)
    if job.get('wait'): time.sleep(10)
    print('TFM_RESULT '+json.dumps({'status':'completed','pid':os.getpid()}),flush=True)
"""

    def spawn(command, **kwargs):
        return original([sys.executable, "-u", "-c", program], **kwargs)

    monkeypatch.setattr("tfm.evaluation.evaluate.subprocess.Popen", spawn)
    session = PersistentWorker(0, 1)
    try:
        first, _ = session.run({}, 5)
        second, _ = session.run({}, None)
        assert first["pid"] == second["pid"]
        failure, _ = session.run({"wait": True}, 0.1)
        assert failure["status"] == "failed" and session.process is None
        third, _ = session.run({}, 5)
        assert third["status"] == "completed" and third["pid"] != first["pid"]
    finally:
        session.close()


def test_device_memory_budget_reserves_once_and_allocates_full_single_worker_share(monkeypatch):
    from tfm.evaluation.evaluate import device_memory_budget

    monkeypatch.setenv("TFM_GPU_RESERVE_GIB", "4")
    monkeypatch.setattr("tfm.evaluation.evaluate.subprocess.check_output", lambda *a, **k: "73728")
    assert device_memory_budget(2, 4) == 17 * 2**30
    assert device_memory_budget(2, 1) == 68 * 2**30


def test_single_worker_budget_tracks_free_memory_and_owns_its_cache(monkeypatch):
    from tfm.evaluation import evaluate

    gib = 2**30
    monkeypatch.setenv("TFM_GPU_RESERVE_GIB", "4")
    monkeypatch.setenv("TFM_GPU_WORKERS", "1")
    monkeypatch.setenv("TFM_GPU_BUDGET_BYTES", str(70 * gib))
    snapshots = iter([(80 * gib, 96 * gib), (60 * gib, 96 * gib)])
    monkeypatch.setattr(evaluate.torch.cuda, "mem_get_info", lambda: next(snapshots))
    monkeypatch.setattr(evaluate.torch.cuda, "memory_reserved", lambda: 8 * gib)
    fractions = []
    monkeypatch.setattr(evaluate.torch.cuda, "set_per_process_memory_fraction", fractions.append)
    assert evaluate.configure_worker_memory() == (84 * gib, 4 * gib, 1)
    assert evaluate.configure_worker_memory() == (64 * gib, 4 * gib, 1)
    assert fractions == [84 / 96, 64 / 96]


def test_parallel_worker_preserves_peer_shares_without_dividing_twice(monkeypatch):
    from tfm.evaluation import evaluate

    gib = 2**30
    monkeypatch.setenv("TFM_GPU_RESERVE_GIB", "4")
    monkeypatch.setenv("TFM_GPU_WORKERS", "4")
    monkeypatch.setenv("TFM_GPU_BUDGET_BYTES", str(20 * gib))
    snapshots = iter([(80 * gib, 96 * gib), (18 * gib, 96 * gib)])
    monkeypatch.setattr(evaluate.torch.cuda, "mem_get_info", lambda: next(snapshots))
    monkeypatch.setattr(evaluate.torch.cuda, "memory_reserved", lambda: 2 * gib)
    fractions = []
    monkeypatch.setattr(evaluate.torch.cuda, "set_per_process_memory_fraction", fractions.append)
    assert evaluate.configure_worker_memory() == (20 * gib, 4 * gib, 4)
    assert evaluate.configure_worker_memory() == (16 * gib, 4 * gib, 4)
    assert fractions == [20 / 96, 16 / 96]


def test_old_unsupported_results_are_retried_after_input_support_changes():
    from tfm.evaluation.evaluate import fingerprint, reuse_results

    old = {"family": "kumo", "model": {}, "dataset": {}, "execution": "old"}
    previous = {fingerprint(old): {**old, "status": "unsupported"}}
    job = {**old, "execution": "new"}
    job["job_id"] = fingerprint(job)
    reuse_results(previous, [job], ["old"])
    assert job["job_id"] not in previous


def test_reuse_results_preserves_original_execution_and_matches_all_parameters():
    from tfm.evaluation.evaluate import fingerprint, reuse_results

    old = {
        "family": "kumo",
        "dataset": {"task": "example"},
        "seed": 42,
        "model": {"n_estimators": 8},
        "execution": "old",
    }
    old_id = fingerprint(old)
    record = {**old, "job_id": old_id, "status": "completed"}
    job = {**old, "execution": "new"}
    job["job_id"] = fingerprint(job)
    previous = {old_id: record}
    reuse_results(previous, [job], [])
    assert job["job_id"] not in previous
    reuse_results(previous, [job], ["old"])
    assert previous[job["job_id"]] is record
    assert record["execution"] == "old" and record["job_id"] == old_id
    different = {**old, "seed": 43, "execution": "new"}
    different["job_id"] = fingerprint(different)
    reuse_results(previous, [different], ["old"])
    assert different["job_id"] not in previous


def test_reuse_tabicl_cpu_parallelism_keeps_semantic_parameters():
    from tfm.evaluation.evaluate import fingerprint, reuse_results

    old = {"family": "tabicl", "model": {"n_estimators": 8}, "execution": "old", "seed": 42}
    old_id = fingerprint(old)
    record = {**old, "job_id": old_id, "status": "completed"}
    previous = {old_id: record}
    for ensemble in [8, 4]:
        job = {
            **old,
            "execution": "new",
            "model": {"n_estimators": ensemble, "preprocess_jobs": 32},
        }
        job["job_id"] = fingerprint(job)
        reuse_results(previous, [job], ["old"])
        assert (job["job_id"] in previous) == (ensemble == 8)
    assert record["model"] == {"n_estimators": 8}


def test_reuse_tabpfn_limit_guard_only_reuses_successful_unchanged_predictions():
    from tfm.evaluation.evaluate import fingerprint, reuse_results

    old = {"family": "tabpfn", "model": {"n_estimators": 8}, "execution": "old"}
    old_id = fingerprint(old)
    for status in ["completed", "failed"]:
        previous = {old_id: {**old, "job_id": old_id, "status": status}}
        for count in [8, 4]:
            job = {
                **old,
                "execution": "new",
                "model": {"n_estimators": count, "ignore_pretraining_limits": True},
            }
            job["job_id"] = fingerprint(job)
            reuse_results(previous, [job], ["old"])
            assert (job["job_id"] in previous) == (status == "completed" and count == 8)


def test_wrapped_limix_cuda_oom_is_retryable_but_other_errors_are_not():
    import torch

    from tfm.evaluation.evaluate import is_cuda_oom

    assert is_cuda_oom(torch.OutOfMemoryError("capacity"))
    assert is_cuda_oom(RuntimeError("All classification pipelines failed (CUDA out of memory)"))
    wrapped = ValueError("upstream wrapped the error")
    wrapped.__cause__ = RuntimeError("CUDA out_of_memory")
    assert is_cuda_oom(wrapped)
    assert not is_cuda_oom(ValueError("num_classes 11 is not supported"))
    assert not is_cuda_oom(RuntimeError("CUDA error: invalid configuration argument"))
