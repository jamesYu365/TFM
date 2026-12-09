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


def test_evaluation_resume_uses_one_run_and_one_worker_per_gpu(tmp_path, monkeypatch):
    import threading
    import time
    from types import SimpleNamespace

    import yaml

    from tfm.evaluation import evaluate

    monkeypatch.setenv("TFM_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setattr(evaluate, "available_gpus", lambda: [0, 1])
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
                }
            }
        )
    )
    mutex = threading.Lock()
    active = {0: 0, 1: 0}
    calls = []

    def execute(job, gpu, timeout):
        with mutex:
            active[gpu] += 1
            assert active[gpu] == 1
            calls.append((job["family"], job["dataset"]["task"]))
        time.sleep(0.01)
        with mutex:
            active[gpu] -= 1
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
    assert len(calls) == 4
    assert evaluate.evaluate(args) == 0
    assert len(list((tmp_path / "outputs/evaluation").glob("*/metadata.json"))) == 1
    assert results.read_bytes() == original
    assert len(calls) == 4


def test_gpu_selection_checks_live_processes_and_memory(monkeypatch):
    from tfm.evaluation.evaluate import available_gpus

    def query(command, **kwargs):
        if "--query-compute-apps=gpu_uuid" in command:
            return "GPU-B\n"
        return "0, GPU-A, 14\n1, GPU-B, 14\n2, GPU-C, 20000\n"

    monkeypatch.setattr("tfm.evaluation.evaluate.subprocess.check_output", query)
    assert available_gpus() == [0]
