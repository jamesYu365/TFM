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
