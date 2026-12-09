import importlib.util
import json
import subprocess
from types import SimpleNamespace

import pytest
import yaml

from tfm.paths import PROJECT_ROOT
from tfm.tracking.external import loaded_repositories
from tfm.tracking.run import Run


def command(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args]).decode().strip()


def initialize(root):
    root.mkdir(parents=True, exist_ok=True)
    command(root, "init", "-b", "main")
    command(root, "config", "user.name", "Test")
    command(root, "config", "user.email", "test@example.invalid")


@pytest.fixture
def external_project(tmp_path, monkeypatch):
    root = tmp_path / "project"
    initialize(root)
    checkout = root / "external/example"
    initialize(checkout)
    source = checkout / "model.py"
    source.write_text("x = 1\n")
    command(checkout, "add", ".")
    command(checkout, "commit", "-m", "initial")
    head = command(checkout, "rev-parse", "HEAD")
    spec = {
        "path": "external/example",
        "upstream_url": str(tmp_path / "upstream"),
        "fork_url": None,
        "rev": head,
        "mode": "editable",
        "package": "example-package",
    }
    (root / "configs").mkdir()
    (root / "configs/repositories.yaml").write_text(
        yaml.safe_dump({"repositories": {"example": spec}})
    )
    (root / "pyproject.toml").write_text(
        '[tool.uv.sources]\nexample-package = {path="external/example", editable=true}\n'
    )
    (root / ".gitignore").write_text("/external\n")
    (root / "uv.lock").write_text("test lock\n")
    command(root, "add", ".")
    command(root, "commit", "-m", "initial")
    direct = {"url": checkout.as_uri(), "dir_info": {"editable": True}}
    from importlib.metadata import distribution

    monkeypatch.setattr(
        "tfm.tracking.external.importlib.metadata.distribution",
        lambda name: SimpleNamespace(read_text=lambda _: json.dumps(direct))
        if name == "example-package"
        else distribution(name),
    )
    return SimpleNamespace(root=root, checkout=checkout, source=source, spec=spec, direct=direct)


def test_unloaded_dirty_checkout_does_not_block_strict(external_project, monkeypatch, tmp_path):
    p = external_project
    p.source.write_text("changed\n")
    # Only installed package code was imported; ignored external source is unused.
    modules = {"example": SimpleNamespace(__file__=str(tmp_path / "site-packages/example.py"))}
    configure_run(p, monkeypatch, tmp_path, modules)
    run = Run({"name": "unloaded"}, strict=True)
    assert run.metadata["external"] == {}
    run.finish("completed")


def configure_run(project, monkeypatch, tmp_path, modules):
    import tfm.tracking.run as tracking

    original = tracking.code_state
    monkeypatch.setattr(tracking, "PROJECT_ROOT", project.root)
    monkeypatch.setattr(tracking, "code_state", lambda root=project.root: original(root))
    monkeypatch.setattr(
        tracking, "loaded_repositories", lambda: loaded_repositories(project.root, modules)
    )
    monkeypatch.setenv("TFM_OUTPUT_DIR", str(tmp_path / "outputs"))


def test_late_import_captures_full_external_changes(external_project, monkeypatch, tmp_path):
    p = external_project
    modules = {}
    configure_run(p, monkeypatch, tmp_path, modules)
    run = Run({"name": "lazy"})
    p.source.write_text("x = 2\n")
    command(p.checkout, "add", "model.py")
    p.source.write_text("x = 3\n")
    (p.checkout / "probe.py").write_text("probe = 1\n")
    modules["example.model"] = SimpleNamespace(__file__=str(p.source))
    run.capture_external()
    folder = run.path / "code_snapshot/external/example"
    assert "+x = 3" in (folder / "uncommitted.patch").read_text()
    assert (folder / "untracked/probe.py").read_text() == "probe = 1\n"
    assert json.loads((folder / "git.json").read_text())["head"] == p.spec["rev"]
    assert run.metadata["external"]["example"]["modules"] == {"example.model": "model.py"}
    run.finish("completed")


def test_strict_rechecks_lazily_imported_dirty_repo(external_project, monkeypatch, tmp_path):
    p = external_project
    modules = {}
    configure_run(p, monkeypatch, tmp_path, modules)
    run = Run({"name": "late-dirty"}, strict=True)
    p.source.write_text("x = 2\n")
    modules["example"] = SimpleNamespace(__file__=str(p.source))
    with pytest.raises(ValueError, match="clean loaded external"):
        run.capture_external()
    run.finish("failed", error="dirty external")


def test_strict_accepts_pinned_editable_and_rejects_commit_drift(
    external_project, monkeypatch, tmp_path
):
    p = external_project
    modules = {"example": SimpleNamespace(__file__=str(p.source))}
    configure_run(p, monkeypatch, tmp_path, modules)
    run = Run({"name": "pinned"}, strict=True)
    assert run.metadata["external"]["example"]["git"]["head"] == p.spec["rev"]
    p.source.write_text("x = 2\n")
    command(p.checkout, "add", ".")
    command(p.checkout, "commit", "-m", "new baseline")
    with pytest.raises(ValueError, match="HEAD pinned in config"):
        run.capture_external()
    run.finish("failed", error="commit drift")


def test_resume_preserves_results_and_prior_configuration(external_project, monkeypatch, tmp_path):
    configure_run(external_project, monkeypatch, tmp_path, {})
    first = Run({"name": "evaluation", "tasks": ["one"]})
    (first.path / "results.jsonl").write_text('{"job_id":"one"}\n')
    first.finish("completed")
    second = Run({"name": "evaluation", "tasks": ["one", "two"]}, resume=first.path)
    assert second.path == first.path
    assert (second.path / "results.jsonl").read_text() == '{"job_id":"one"}\n'
    assert second.metadata["history"][0]["config"]["tasks"] == ["one"]
    assert second.metadata["config"]["tasks"] == ["one", "two"]
    assert second.attempt_id != first.attempt_id
    second.finish("completed")


def test_rejects_path_override_without_editable_install(external_project):
    p = external_project
    modules = {"example": SimpleNamespace(__file__=str(p.source))}
    p.direct["dir_info"]["editable"] = False
    with pytest.raises(ValueError, match="Installed source differs"):
        loaded_repositories(p.root, modules)


def test_loaded_reference_is_not_silently_used(external_project):
    p = external_project
    p.spec["mode"] = "reference"
    (p.root / "configs/repositories.yaml").write_text(
        yaml.safe_dump({"repositories": {"example": p.spec}})
    )
    with pytest.raises(ValueError, match="Imported reference"):
        loaded_repositories(p.root, {"example": SimpleNamespace(__file__=str(p.source))})


def test_sync_pinned_clone_preserves_changes_and_branches(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "sync_external", PROJECT_ROOT / "scripts/sync_external.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    upstream = tmp_path / "upstream"
    initialize(upstream)
    (upstream / "model.py").write_text("x = 1\n")
    command(upstream, "add", ".")
    command(upstream, "commit", "-m", "initial")
    root = tmp_path / "project"
    root.mkdir()
    config = {
        "path": "external/example",
        "upstream_url": str(upstream),
        "fork_url": None,
        "rev": command(upstream, "rev-parse", "HEAD"),
        "mode": "reference",
    }
    script.sync(root, "example", config)
    checkout = root / config["path"]
    assert not checkout.exists()
    script.sync(root, "example", config, execute=True)
    command(checkout, "switch", "-c", "local-probes")
    (checkout / "model.py").write_text("x = 2\n")
    script.sync(root, "example", config, execute=True)
    assert (checkout / "model.py").read_text() == "x = 2\n"
    assert command(checkout, "branch", "--show-current") == "local-probes"
    command(checkout, "add", ".")
    command(
        checkout,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-m",
        "local",
    )
    with pytest.raises(ValueError, match="preserving local branch"):
        script.sync(root, "example", config, execute=True)
