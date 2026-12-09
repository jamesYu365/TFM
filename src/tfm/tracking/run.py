"""Single-process run records and recoverable development snapshots."""

import importlib.metadata
import json
import platform
import subprocess
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from tfm.io import sha256, write_json
from tfm.paths import PROJECT_ROOT, Paths
from tfm.tracking.external import loaded_repositories


def git(*args, root=PROJECT_ROOT, binary=False):
    return subprocess.check_output(["git", "-C", str(root), *args], text=not binary)


def code_state(root=PROJECT_ROOT):
    return {
        "head": git("rev-parse", "HEAD", root=root).strip(),
        "status": git("status", "--porcelain", "--untracked-files=all", root=root),
        "untracked": git("ls-files", "--others", "--exclude-standard", "-z", root=root).split("\0"),
    }


def snapshot(destination, state, root=PROJECT_ROOT):
    destination.mkdir(parents=True)
    write_json(destination / "git.json", state)
    (destination / "uncommitted.patch").write_bytes(
        git("diff", "HEAD", "--binary", root=root, binary=True)
    )
    copied = {}
    allowed = {
        ".py",
        ".md",
        ".yaml",
        ".yml",
        ".toml",
        ".lock",
        ".example",
        ".json",
        ".c",
        ".cc",
        ".cpp",
        ".cxx",
        ".h",
        ".hpp",
        ".cu",
        ".cuh",
        ".sh",
        ".bash",
    }
    for name in state["untracked"]:
        if not name:
            continue
        source = root / name
        is_source = source.suffix in allowed or source.name in {
            ".python-version",
            ".gitignore",
            "CMakeLists.txt",
            "Makefile",
        }
        if source.is_symlink() or not is_source or source.stat().st_size > 10 * 2**20:
            continue
        target = destination / "untracked" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        copied[name] = sha256(target)
    write_json(
        destination / "untracked.json", {"paths": state["untracked"], "copied_sha256": copied}
    )


class Run:
    def __init__(self, config, sweep_id=None, strict=False, no_track=False, resume=None):
        if strict and no_track:
            raise ValueError("--strict and --no-track are mutually exclusive")
        self.config = config
        self.path = None
        self.metadata = {}
        self.strict = strict
        self._external_snapshots = set()
        self.attempt_id = uuid.uuid4().hex[:8]
        if no_track:
            return
        state = code_state()
        if strict and state["status"]:
            raise ValueError("--strict requires a clean Git worktree including untracked source")
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
        sweep = sweep_id or f"{stamp}_{config['name']}"
        if Path(sweep).name != sweep or sweep in {".", ".."}:
            raise ValueError("sweep_id must be a single directory name")
        history = []
        if resume:
            self.path = Path(resume).resolve()
            if not self.path.is_relative_to(Paths.resolve().outputs):
                raise ValueError("Resume directory must be inside outputs")
            previous = json.loads((self.path / "metadata.json").read_text())
            history = previous.pop("history", []) + [previous]
            self.id = self.path.name
        else:
            self.id = f"{stamp}_{self.attempt_id}"
            self.path = Paths.resolve().outputs / sweep / self.id
            self.path.mkdir(parents=True, exist_ok=False)
            (self.path / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        self.snapshot_path = self.path / "code_snapshot"
        if resume:
            self.snapshot_path = self.snapshot_path / self.attempt_id
        sweep_config = self.path.parent / "sweep.yaml"
        if not sweep_config.exists():
            sweep_config.write_text(yaml.safe_dump({"name": sweep, "initial_config": config}))
        if state["status"]:
            snapshot(self.snapshot_path, state)
        self.metadata = {
            "git": state,
            "attempt_id": self.attempt_id,
            "config": config,
            "history": history,
            "strict": strict,
            "status": "running",
            "started_at": stamp,
            "python": platform.python_version(),
            "uv": subprocess.check_output(["uv", "--version"], text=True).strip(),
            "platform": platform.platform(),
            "lock_sha256": sha256(PROJECT_ROOT / "uv.lock"),
            "versions": {
                p: importlib.metadata.version(p)
                for p in [
                    "torch",
                    "tabicl",
                    "numpy",
                    "pandas",
                    "scikit-learn",
                    "huggingface-hub",
                ]
            },
            "paths": {k: str(v) for k, v in vars(Paths.resolve()).items()},
        }
        write_json(self.path / "metadata.json", self.metadata)
        try:
            self.capture_external()
        except Exception as error:
            self.finish("failed", error=str(error))
            raise

    def capture_external(self, repositories=None):
        """Call outside timing windows, including after model-specific lazy imports."""
        if self.path is None:
            return
        records = self.metadata.setdefault("external", {})
        for name, repository in (
            loaded_repositories() if repositories is None else repositories
        ).items():
            root, spec = Path(repository["path"]), repository["spec"]
            state = code_state(root)
            if self.strict and state["status"]:
                raise ValueError(f"--strict requires a clean loaded external worktree: {root}")
            if self.strict and state["head"] != spec["rev"]:
                raise ValueError(
                    f"--strict requires the loaded external HEAD pinned in config: {root}"
                )
            if name not in self._external_snapshots:
                record = {
                    "path": str(root),
                    "configured_rev": spec["rev"],
                    "upstream_url": spec["upstream_url"],
                    "fork_url": spec.get("fork_url"),
                    "mode": spec["mode"],
                    "git": state,
                    "modules": repository["modules"],
                    "remote_verification": "not_checked; push baseline commits before strict runs",
                }
                destination = self.snapshot_path / "external" / root.name
                snapshot(destination, state, root=root)
                write_json(destination / "source.json", record)
                records[name] = record
                self._external_snapshots.add(name)
            else:
                records[name]["modules"].update(repository["modules"])
        write_json(self.path / "metadata.json", self.metadata)

    def finish(self, status, result=None, error=None):
        if self.path is None:
            return
        if status == "completed":
            self.capture_external()
        self.metadata.update(
            {
                "status": status,
                "error": error,
                "finished_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            }
        )
        write_json(self.path / "metadata.json", self.metadata)
        if result is not None:
            write_json(self.path / "metrics.json", result)
        summary = {
            "run_id": self.id,
            "attempt_id": self.attempt_id,
            "status": status,
            "metrics": result,
            "error": error,
        }
        with (self.path.parent / "summary.jsonl").open("a") as stream:
            stream.write(json.dumps(summary, allow_nan=False) + "\n")
