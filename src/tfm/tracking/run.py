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
    def __init__(self, config, sweep_id=None, strict=False, no_track=False):
        if strict and no_track:
            raise ValueError("--strict and --no-track are mutually exclusive")
        self.config = config
        self.path = None
        self.metadata = {}
        if no_track:
            return
        state = code_state()
        if strict and state["status"]:
            raise ValueError("--strict requires a clean Git worktree including untracked source")
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
        sweep = sweep_id or f"{stamp}_{config['name']}"
        if Path(sweep).name != sweep or sweep in {".", ".."}:
            raise ValueError("sweep_id must be a single directory name")
        self.id = f"{stamp}_{uuid.uuid4().hex[:8]}"
        self.path = Paths.resolve().outputs / sweep / self.id
        self.path.mkdir(parents=True, exist_ok=False)
        (self.path / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        sweep_config = self.path.parent / "sweep.yaml"
        if not sweep_config.exists():
            sweep_config.write_text(yaml.safe_dump({"name": sweep, "initial_config": config}))
        if state["status"]:
            snapshot(self.path / "code_snapshot", state)
        self.metadata = {
            "git": state,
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

    def finish(self, status, result=None, error=None):
        if self.path is None:
            return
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
        summary = {"run_id": self.id, "status": status, "metrics": result, "error": error}
        with (self.path.parent / "summary.jsonl").open("a") as stream:
            stream.write(json.dumps(summary, allow_nan=False) + "\n")
