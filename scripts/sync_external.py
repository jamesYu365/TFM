"""Clone pinned source checkouts before project dependency synchronization.

Bootstrap without importing/installing the main project:
uv run --no-project --with 'pyyaml>=6,<7' python scripts/sync_external.py --execute
"""

import argparse
import re
import subprocess
from pathlib import Path

import yaml


def git(path, *args, check=True):
    return subprocess.run(
        ["git", "-C", str(path), *args],
        check=check,
        capture_output=True,
        text=True,
        timeout=60,
    )


def sync(root, name, spec, execute=False):
    relative = Path(spec["path"])
    path = root / relative
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or len(relative.parts) != 2
        or relative.parts[0] != "external"
        or (root / "external").is_symlink()
        or path.is_symlink()
        or not path.resolve().is_relative_to((root / "external").resolve())
    ):
        raise ValueError(f"Expected a real external/<repository> path: {relative}")
    if not re.fullmatch(r"[0-9a-f]{40}", spec["rev"]):
        raise ValueError(f"Expected a full commit SHA: {name}")
    if spec["mode"] not in {"reference", "editable"}:
        raise ValueError(f"Unknown repository mode: {name}")
    print(f"{name}: {relative} @ {spec['rev']} ({spec['mode']})", flush=True)
    if path.exists():
        if not (path / ".git").is_dir():
            raise ValueError(f"Existing directory is not an independent Git checkout: {path}")
        origin = git(path, "remote", "get-url", "origin").stdout.strip()
        if origin not in {spec["upstream_url"], spec.get("fork_url")}:
            raise ValueError(f"Unexpected origin; preserving existing checkout: {path}")
        head = git(path, "rev-parse", "--verify", "HEAD", check=False)
        if head.returncode == 0:
            if head.stdout.strip() != spec["rev"]:
                raise ValueError(f"HEAD differs from config; preserving local branch: {path}")
            # Do not reset/clean an existing checkout, even when it is dirty.
            print(f"{name}: already at pinned commit; worktree preserved", flush=True)
            return
        if git(path, "status", "--porcelain", "--untracked-files=all").stdout:
            raise ValueError(f"Incomplete checkout has local files: {path}")
    if not execute:
        return
    if not path.exists():
        path.mkdir(parents=True)
        git(path, "init")
        git(path, "remote", "add", "origin", spec.get("fork_url") or spec["upstream_url"])
    # Fetch only the pinned commit; rerunning can resume an interrupted initial fetch.
    git(path, "fetch", "--depth=1", "origin", spec["rev"])
    git(path, "checkout", "--detach", spec["rev"])
    if git(path, "rev-parse", "HEAD").stdout.strip() != spec["rev"]:
        raise ValueError(f"Downloaded commit mismatch: {path}")
    print(f"{name}: ready", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="*", help="Configuration keys; default: all repositories")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    repositories = yaml.safe_load((root / "configs/repositories.yaml").read_text())["repositories"]
    for name in args.names or repositories:
        if name not in repositories:
            p.error(f"Unknown repository: {name}")
        sync(root, name, repositories[name], args.execute)


if __name__ == "__main__":
    main()
