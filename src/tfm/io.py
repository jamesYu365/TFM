"""Small shared file helpers."""

import hashlib
import json
from pathlib import Path

import yaml

from tfm.paths import PROJECT_ROOT


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_yaml(path):
    with Path(path).open() as stream:
        result = yaml.safe_load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"Expected mapping in {path}")
    return result


def resources():
    return read_yaml(PROJECT_ROOT / "configs/resources.yaml")


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def verify_receipt(directory, relative_path, spec):
    """Match a local resource to its pinned download receipt before using it."""
    directory = Path(directory)
    actual = sha256(directory / relative_path)
    for receipt in directory.glob("receipt-*.json"):
        record = json.loads(receipt.read_text())
        if (
            record.get("repo_id") == spec["repo_id"]
            and record.get("revision") == spec["revision"]
            and record.get("sha256", {}).get(relative_path) == actual
        ):
            return actual
    raise ValueError(f"No matching pinned download receipt for {directory / relative_path}")


def recorded_hash(directory, relative_path, spec):
    """Read download provenance without rereading a prepared resource's contents."""
    for receipt in Path(directory).glob("receipt-*.json"):
        record = json.loads(receipt.read_text())
        if record.get("repo_id") == spec["repo_id"] and record.get("revision") == spec["revision"]:
            digest = record.get("sha256", {}).get(relative_path)
            if digest:
                return digest
    return None
