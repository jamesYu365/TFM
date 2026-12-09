"""Audit prepared resources without loading untrusted checkpoint pickle code."""

import argparse
import fnmatch
import json
import zipfile
from collections import Counter

import numpy as np
import pyarrow.parquet as pq

from tfm.data.talent import validate_task
from tfm.io import resources, sha256, write_json
from tfm.paths import Paths


def check_splits(train, test, n_rows):
    train, test = np.asarray(train), np.asarray(test)
    if train.ndim != 1 or test.ndim != 1 or not len(train) or not len(test):
        raise ValueError("Expected non-empty one-dimensional split indices")
    if not np.issubdtype(train.dtype, np.integer) or not np.issubdtype(test.dtype, np.integer):
        raise ValueError("Split indices must be integers")
    if min(train.min(), test.min()) < 0 or max(train.max(), test.max()) >= n_rows:
        raise ValueError("Split index exceeds table")
    if len(np.unique(train)) != len(train) or len(np.unique(test)) != len(test):
        raise ValueError("Duplicate split indices")
    if len(np.intersect1d(train, test)):
        raise ValueError("Train/test overlap")


def model_inventory(paths):
    inventory = {}
    for name, spec in resources()["models"].items():
        root = paths.models / spec["directory"]
        metadata = (
            paths.models
            / ".metadata"
            / (spec["repo_id"].replace("/", "--") + "-" + spec["revision"] + ".json")
        )
        expected = set(spec["patterns"])
        if metadata.is_file():
            expected = {
                f["rfilename"]
                for f in json.loads(metadata.read_text())["files"]
                if any(fnmatch.fnmatch(f["rfilename"], p) for p in spec["patterns"])
            }
        receipts = [json.loads(p.read_text()) for p in root.glob("receipt-*.json")]
        receipt = next(
            (
                r
                for r in receipts
                if r["repo_id"] == spec["repo_id"]
                and r["revision"] == spec["revision"]
                and set(r["files"]) == expected
            ),
            None,
        )
        if receipt is None:
            raise ValueError(f"No complete receipt for {name}")
        checkpoints = []
        total = 0
        for relative, checksum in receipt["sha256"].items():
            path = root / relative
            if sha256(path) != checksum:
                raise ValueError(f"Model checksum mismatch: {path}")
            total += path.stat().st_size
            if path.suffix == ".safetensors":
                with path.open("rb") as stream:
                    length = int.from_bytes(stream.read(8), "little")
                    if not 0 < length < min(16 * 2**20, path.stat().st_size - 8):
                        raise ValueError(f"Invalid safetensors header: {path}")
                    header = json.loads(stream.read(length))
                    payload = path.stat().st_size - 8 - length
                    for tensor, value in header.items():
                        if tensor == "__metadata__":
                            continue
                        start, end = value["data_offsets"]
                        if not 0 <= start <= end <= payload:
                            raise ValueError(f"Invalid tensor range: {path}/{tensor}")
                checkpoints.append(relative)
            elif path.suffix in {".ckpt", ".pt"}:
                if zipfile.is_zipfile(path):
                    with zipfile.ZipFile(path) as archive:
                        if not any(p.endswith("data.pkl") for p in archive.namelist()):
                            raise ValueError(f"Unexpected Torch archive: {path}")
                checkpoints.append(relative)
        inventory[name] = {
            "repo_id": spec["repo_id"],
            "revision": spec["revision"],
            "directory": str(root),
            "bytes": total,
            "checkpoints": checkpoints,
            "sha256": receipt["sha256"],
            "status": "verified",
        }
        print("Verified model:", name, len(checkpoints), flush=True)
    return inventory


def tabarena_inventory(paths):
    records = []
    for receipt_path in (paths.data / "tabarena_v0.1").glob("*/receipt.json"):
        record = json.loads(receipt_path.read_text())
        root = receipt_path.parent
        for filename, key in [
            ("features.parquet", "features_sha256"),
            ("target.parquet", "target_sha256"),
        ]:
            if sha256(root / filename) != record[key]:
                raise ValueError(f"Dataset checksum mismatch: {root / filename}")
            if pq.ParquetFile(root / filename).metadata.num_rows != record["n_rows"]:
                raise ValueError(f"Dataset row count mismatch: {root}")
        for key, checksum in record["split_sha256"].items():
            path = root / f"{key}.npz"
            if sha256(path) != checksum:
                raise ValueError(f"Split checksum mismatch: {path}")
            with np.load(path, allow_pickle=False) as split:
                check_splits(split["train"], split["test"], record["n_rows"])
        records.append(
            {
                "task_id": record["task_id"],
                "n_rows": record["n_rows"],
                "n_cols": record["n_cols"],
                "splits": len(record["split_sha256"]),
            }
        )
    if len(records) != 51:
        raise ValueError(f"Expected 51 TabArena tasks, found {len(records)}")
    return records


def beyond_inventory(paths):
    root = paths.data / "beyond_arena"
    metadata = (
        paths.data
        / ".metadata"
        / ("TabArena--BeyondArena-" + resources()["datasets"]["beyondarena"]["revision"] + ".json")
    )
    expected = {f["rfilename"] for f in json.loads(metadata.read_text())["files"]}
    receipts = [json.loads(p.read_text()) for p in root.glob("receipt-*.json")]
    receipt = next((r for r in receipts if set(r["files"]) == expected), None)
    if receipt is None:
        raise ValueError("BeyondArena full bundle has not completed")
    for relative, checksum in receipt["sha256"].items():
        if sha256(root / relative) != checksum:
            raise ValueError(f"BeyondArena checksum mismatch: {relative}")
    records = []
    for table in root.glob("**/dataset.parquet"):
        folder = table.parent
        n_rows = pq.ParquetFile(table).metadata.num_rows
        task = json.loads((folder / "task_metadata.predictive-ml-task-mold-v1.json").read_text())
        if task["target_column_name"] not in pq.ParquetFile(table).schema_arrow.names:
            raise ValueError(f"Missing target: {table}")
        repeats = json.loads(
            (folder / "experiment_metadata.predictive-ml-splits-mold-v1.json").read_text()
        )["splits"]
        count = 0
        for folds in repeats.values():
            for train, test in folds.values():
                check_splits(train, test, n_rows)
                count += 1
        records.append(
            {
                "table": str(table.relative_to(root)),
                "n_rows": n_rows,
                "task_type": task["problem_type"],
                "splits": count,
            }
        )
        print("Verified BeyondArena:", len(records), table.parent.parent.name, flush=True)
    if len(records) != 142:
        raise ValueError(f"Expected 142 BeyondArena tables, found {len(records)}")
    return records


def talent_inventory(paths):
    records = {}
    for subset, expected in [("basic", 300), ("large", 22)]:
        tasks = []
        for info in (paths.data / "talent" / subset).glob("**/info.json"):
            if subset == "large":
                receipt = json.loads((info.parent / "receipt.json").read_text())
                if receipt["status"] != "completed":
                    raise ValueError(f"Incomplete Large task: {info.parent}")
                for filename, file_info in receipt["files"].items():
                    if sha256(info.parent / filename) != file_info["sha256"]:
                        raise ValueError(f"Large checksum mismatch: {info.parent / filename}")
            tasks.append(validate_task(info.parent))
        if len(tasks) != expected:
            raise ValueError(f"Expected {expected} TALENT {subset}, found {len(tasks)}")
        records[subset] = {"tasks": tasks, "counts": dict(Counter(t["task_type"] for t in tasks))}
    if records["basic"]["counts"] != {"binclass": 120, "multiclass": 80, "regression": 100}:
        raise ValueError("Unexpected canonical TALENT Basic task distribution")
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models-only", action="store_true")
    args = p.parse_args()
    paths = Paths.resolve()
    report = {"models": model_inventory(paths)}
    if not args.models_only:
        report["tabarena"] = tabarena_inventory(paths)
        print("Verified TabArena:", len(report["tabarena"]), flush=True)
        report["talent"] = talent_inventory(paths)
        print("Verified TALENT Basic/Large", flush=True)
        report["beyondarena"] = beyond_inventory(paths)
    write_json(
        paths.data / ("model-inventory.json" if args.models_only else "resource-inventory.json"),
        report,
    )
    print("Resource audit completed", flush=True)


if __name__ == "__main__":
    main()
