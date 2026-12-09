"""Explicit resource plans; download only when --execute is specified."""

import argparse
import fnmatch
import json
import time

from huggingface_hub import HfApi, snapshot_download

from tfm.io import resources, sha256, write_json
from tfm.paths import Paths


def hub_prepare(kind, name, tasks, execute):
    if tasks and kind != "datasets":
        raise ValueError("--task only applies to datasets")
    if tasks and name not in {"beyondarena", "tabarena"}:
        raise ValueError("TALENT is an archive; select tasks after extraction")
    spec = resources()[kind][name]
    root = Paths.resolve().models if kind == "models" else Paths.resolve().data
    destination = root / spec["directory"]
    repo_type = "model" if kind == "models" else "dataset"
    patterns = spec.get("patterns")
    if name == "beyondarena":
        patterns = [f"{task}/**" for task in tasks] if tasks else ["**"]
    api = HfApi()
    info = api.repo_info(
        spec["repo_id"],
        repo_type=repo_type,
        revision=spec["revision"],
        files_metadata=True,
        timeout=30,
    )
    files = [f for f in info.siblings if any(fnmatch.fnmatch(f.rfilename, p) for p in patterns)]
    if not files:
        raise ValueError("No files match the requested resource")
    for task in tasks:
        if not any(f.rfilename.startswith(task + "/") for f in files):
            raise ValueError(f"No data for task {task}")
    plan = {
        "repo_id": spec["repo_id"],
        "revision": info.sha,
        "destination": str(destination),
        "files": [f.rfilename for f in files],
        "download_bytes": sum(f.size or 0 for f in files),
        "execute": execute,
    }
    print(json.dumps(plan, indent=2))
    if execute:
        # Hub downloads resume their incomplete files on the next invocation.
        import requests

        for attempt in range(5):
            try:
                snapshot_download(
                    repo_id=spec["repo_id"],
                    repo_type=repo_type,
                    revision=info.sha,
                    local_dir=destination,
                    allow_patterns=patterns,
                    max_workers=4,
                )
                break
            except (requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError):
                if attempt == 4:
                    raise
                time.sleep(1)
        checksums = {}
        for f in files:
            local = destination / f.rfilename
            if f.size is not None and local.stat().st_size != f.size:
                raise ValueError(f"Downloaded size mismatch: {f.rfilename}")
            digest = sha256(local)
            lfs = getattr(f, "lfs", None)
            expected = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
            if expected is not None and digest != expected:
                raise ValueError(f"Upstream SHA256 mismatch: {f.rfilename}")
            checksums[f.rfilename] = digest
        plan["sha256"] = checksums
        # One receipt per selection; preparing another task cannot erase its provenance.
        import hashlib

        key = hashlib.sha256("\n".join(sorted(plan["files"])).encode()).hexdigest()[:12]
        write_json(destination / f"receipt-{key}.json", plan)


def tabarena_prepare(tasks, execute):
    import openml

    destination = Paths.resolve().data / "tabarena_v0.1"
    cache = Paths.resolve().data / "openml_cache"
    cache.mkdir(parents=True, exist_ok=True)
    openml.config.set_root_cache_directory(str(cache))
    suite = openml.study.get_suite(resources()["datasets"]["tabarena"]["openml_suite_id"])
    selected = [int(x) for x in tasks] if tasks else list(suite.tasks)
    if not set(selected).issubset(set(suite.tasks)):
        raise ValueError("Requested task is outside the official tabarena-v0.1 suite")
    print(json.dumps({"suite_id": suite.id, "task_ids": selected, "execute": execute}))
    if not execute:
        return
    import numpy as np

    for task_id in selected:
        task = openml.tasks.get_task(task_id)
        ds = task.get_dataset()
        X, y, categorical, _ = ds.get_data(target=task.target_name, dataset_format="dataframe")
        out = destination / str(task_id)
        out.mkdir(parents=True, exist_ok=True)
        X.to_parquet(out / "features.parquet")
        y.rename("target").to_frame().to_parquet(out / "target.parquet")
        _, folds, _ = task.get_split_dimensions()
        repeats = 10 if len(X) < 2500 else 1 if len(X) > 250000 else 3
        splits = {}
        for repeat in range(repeats):
            for fold in range(folds):
                train, test = task.get_train_test_split_indices(repeat=repeat, fold=fold)
                key = f"r{repeat}-f{fold}"
                np.savez(out / f"{key}.npz", train=train, test=test)
                splits[key] = sha256(out / f"{key}.npz")
        write_json(
            out / "receipt.json",
            {
                "suite_id": suite.id,
                "task_id": task_id,
                "data_id": ds.id,
                "version": ds.version,
                "name": ds.name,
                "categorical": categorical,
                "n_rows": len(X),
                "n_cols": len(X.columns),
                "target": task.target_name,
                "task_type": "classification" if task.task_type_id == 1 else "regression",
                "split_sha256": splits,
                "features_sha256": sha256(out / "features.parquet"),
                "target_sha256": sha256(out / "target.parquet"),
            },
        )


def catalog():
    """Index locally prepared datasets; unknown text modality stays unknown."""
    import pandas as pd
    import pyarrow.parquet as pq

    rows = []
    data = Paths.resolve().data
    for table in (data / "beyond_arena").glob("**/dataset.parquet"):
        folder = table.parent
        task = json.loads((folder / "task_metadata.predictive-ml-task-mold-v1.json").read_text())
        meta = json.loads((folder / "dataset_metadata.dataset-mold-v1.json").read_text())
        schema = pq.ParquetFile(table)
        tags = meta.get("data_tags", [])
        dtypes = json.loads((folder / "dtypes.json").read_text())
        feature_types = [v for k, v in dtypes.items() if k != task["target_column_name"]]
        # Numeric-only tables are unambiguous. Strings/categories need source modality checks.
        known_tabular = all(v.startswith(("int", "float", "bool")) for v in feature_types)
        rows.append(
            {
                "suite": "beyondarena",
                "task_id": meta["unique_name"],
                "n_rows": schema.metadata.num_rows,
                "n_cols": len(schema.schema_arrow) - 1,
                "task_type": task["problem_type"],
                "split_type": ",".join(tags),
                "has_text": True if "with_text" in tags else False if known_tabular else None,
                "path": str(folder),
            }
        )
    for receipt in (data / "tabarena_v0.1").glob("*/receipt.json"):
        meta = json.loads(receipt.read_text())
        rows.append(
            {
                "suite": "tabarena",
                "task_id": str(meta["task_id"]),
                "n_rows": meta["n_rows"],
                "n_cols": meta["n_cols"],
                "task_type": meta["task_type"],
                "split_type": "IID",
                "has_text": None,
                "path": str(receipt.parent),
            }
        )
    for info_path in (data / "talent/extracted").glob("**/info.json"):
        meta = json.loads(info_path.read_text())
        rows.append(
            {
                "suite": "talent",
                "task_id": info_path.parent.name,
                "n_rows": sum(meta.get(f"{s}_size", 0) for s in ["train", "val", "test"]),
                "n_cols": meta.get("n_num_features", 0) + meta.get("n_cat_features", 0),
                "task_type": meta.get("task_type"),
                "split_type": "provided_train_val_test",
                "has_text": False,
                "path": str(info_path.parent),
            }
        )
    if not rows:
        raise ValueError("No prepared dataset metadata found")
    frame = pd.DataFrame(rows)
    frame.to_parquet(data / "catalog.parquet", index=False)
    print(frame.to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="kind", required=True)
    for kind in ["models", "datasets"]:
        s = sub.add_parser(kind)
        s.add_argument(
            "name",
            choices=(
                list(resources()["models"])
                if kind == "models"
                else ["tabarena", "beyondarena", "talent"]
            ),
        )
        s.add_argument("--task", action="append", default=[])
        s.add_argument("--execute", action="store_true")
    sub.add_parser("catalog")
    sub.add_parser("unpack-talent")
    args = p.parse_args()
    if args.kind == "unpack-talent":
        from tfm.data.talent import unpack

        raw = Paths.resolve().data / resources()["datasets"]["talent"]["directory"]
        archive = raw / "benchmark_dataset.zip"
        receipts = [json.loads(p.read_text()) for p in raw.glob("receipt-*.json")]
        if not any(r.get("sha256", {}).get(archive.name) == sha256(archive) for r in receipts):
            raise ValueError("Archive lacks a matching download receipt")
        unpack(archive, Paths.resolve().data / "talent/extracted")
    elif args.kind == "catalog":
        catalog()
    elif args.name == "tabarena":
        tabarena_prepare(args.task, args.execute)
    else:
        hub_prepare(args.kind, args.name, args.task, args.execute)


if __name__ == "__main__":
    main()
