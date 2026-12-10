"""Explicit resource plans; download only when --execute is specified."""

import argparse
import concurrent.futures
import fnmatch
import json
import os
import time
from types import SimpleNamespace

import requests
from huggingface_hub import HfApi, hf_hub_download

from tfm.io import resources, sha256, write_json
from tfm.paths import Paths


def retry_network(call, label, attempts=12):
    """Resume transport failures; respect a busy Hub's Retry-After window."""
    for attempt in range(attempts):
        try:
            return call()
        except requests.exceptions.RequestException as error:
            chain = []
            current = error
            while current is not None and id(current) not in {id(e) for e in chain}:
                chain.append(current)
                current = current.__cause__
            responses = [getattr(e, "response", None) for e in chain]
            response = next((r for r in reversed(responses) if r is not None), None)
            status = getattr(response, "status_code", None)
            transient = (
                any(
                    isinstance(
                        nested,
                        (
                            requests.exceptions.ConnectionError,
                            requests.exceptions.Timeout,
                            requests.exceptions.ChunkedEncodingError,
                        ),
                    )
                    for nested in chain
                )
                or status == 429
                or (status is not None and status >= 500)
            )
            if not transient or attempt == attempts - 1:
                raise
            wait = 300 if status == 429 else min(30, 2**attempt)
            if response is not None:
                try:
                    wait = max(wait, float(response.headers.get("Retry-After", 0)))
                except ValueError:
                    pass
            print(f"{label}: retry {attempt + 1}, waiting {wait}s (HTTP {status})", flush=True)
            while wait > 0:
                pause = min(30, wait)
                time.sleep(pause)
                wait -= pause


def download_files(*, repo_id, repo_type, revision, local_dir, filenames, max_workers=2):
    """Use known filenames, avoiding snapshot_download's redundant repository API request."""

    def download(filename):
        return hf_hub_download(
            repo_id=repo_id,
            repo_type=repo_type,
            revision=revision,
            local_dir=local_dir,
            filename=filename,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(download, filenames))


def repo_metadata(api, spec, repo_type, root, execute):
    cache = (
        root / ".metadata" / (spec["repo_id"].replace("/", "--") + "-" + spec["revision"] + ".json")
    )
    if cache.is_file():
        saved = json.loads(cache.read_text())
        if saved["sha"] != spec["revision"]:
            raise ValueError("Cached repository revision mismatch")
        return SimpleNamespace(
            sha=saved["sha"], siblings=[SimpleNamespace(**f) for f in saved["files"]]
        )
    info = retry_network(
        lambda: api.repo_info(
            spec["repo_id"],
            repo_type=repo_type,
            revision=spec["revision"],
            files_metadata=True,
            timeout=30,
        ),
        spec["repo_id"],
    )
    if info.sha != spec["revision"]:
        raise ValueError("Requested repository revision mismatch")
    if execute:
        records = []
        for f in info.siblings:
            lfs = getattr(f, "lfs", None)
            expected = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
            records.append(
                {
                    "rfilename": f.rfilename,
                    "size": f.size,
                    "lfs": {"sha256": expected} if expected else None,
                }
            )
        cache.parent.mkdir(parents=True, exist_ok=True)
        write_json(cache, {"sha": info.sha, "files": records})
    return info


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
    info = repo_metadata(api, spec, repo_type, root, execute)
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
        "endpoint": getattr(api, "endpoint", "https://huggingface.co"),
    }
    print(json.dumps(plan, indent=2))
    if execute:
        retry_network(
            lambda: download_files(
                repo_id=spec["repo_id"],
                repo_type=repo_type,
                revision=info.sha,
                local_dir=destination,
                filenames=plan["files"],
                max_workers=2,
            ),
            spec["repo_id"],
            attempts=24,
        )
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
                "task_type_id": task.task_type_id.value,
                "task_type": "classification" if task.task_type_id.value == 1 else "regression",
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
        # Explicit publisher categories are tabular; text caches/tags take precedence.
        known_tabular = all(
            v == "category"
            or pd.api.types.is_numeric_dtype(pd.api.types.pandas_dtype(v))
            or pd.api.types.is_datetime64_any_dtype(pd.api.types.pandas_dtype(v))
            for v in feature_types
        )
        normalized_tags = {tag.lower().replace(" ", "_") for tag in tags}
        split_type = "temporal" if "Temporal" in tags else "grouped" if "Grouped" in tags else "iid"
        rows.append(
            {
                "suite": "beyondarena",
                "task_id": meta["unique_name"],
                "n_rows": schema.metadata.num_rows,
                "n_cols": len(schema.schema_arrow) - 1,
                "task_type": task["problem_type"],
                "split_type": split_type,
                "source_tags": tags,
                "has_datetime": any(v.startswith("datetime") for v in feature_types),
                "has_text": True
                if "with_text" in normalized_tags
                or any(folder.glob("tabarena_text_cache*.parquet"))
                else False
                if known_tabular
                else None,
                "path": str(folder),
            }
        )
    for receipt in (data / "tabarena_v0.1").glob("*/receipt.json"):
        from tfm.data import tabarena_task_type

        meta = json.loads(receipt.read_text())
        rows.append(
            {
                "suite": "tabarena",
                "task_id": str(meta["task_id"]),
                "n_rows": meta["n_rows"],
                "n_cols": meta["n_cols"],
                "task_type": tabarena_task_type(meta["task_id"], meta),
                "split_type": "IID",
                "has_text": None,
                "path": str(receipt.parent),
            }
        )
    for subset in ["basic", "large"]:
        from tfm.data.talent import validate_task

        for info_path in (data / "talent" / subset).glob("**/info.json"):
            if subset == "large":
                receipt = info_path.parent / "receipt.json"
                if (
                    not receipt.is_file()
                    or json.loads(receipt.read_text())["status"] != "completed"
                ):
                    continue
            meta = json.loads(info_path.read_text())
            checked = validate_task(info_path.parent)
            rows.append(
                {
                    "suite": "talent",
                    "subset": subset,
                    "task_id": info_path.parent.name,
                    "n_rows": checked["n_rows"],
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
    if os.environ.get("TFM_DOWNLOAD_DIRECT") == "1":
        # Only this download process is changed; the calling shell/system is untouched.
        for name in [
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
        ]:
            os.environ.pop(name, None)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="kind", required=True)
    for kind in ["models", "datasets"]:
        s = sub.add_parser(kind)
        s.add_argument(
            "name",
            choices=(
                list(resources()["models"])
                if kind == "models"
                else ["tabarena", "beyondarena", "talent", "talent-large"]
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
        spec = resources()["datasets"]["talent"]
        archive = raw / spec["canonical_archive"]
        receipts = [json.loads(p.read_text()) for p in raw.glob("receipt-*.json")]
        if not any(r.get("sha256", {}).get(archive.name) == sha256(archive) for r in receipts):
            raise ValueError("Archive lacks a matching download receipt")
        unpack(archive, Paths.resolve().data / spec["canonical_directory"])
    elif args.kind == "catalog":
        catalog()
    elif args.name == "tabarena":
        tabarena_prepare(args.task, args.execute)
    elif args.name == "talent-large":
        from tfm.data.seafile import prepare_large

        prepare_large(args.task, args.execute)
    else:
        hub_prepare(args.kind, args.name, args.task, args.execute)


if __name__ == "__main__":
    main()
