"""Load a prepared BeyondArena table and its published outer split."""

import json

import numpy as np
import pandas as pd

from tfm.io import resources, sha256
from tfm.paths import Paths


def load_split(config):
    root = Paths.resolve().data / "beyond_arena" / config["task"]
    tables = list(root.glob("**/dataset.parquet"))
    if len(tables) != 1:
        raise ValueError(f"Expected one prepared dataset version for {root}; found {len(tables)}")
    table = tables[0]
    folder = table.parent
    task = json.loads((folder / "task_metadata.predictive-ml-task-mold-v1.json").read_text())
    split_path = folder / "experiment_metadata.predictive-ml-splits-mold-v1.json"
    splits = json.loads(split_path.read_text())["splits"]
    train, test = splits[str(config["repeat"])][str(config["fold"])]
    frame = pd.read_parquet(table)
    dtypes = json.loads((folder / "dtypes.json").read_text())
    for col, dtype in dtypes.items():
        frame[col] = frame[col].astype(dtype)
    target = task["target_column_name"]
    X, y = frame.drop(columns=target), frame[target]
    train, test = np.asarray(train, dtype=int), np.asarray(test, dtype=int)
    if len(np.unique(train)) != len(train) or len(np.unique(test)) != len(test):
        raise ValueError("Duplicate row indices in split")
    if len(np.intersect1d(train, test)) or min(train.min(), test.min()) < 0:
        raise ValueError("Invalid or overlapping train/test split")
    if max(train.max(), test.max()) >= len(frame):
        raise ValueError("Split index exceeds table length")
    spec = resources()["datasets"]["beyondarena"]
    return (
        X.iloc[train],
        X.iloc[test],
        y.iloc[train],
        y.iloc[test],
        {
            "suite": "beyondarena",
            "task": config["task"],
            "repo_id": spec["repo_id"],
            "revision": spec["revision"],
            "problem_type": task["problem_type"],
            "table_sha256": sha256(table),
            "split_sha256": sha256(split_path),
            "repeat": config["repeat"],
            "fold": config["fold"],
            "table_path": str(table),
        },
    )
