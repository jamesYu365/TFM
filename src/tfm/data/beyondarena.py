"""Load a prepared BeyondArena table and its published outer split."""

import json
import re
import unicodedata
from functools import lru_cache

import numpy as np
import pandas as pd

from tfm.io import resources
from tfm.paths import Paths

TEXT_EMBEDDING_ID = "Qwen3-Embedding-8B-d32-r1"


def sanitize_text(values):
    """TabArena's FillNaFeatureGenerator followed by semantic text normalization."""
    return (
        values.fillna("")
        .astype(str)
        .map(
            lambda value: re.sub(
                r"[\x00-\x08\x0e-\x1f\x7f]", "", unicodedata.normalize("NFKC", value)
            )
        )
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.lower()
    )


@lru_cache(maxsize=1)
def text_embeddings(path):
    # Download preparation already verified the publisher artifact; do not rehash at fit.
    return pd.read_parquet(path)


def prepare_features(train, test, table_path):
    """Use published semantic embeddings and train-fitted official date encoding.

    This implements these two input transforms, not the entire TabArena pipeline
    (which also has model-specific/group preprocessing and a different validation protocol).
    """
    text = [c for c in train if isinstance(train[c].dtype, pd.StringDtype)]
    dates = [c for c in train if pd.api.types.is_datetime64_any_dtype(train[c])]
    metadata = {"text_columns": text, "datetime_columns": dates}
    if not text and not dates:
        return train, test, metadata
    columns = [c for c in train if c not in text + dates]
    parts = [[train[columns]], [test[columns]]]
    if text:
        path = table_path.parent / f"tabarena_text_cache_{TEXT_EMBEDDING_ID}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing official semantic text cache: {path}")
        cache = text_embeddings(path)
        if cache.shape[1] != 32 or not cache.index.is_unique:
            raise ValueError(f"Invalid semantic text cache layout: {path}")
        for column in text:
            for i, frame in enumerate((train, test)):
                keys = sanitize_text(frame[column])
                indices = cache.index.get_indexer(keys)
                if (indices < 0).any():
                    raise ValueError(f"Official text cache misses values in {column}")
                values = cache.to_numpy()[indices].astype(np.float32)
                if not np.isfinite(values).all():
                    raise ValueError(f"Non-finite semantic embeddings for {column}")
                parts[i].append(
                    pd.DataFrame(
                        values,
                        columns=[f"{column}.semantic_embedding_{j}" for j in range(32)],
                        index=frame.index,
                    )
                )
        metadata.update(text_embedding_id=TEXT_EMBEDDING_ID, text_cache=str(path), text_fillna="")
    if dates:
        from skrub import DatetimeEncoder, TableVectorizer

        encoder = TableVectorizer(
            low_cardinality="drop",
            high_cardinality="drop",
            numeric="drop",
            datetime=DatetimeEncoder(add_weekday=True, periodic_encoding="circular"),
            n_jobs=1,
        )
        for i, values in enumerate(
            (encoder.fit_transform(train[dates]), encoder.transform(test[dates]))
        ):
            values.index = (train, test)[i].index
            parts[i].append(values)
        metadata["datetime_encoding"] = "skrub train-fit weekday+circular"
    result = [pd.concat(p, axis=1) for p in parts]
    if not result[0].columns.is_unique:
        raise ValueError("Generated input feature names collide with original columns")
    return *result, metadata


@lru_cache(maxsize=1)
def prepared_table(root):
    tables = list(root.glob("**/dataset.parquet"))
    if len(tables) != 1:
        raise ValueError(f"Expected one prepared dataset version for {root}; found {len(tables)}")
    table = tables[0]
    folder = table.parent
    task = json.loads((folder / "task_metadata.predictive-ml-task-mold-v1.json").read_text())
    split_path = folder / "experiment_metadata.predictive-ml-splits-mold-v1.json"
    splits = json.loads(split_path.read_text())["splits"]
    frame = pd.read_parquet(table)
    dtypes = json.loads((folder / "dtypes.json").read_text())
    for col, dtype in dtypes.items():
        frame[col] = frame[col].astype(dtype)
    return table, task, split_path, splits, frame


def load_split(config):
    root = Paths.resolve().data / "beyond_arena" / config["task"]
    table, task, split_path, splits, frame = prepared_table(root)
    train, test = splits[str(config["repeat"])][str(config["fold"])]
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
            "split_path": str(split_path),
            "runtime_file_verification": False,
            "repeat": config["repeat"],
            "fold": config["fold"],
            "table_path": str(table),
        },
    )
