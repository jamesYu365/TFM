"""Assemble TALENT numerical/categorical arrays without replacing its splits."""

import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def array_header(path):
    """Inspect shape and dtype without loading or unpickling an array."""
    path = Path(path)
    with path.open("rb") as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f"Unsupported NPY header version {version}: {path}")
        if (
            not dtype.hasobject
            and stream.tell() + math.prod(shape) * dtype.itemsize != path.stat().st_size
        ):
            raise ValueError(f"NPY payload length mismatch: {path}")
    return shape, dtype


def validate_task(directory):
    directory = Path(directory)
    info = json.loads((directory / "info.json").read_text())
    rows = {}
    for split in ["train", "val", "test"]:
        shape, _ = array_header(directory / f"y_{split}.npy")
        rows[split] = shape[0]
        if f"{split}_size" in info and rows[split] != info[f"{split}_size"]:
            raise ValueError(f"Target row count differs from metadata: {directory}/{split}")
        for prefix, key in [("N", "n_num_features"), ("C", "n_cat_features")]:
            count = info.get(key, 0)
            path = directory / f"{prefix}_{split}.npy"
            if not path.exists() and count == 0:
                continue
            feature_shape, _ = array_header(path)
            if feature_shape != (rows[split], count):
                raise ValueError(f"Feature shape differs from metadata: {path}")
    return {
        "task": directory.name,
        "task_type": info["task_type"],
        "n_rows": sum(rows.values()),
        "n_cols": info.get("n_num_features", 0) + info.get("n_cat_features", 0),
        "split_rows": rows,
    }


def unpack(archive, destination):
    """Extract a verified public archive into a new directory."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite extracted data: {destination}")
    with ZipFile(archive) as z:
        base = destination.resolve()
        for entry in z.infolist():
            target = (base / entry.filename).resolve()
            if (
                not target.is_relative_to(base)
                or (entry.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise ValueError(f"Invalid archive entry: {entry.filename}")
        destination.mkdir(parents=True)
        z.extractall(destination)


def load_task(directory, selected_splits=("train", "val", "test")):
    """Load trusted, provenance-checked TALENT arrays, including object labels/categories."""
    directory = Path(directory)
    info = json.loads((directory / "info.json").read_text())
    splits = {}
    for split in selected_splits:
        pieces = []
        for prefix in ["N", "C"]:
            path = directory / f"{prefix}_{split}.npy"
            if path.exists():
                array = np.load(path, allow_pickle=True)
                if prefix == "N" and array.dtype.hasobject:
                    array = array.astype(np.float64)
                frame = pd.DataFrame(
                    array, columns=[f"{prefix}_{i}" for i in range(array.shape[1])]
                )
                if prefix == "C":
                    frame = frame.astype("category")
                pieces.append(frame)
        if not pieces:
            raise ValueError(f"No feature arrays for split {split}")
        lengths = {len(f) for f in pieces}
        # Official TALENT distributes object labels as well as object categorical features.
        # The caller must prepare these from the verified publisher archive/receipts first.
        y = np.load(directory / f"y_{split}.npy", allow_pickle=True)
        if info["task_type"] == "regression":
            y = y.astype(np.float64)
        if lengths != {len(y)}:
            raise ValueError(f"Feature/label lengths disagree for split {split}")
        splits[split] = (pd.concat(pieces, axis=1), y)
    return splits, info
