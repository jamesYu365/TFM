"""Assemble TALENT numerical/categorical arrays without replacing its splits."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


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


def load_task(directory):
    """Load trusted, provenance-checked TALENT arrays; object categories may use pickle."""
    directory = Path(directory)
    info = json.loads((directory / "info.json").read_text())
    splits = {}
    for split in ["train", "val", "test"]:
        pieces = []
        for prefix in ["N", "C"]:
            path = directory / f"{prefix}_{split}.npy"
            if path.exists():
                array = np.load(path, allow_pickle=prefix == "C")
                frame = pd.DataFrame(
                    array, columns=[f"{prefix}_{i}" for i in range(array.shape[1])]
                )
                if prefix == "C":
                    frame = frame.astype("category")
                pieces.append(frame)
        if not pieces:
            raise ValueError(f"No feature arrays for split {split}")
        lengths = {len(f) for f in pieces}
        y = np.load(directory / f"y_{split}.npy", allow_pickle=False)
        if lengths != {len(y)}:
            raise ValueError(f"Feature/label lengths disagree for split {split}")
        splits[split] = (pd.concat(pieces, axis=1), y)
    return splits, info
