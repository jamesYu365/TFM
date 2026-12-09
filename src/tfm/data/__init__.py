"""Official split loading shared by partial and full model evaluation."""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from tfm.io import resources, sha256, verify_receipt
from tfm.paths import Paths


def evaluation_split(config):
    suite = config["suite"]
    if suite == "beyondarena" and config.get("text_modality", False) is not False:
        raise NotImplementedError(
            "Text or unknown-modality tasks need an explicit text evaluation policy"
        )
    data = Paths.resolve().data
    if suite == "beyondarena":
        from tfm.data.beyondarena import load_split

        train, test, y_train, y_test, meta = load_split(config)
        root = data / "beyond_arena"
        table = Path(meta["table_path"])
        for file in [table, *table.parent.glob("*.json")]:
            verify_receipt(root, str(file.relative_to(root)), resources()["datasets"][suite])
    elif suite == "tabarena":
        root = data / "tabarena_v0.1" / config["task"]
        receipt = json.loads((root / "receipt.json").read_text())
        split_file = f"r{config['repeat']}-f{config['fold']}"
        for file, expected in [
            ("features.parquet", receipt["features_sha256"]),
            ("target.parquet", receipt["target_sha256"]),
            (split_file + ".npz", receipt["split_sha256"][split_file]),
        ]:
            if sha256(root / file) != expected:
                raise ValueError(f"Resource checksum differs: {root / file}")
        frame, y = (
            pd.read_parquet(root / "features.parquet"),
            pd.read_parquet(root / "target.parquet").iloc[:, 0],
        )
        with np.load(root / (split_file + ".npz"), allow_pickle=False) as split:
            train, test = frame.iloc[split["train"]], frame.iloc[split["test"]]
            y_train, y_test = y.iloc[split["train"]], y.iloc[split["test"]]
        meta = {**receipt, "problem_type": receipt["task_type"], "split": split_file}
    elif suite == "talent":
        from tfm.data.talent import load_task

        subset = config.get("subset", "basic")
        matches = list((data / "talent" / subset).glob(f"**/{config['task']}/info.json"))
        if len(matches) != 1:
            raise ValueError(f"Expected one TALENT task: {config}")
        root = matches[0].parent
        if subset == "large":
            receipt = json.loads((root / "receipt.json").read_text())
            if receipt["status"] != "completed":
                raise ValueError(f"Incomplete TALENT task: {root}")
            for filename, entry in receipt["files"].items():
                if sha256(root / filename) != entry["sha256"]:
                    raise ValueError(f"TALENT checksum differs: {root / filename}")
        else:
            spec = resources()["datasets"]["talent"]
            archive = data / spec["directory"] / spec["canonical_archive"]
            verify_receipt(archive.parent, archive.name, spec)
            with zipfile.ZipFile(archive) as zipped:
                for file in root.iterdir():
                    if file.suffix in {".npy", ".json"}:
                        with zipped.open(f"data/{root.name}/{file.name}") as stream:
                            expected = hashlib.file_digest(stream, "sha256").hexdigest()
                        if sha256(file) != expected:
                            raise ValueError(f"Extracted TALENT file differs: {file}")
        splits, info = load_task(root)
        train, y_train = splits["train"]
        test, y_test = splits["test"]
        meta = {
            "problem_type": info["task_type"],
            "source": resources()["datasets"]["talent_large" if subset == "large" else "talent"],
            "sha256": {p.name: sha256(p) for p in root.iterdir() if p.suffix in {".json", ".npy"}},
            "validation_rows_held_out": len(splits["val"][1]),
        }
    else:
        raise ValueError(f"Unsupported suite: {suite}")
    regression = meta["problem_type"] == "regression"
    train, test, categorical = encode_features(train, test)
    y_train, y_test = np.asarray(y_train), np.asarray(y_test)
    if regression:
        y_train, y_test = y_train.astype(float), y_test.astype(float)
        classes = None
    else:
        encoder = LabelEncoder().fit(y_train)
        classes = encoder.classes_.astype(str).tolist()
        y_train, y_test = encoder.transform(y_train), encoder.transform(y_test)
    return train, test, y_train, y_test, regression, categorical, {**meta, "class_labels": classes}


def encode_features(train, test):
    """Fit categorical vocabularies on training rows; unseen query values become missing."""
    train, test = train.copy().reset_index(drop=True), test.copy().reset_index(drop=True)
    train.columns = test.columns = [str(c) for c in train.columns]
    categorical = []
    for index, column in enumerate(train.columns):
        if not pd.api.types.is_numeric_dtype(train[column]) or isinstance(
            train[column].dtype, pd.CategoricalDtype
        ):
            categorical.append(index)
            vocabulary = pd.Index(pd.unique(train[column].dropna().astype(object)))
            for frame in [train, test]:
                codes = pd.Categorical(frame[column].astype(object), categories=vocabulary).codes
                values = codes.astype(float)
                values[codes < 0] = np.nan
                frame[column] = pd.Categorical(
                    values, categories=np.arange(len(vocabulary), dtype=float)
                )
        else:
            train[column] = train[column].astype(float)
            test[column] = test[column].astype(float)
    return train, test, categorical
