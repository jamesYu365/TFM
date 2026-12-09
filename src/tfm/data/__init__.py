"""Official split loading shared by partial and full model evaluation."""

import json
import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from tfm.io import resources
from tfm.paths import Paths


@lru_cache(maxsize=2)
def read_table(path):
    """Bounded cache of raw tables; encoding always copies and fits on the current fold."""
    return pd.read_parquet(path)


def tabarena_task_type(task_id, receipt):
    """Use the cached OpenML task definition, including for older preparation receipts."""
    definition = (
        Paths.resolve().data / "openml_cache/org/openml/www/tasks" / str(task_id) / "task.xml"
    )
    if definition.is_file():
        tree = ET.parse(definition)
        task_type = int(tree.findtext(".//{*}task_type_id"))
    else:
        task_type = receipt.get("task_type_id")
    if task_type is not None:
        return "classification" if task_type == 1 else "regression"
    return receipt["task_type"]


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
    elif suite == "tabarena":
        root = data / "tabarena_v0.1" / config["task"]
        receipt = json.loads((root / "receipt.json").read_text())
        split_file = f"r{config['repeat']}-f{config['fold']}"
        frame, y = (
            read_table(root / "features.parquet"),
            read_table(root / "target.parquet").iloc[:, 0],
        )
        with np.load(root / (split_file + ".npz"), allow_pickle=False) as split:
            train, test = frame.iloc[split["train"]], frame.iloc[split["test"]]
            y_train, y_test = y.iloc[split["train"]], y.iloc[split["test"]]
        meta = {
            **receipt,
            "problem_type": tabarena_task_type(config["task"], receipt),
            "split": split_file,
        }
    elif suite == "talent":
        from tfm.data.talent import load_task

        subset = config.get("subset", "basic")
        matches = list((data / "talent" / subset).glob(f"**/{config['task']}/info.json"))
        if len(matches) != 1:
            raise ValueError(f"Expected one TALENT task: {config}")
        root = matches[0].parent
        splits, info = load_task(root, selected_splits=("train", "test"))
        train, y_train = splits["train"]
        test, y_test = splits["test"]
        meta = {
            "problem_type": info["task_type"],
            "source": resources()["datasets"]["talent_large" if subset == "large" else "talent"],
            "path": str(root),
            "validation_policy": "held out; not loaded or merged into training",
            "validation_rows_held_out": info.get("val_size"),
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
    return (
        train,
        test,
        y_train,
        y_test,
        regression,
        categorical,
        {**meta, "class_labels": classes, "runtime_file_verification": False},
    )


def encode_features(train, test):
    """Fit categorical vocabularies on training rows; unseen query values become missing."""
    train, test = train.copy().reset_index(drop=True), test.copy().reset_index(drop=True)
    train.columns = test.columns = [str(c) for c in train.columns]
    if all(
        pd.api.types.is_numeric_dtype(dtype) and not isinstance(dtype, pd.CategoricalDtype)
        for dtype in train.dtypes
    ):
        # Cast numeric blocks together; assigning thousands of columns one at a time
        # repeatedly splits pandas blocks, even when every column is already float.
        return train.astype(float), test.astype(float), []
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
