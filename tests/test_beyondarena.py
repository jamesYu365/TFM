import json

import pandas as pd
import pytest

from tfm.data.beyondarena import load_split


def fixture_table(tmp_path, monkeypatch, train, test):
    monkeypatch.setenv("TFM_DATA_DIR", str(tmp_path))
    folder = tmp_path / "beyond_arena/example/version1"
    folder.mkdir(parents=True)
    pd.DataFrame({"x": [1, 2, 3], "label": ["no", "yes", "no"]}).to_parquet(
        folder / "dataset.parquet"
    )
    (folder / "task_metadata.predictive-ml-task-mold-v1.json").write_text(
        json.dumps(
            {
                "target_column_name": "label",
                "problem_type": "binary_classification",
            }
        )
    )
    (folder / "experiment_metadata.predictive-ml-splits-mold-v1.json").write_text(
        json.dumps({"splits": {"0": {"0": [train, test]}}})
    )
    (folder / "dtypes.json").write_text(json.dumps({"x": "int64", "label": "category"}))


def test_uses_official_indices_without_reshuffling(tmp_path, monkeypatch):
    fixture_table(tmp_path, monkeypatch, [2, 0], [1])
    X_train, X_test, y_train, _, _ = load_split({"task": "example", "repeat": 0, "fold": 0})
    assert X_train.x.tolist() == [3, 1]
    assert X_test.x.tolist() == [2]
    assert y_train.tolist() == ["no", "no"]
    assert "label" not in X_train


def test_rejects_overlapping_official_split(tmp_path, monkeypatch):
    fixture_table(tmp_path, monkeypatch, [0, 1], [1, 2])
    with pytest.raises(ValueError, match="overlapping"):
        load_split({"task": "example", "repeat": 0, "fold": 0})
