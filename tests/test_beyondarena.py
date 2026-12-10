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


def test_table_cache_reuses_raw_table_but_keeps_fold_context_separate(tmp_path, monkeypatch):
    from tfm.data import encode_features

    fixture_table(tmp_path, monkeypatch, [2, 0], [1])
    original = pd.read_parquet
    reads = []

    def read(path):
        reads.append(path)
        return original(path)

    monkeypatch.setattr("tfm.data.beyondarena.pd.read_parquet", read)
    first = load_split({"task": "example", "repeat": 0, "fold": 0})
    encoded, _, _ = encode_features(first[0], first[1])
    encoded.iloc[0, 0] = 999
    second = load_split({"task": "example", "repeat": 0, "fold": 0})
    assert len(reads) == 1
    assert second[0].x.tolist() == [3, 1]


def test_rejects_overlapping_official_split(tmp_path, monkeypatch):
    fixture_table(tmp_path, monkeypatch, [0, 1], [1, 2])
    with pytest.raises(ValueError, match="overlapping"):
        load_split({"task": "example", "repeat": 0, "fold": 0})


def test_evaluation_categories_fit_training_rows_only():
    from tfm.data import encode_features

    train = pd.DataFrame({"category": ["a", "b", None], "number": [1, 2, 3]})
    query = pd.DataFrame({"category": ["b", "new", None], "number": [4, 5, 6]})
    encoded, transformed, indices = encode_features(train, query)
    assert indices == [0]
    assert encoded.category.cat.categories.tolist() == [0, 1]
    assert transformed.category.iloc[0] == encoded.category.iloc[1]
    assert transformed.category.iloc[1:].isna().all()
    assert transformed.number.tolist() == [4, 5, 6]
    assert train.category.iloc[0] == "a"


def test_numeric_encoding_keeps_values_order_and_input_unchanged():
    from tfm.data import encode_features

    train = pd.DataFrame({2: [1, 2], 0: [0.25, float("nan")], 1: [True, False]}, index=[5, 7])
    query = train.iloc[::-1].copy()
    original = train.copy(deep=True)
    encoded, transformed, categories = encode_features(train, query)
    expected = train.reset_index(drop=True).astype(float)
    expected.columns = ["2", "0", "1"]
    pd.testing.assert_frame_equal(encoded, expected)
    pd.testing.assert_frame_equal(transformed, expected.iloc[::-1].reset_index(drop=True))
    assert categories == []
    pd.testing.assert_frame_equal(train, original)


def test_tabpfn_adapter_forwards_explicit_official_size_guard_setting(monkeypatch):
    from types import SimpleNamespace

    from tfm.models.adapters import create_adapter

    kwargs = {}

    def constructor(**options):
        kwargs.update(options)
        return SimpleNamespace()

    monkeypatch.setattr("tabpfn.TabPFNClassifier", constructor)
    create_adapter(
        "tabpfn", {"n_estimators": 8, "ignore_pretraining_limits": True}, False, [], 42, 4
    )
    assert kwargs["ignore_pretraining_limits"] is True
    assert kwargs["n_estimators"] == 8


def test_limix_many_class_preserves_labels_and_shares_only_predictor():
    import numpy as np
    from sklearn.base import clone

    from tfm.models.adapters import LimiXAdapter, LimiXClassifier

    class Predictor:
        def __init__(self):
            self.calls = []

        def predict(self, X, y, query, task_type):
            self.calls.append((len(y), len(np.unique(y))))
            probability = np.bincount(np.searchsorted(np.unique(y), y)) / len(y)
            return np.tile(probability, (len(query), 1))

    predictor = Predictor()
    base = LimiXClassifier(predictor)
    assert clone(base).predictor is predictor
    assert not hasattr(base, "X_")
    frame = pd.DataFrame(np.random.default_rng(42).normal(size=(110, 3)))
    labels = np.arange(110) % 11
    adapter = LimiXAdapter(predictor, False, seed=42)
    adapter.fit(frame, labels)
    prediction = adapter.predict(frame.iloc[:7])
    assert prediction.shape == (7, 11)
    np.testing.assert_allclose(prediction.sum(axis=1), 1)
    np.testing.assert_array_equal(adapter.many_class.classes_, np.arange(11))
    assert predictor.calls and all(
        rows == 110 and 2 <= classes <= 10 for rows, classes in predictor.calls
    )
    adapter.fit(frame, labels % 3)
    assert adapter.many_class is None
    assert adapter.predict(frame.iloc[:7]).shape == (7, 3)


@pytest.mark.parametrize("type_id,expected", [(1, "classification"), (2, "regression")])
def test_tabarena_uses_official_cached_type_over_legacy_receipt(
    tmp_path, monkeypatch, type_id, expected
):
    from tfm.data import tabarena_task_type

    monkeypatch.setenv("TFM_DATA_DIR", str(tmp_path))
    folder = tmp_path / "openml_cache/org/openml/www/tasks/123"
    folder.mkdir(parents=True)
    (folder / "task.xml").write_text(
        f'<task xmlns="http://openml.org/openml"><task_type_id>{type_id}</task_type_id></task>'
    )
    assert tabarena_task_type(123, {"task_type": "regression"}) == expected


def test_official_text_cache_retains_unseen_query_semantics_and_missing_values(tmp_path):
    import numpy as np

    from tfm.data.beyondarena import TEXT_EMBEDDING_ID, prepare_features

    train = pd.DataFrame({"text": pd.Series([" Ａ  B ", None], dtype="string"), "x": [1, 2]})
    query = pd.DataFrame({"text": pd.Series(["new\x00 text"], dtype="string"), "x": [3]})
    cache = pd.DataFrame(
        np.arange(96, dtype=np.float32).reshape(3, 32), index=["a b", "", "new text"]
    )
    cache.to_parquet(tmp_path / f"tabarena_text_cache_{TEXT_EMBEDDING_ID}.parquet")
    X, Q, meta = prepare_features(train, query, tmp_path / "dataset.parquet")
    assert X.shape == (2, 33) and Q.shape == (1, 33)
    np.testing.assert_array_equal(X.iloc[:, 1:], cache.iloc[:2])
    np.testing.assert_array_equal(Q.iloc[:, 1:], cache.iloc[2:])
    assert meta["text_embedding_id"] == TEXT_EMBEDDING_ID
    assert train.text.iloc[0] == " Ａ  B "


def test_missing_text_cache_never_silently_drops_or_categorizes_text(tmp_path):
    from tfm.data.beyondarena import prepare_features

    frame = pd.DataFrame({"text": pd.Series(["free text"], dtype="string")})
    with pytest.raises(FileNotFoundError, match="semantic text cache"):
        prepare_features(frame, frame, tmp_path / "dataset.parquet")


def test_datetime_transform_uses_train_fitted_schema_and_keeps_row_order(tmp_path):
    import numpy as np

    from tfm.data.beyondarena import prepare_features

    train = pd.DataFrame(
        {"date": pd.to_datetime(["2020-01-01", "2020-03-05", None]), "x": [1, 2, 3]},
        index=[7, 5, 3],
    )
    query = pd.DataFrame({"date": pd.to_datetime(["2025-09-01 12:35:00"]), "x": [4]}, index=[9])
    X, Q, meta = prepare_features(train, query, tmp_path / "dataset.parquet")
    assert X.index.tolist() == [7, 5, 3] and Q.index.tolist() == [9]
    assert list(X.columns) == list(Q.columns)
    assert all(pd.api.types.is_numeric_dtype(d) for d in X.dtypes)
    assert Q.x.tolist() == [4] and np.isfinite(Q.to_numpy()).all()
    assert meta["datetime_columns"] == ["date"]


@pytest.mark.parametrize("regression", [False, True])
def test_kumo_reuses_training_schema_when_query_cardinality_changes(regression):
    import numpy as np
    import sdm
    import torch

    from tfm.models.adapters import KumoAdapter

    train = pd.DataFrame({"numeric": np.arange(200, dtype=float)})
    query = pd.DataFrame({"numeric": np.tile([0.0, 1.0], 100)})
    adapter = KumoAdapter.__new__(KumoAdapter)
    adapter.sdm, adapter.regression = sdm, regression
    adapter.device, adapter.count, adapter.seed = torch.device("cpu"), 1, 42
    target = np.ones(len(train)) if regression else np.arange(len(train)) % 2
    adapter.fit(train, target.reshape(-1, 1) if regression else target)
    assert sdm.infer_stypes(query) != adapter.stypes

    def model(**inputs):
        assert inputs["x_query"].numerical_columns == inputs["x_context"].numerical_columns
        if regression:
            assert inputs["y_context"].numerical_columns == ("target",)
        else:
            assert inputs["y_context"].categorical_columns == ("target",)
        return sdm.TableTensor(
            columns={sdm.Stype.numerical: ("0", "1")},
            numerical=torch.tensor([[0.6, 0.4]] * len(query)),
        )

    adapter.model = model
    predictions = adapter.predict(query)
    expected = np.full(len(query), 0.5) if regression else np.array([[0.6, 0.4]] * len(query))
    np.testing.assert_allclose(predictions, expected, atol=1e-7)
