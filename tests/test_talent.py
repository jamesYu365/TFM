import json
from zipfile import ZipFile

import numpy as np
import pytest

from tfm.data.talent import array_header, load_task, unpack, validate_task


def test_talent_preserves_splits_and_categorical_types(tmp_path):
    (tmp_path / "info.json").write_text(json.dumps({"task_type": "binclass"}))
    for split, n in [("train", 3), ("val", 2), ("test", 1)]:
        np.save(tmp_path / f"N_{split}.npy", np.arange(n).reshape(-1, 1))
        np.save(tmp_path / f"C_{split}.npy", np.full((n, 1), "A", dtype=object))
        np.save(tmp_path / f"y_{split}.npy", np.zeros(n))
    splits, _ = load_task(tmp_path)
    assert [len(splits[s][0]) for s in ["train", "val", "test"]] == [3, 2, 1]
    assert str(splits["train"][0]["C_0"].dtype) == "category"


def test_unpack_rejects_path_traversal(tmp_path):
    archive = tmp_path / "bad.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("../outside", "bad")
    with pytest.raises(ValueError, match="Invalid archive"):
        unpack(archive, tmp_path / "output")
    assert not (tmp_path / "outside").exists()


def test_header_validation_detects_truncated_payload(tmp_path):
    path = tmp_path / "array.npy"
    np.save(path, np.ones((3, 2)))
    assert array_header(path)[0] == (3, 2)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="payload length"):
        array_header(path)


def test_task_validation_checks_rows_and_columns(tmp_path):
    (tmp_path / "info.json").write_text(
        json.dumps({"task_type": "regression", "n_num_features": 2})
    )
    for split in ["train", "val", "test"]:
        np.save(tmp_path / f"N_{split}.npy", np.ones((3, 2)))
        np.save(tmp_path / f"y_{split}.npy", np.ones(3))
    assert validate_task(tmp_path)["n_rows"] == 9
    np.save(tmp_path / "N_test.npy", np.ones((2, 2)))
    with pytest.raises(ValueError, match="shape differs"):
        validate_task(tmp_path)


def test_loads_official_object_label_format(tmp_path):
    (tmp_path / "info.json").write_text(json.dumps({"task_type": "binclass"}))
    for split in ["train", "val", "test"]:
        np.save(tmp_path / f"N_{split}.npy", np.array([[1.0], [2.0]], dtype=object))
        np.save(tmp_path / f"y_{split}.npy", np.array(["no", "yes"], dtype=object))
    splits, _ = load_task(tmp_path)
    assert splits["test"][1].tolist() == ["no", "yes"]
    assert str(splits["test"][0]["N_0"].dtype) == "float64"
