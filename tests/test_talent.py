import json
from zipfile import ZipFile

import numpy as np
import pytest

from tfm.data.talent import load_task, unpack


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
