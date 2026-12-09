import numpy as np
import pytest

from tfm.evaluation.metrics import task_metrics


def test_metrics_use_model_class_order():
    result = task_metrics(["no", "yes"], [[0.9, 0.1], [0.2, 0.8]], ["no", "yes"])
    assert result["accuracy"] == 1
    assert result["auroc"] == 1


def test_rejects_invalid_probability_mass():
    with pytest.raises(AssertionError):
        task_metrics([0], np.array([[0.2, 0.2]]), [0, 1])


def test_regression_metrics_keep_original_target_scale():
    result = task_metrics([10, 20, 30], [12, 18, 32])
    assert result["rmse"] == 2
    assert result["mae"] == 2
    assert result["r2"] == pytest.approx(0.94)
