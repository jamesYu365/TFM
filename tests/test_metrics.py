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


@pytest.mark.parametrize("fit_transform", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_parallel_power_preserves_sklearn_results(fit_transform, dtype):
    from sklearn.preprocessing import PowerTransformer

    from tfm.models.tabicl import ParallelPowerTransformer

    X = np.random.default_rng(42).normal(size=(80, 12)).astype(dtype)
    X[:, 0] = 3
    X[::7, 1] = np.nan
    heldout = X[:9].copy()
    base = PowerTransformer()
    parallel = ParallelPowerTransformer(n_jobs=2, min_features=1)
    if fit_transform:
        np.testing.assert_array_equal(parallel.fit_transform(X), base.fit_transform(X))
    else:
        parallel.fit(X)
        base.fit(X)
    np.testing.assert_array_equal(parallel.lambdas_, base.lambdas_)
    np.testing.assert_array_equal(parallel.transform(heldout), base.transform(heldout))
    assert not hasattr(parallel, "_parallel_lambdas")


def test_parallel_power_small_table_uses_serial_path(monkeypatch):
    from sklearn.preprocessing import PowerTransformer

    from tfm.models import tabicl

    def unexpected_parallel(*args, **kwargs):
        raise AssertionError("Small inputs should not start subprocesses")

    monkeypatch.setattr(tabicl, "Parallel", unexpected_parallel)
    X = np.random.default_rng(42).normal(size=(20, 3))
    np.testing.assert_array_equal(
        tabicl.ParallelPowerTransformer(n_jobs=2).fit_transform(X),
        PowerTransformer().fit_transform(X),
    )
