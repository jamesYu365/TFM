"""Official TabICL adapter; downloads are handled before timed inference."""

import os
from functools import partial

import numpy as np
from joblib import Parallel, delayed, parallel_config
from sklearn.preprocessing import PowerTransformer
from sklearn.preprocessing._data import _is_constant_feature

from tfm.io import recorded_hash, resources
from tfm.paths import Paths


def optimize_power_columns(X, indices):
    transformer = PowerTransformer(method="yeo-johnson")
    return [transformer._yeo_johnson_optimize(X[:, index]) for index in indices]


class ParallelPowerTransformer(PowerTransformer):
    """Parallelize independent lambda fits; retain sklearn's transform and scaling code."""

    def __init__(
        self, method="yeo-johnson", *, standardize=True, copy=True, n_jobs=8, min_features=1024
    ):
        super().__init__(method=method, standardize=standardize, copy=copy)
        self.n_jobs = n_jobs
        self.min_features = min_features

    def _fit(self, X, y=None, force_transform=False):
        if self.method != "yeo-johnson" or self.n_jobs <= 1 or X.shape[1] < self.min_features:
            return super()._fit(X, y, force_transform)
        checked = self._check_input(X, in_fit=True, check_positive=True)
        mean = np.mean(checked, axis=0, dtype=np.float64)
        var = np.var(checked, axis=0, dtype=np.float64)
        indices = np.flatnonzero(~_is_constant_feature(var, mean, len(checked)))
        with parallel_config(backend="loky", inner_max_num_threads=1):
            blocks = Parallel(n_jobs=self.n_jobs)(
                delayed(optimize_power_columns)(checked, part)
                for part in np.array_split(indices, self.n_jobs * 4)
                if len(part)
            )
        self._parallel_lambdas = iter(value for block in blocks for value in block)
        try:
            # The pinned sklearn implementation retains the same constant-column handling,
            # transformations, standardization and output layout, consuming lambdas in order.
            return super()._fit(X, y, force_transform)
        finally:
            del self._parallel_lambdas

    def _yeo_johnson_optimize(self, x):
        if hasattr(self, "_parallel_lambdas"):
            return next(self._parallel_lambdas)
        return super()._yeo_johnson_optimize(x)


def checkpoint_path(config):
    spec = resources()["models"][config["resource"]]
    path = Paths.resolve().models / spec["directory"] / config["checkpoint"]
    if not path.is_file():
        raise FileNotFoundError(
            f"Prepare model first with tfm-prepare models tabicl --execute: {path}"
        )
    return path, {
        "repo_id": spec["repo_id"],
        "revision": spec["revision"],
        "download_sha256": recorded_hash(path.parent, path.name, spec),
        "runtime_file_verification": False,
    }


class TabICLAdapter:
    def __init__(self, config, path, problem_type, device, threads, seed):
        from tabicl import TabICLClassifier, TabICLRegressor

        cls = TabICLRegressor if problem_type == "regression" else TabICLClassifier
        expected = "regressor" if problem_type == "regression" else "classifier"
        if expected not in path.name:
            raise ValueError(f"The task requires a TabICL {expected} checkpoint")
        self.model = cls(
            model_path=str(path),
            allow_auto_download=False,
            device=device,
            n_estimators=config["n_estimators"],
            batch_size=config["n_estimators"],
            kv_cache=config["kv_cache"],
            use_amp=config["use_amp"],
            use_fa3=config["use_fa3"],
            offload_mode=config["offload_mode"],
            n_jobs=threads,
            random_state=seed,
        )
        self.regression = problem_type == "regression"
        self.preprocess_jobs = min(
            config.get("preprocess_jobs", 1),
            max(1, 64 // int(os.environ.get("TFM_GPU_WORKERS", "1"))),
        )

    def fit(self, X, y):
        if hasattr(self.model, "model_"):
            self.model.model_.clear_cache()
            # The pinned TabICL fit rebuilds all dataset preprocessing but always
            # reloads weights. Retain only that frozen network across refits.
            self.model._load_model = lambda: None
        if self.preprocess_jobs <= 1:
            self.model.fit(X, y)
            return
        import tabicl._sklearn.preprocessing as preprocessing

        original = preprocessing.PowerTransformer
        preprocessing.PowerTransformer = partial(
            ParallelPowerTransformer, n_jobs=self.preprocess_jobs
        )
        try:
            self.model.fit(X, y)
        finally:
            preprocessing.PowerTransformer = original

    def predict(self, X):
        if self.regression:
            return self.model.predict(X)
        return self.model.predict_proba(X)
