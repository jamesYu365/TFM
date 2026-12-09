"""Official TabICL adapter; downloads are handled before timed inference."""

from tfm.io import recorded_hash, resources
from tfm.paths import Paths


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

    def fit(self, X, y):
        if hasattr(self.model, "model_"):
            self.model.model_.clear_cache()
            # The pinned TabICL fit rebuilds all dataset preprocessing but always
            # reloads weights. Retain only that frozen network across refits.
            self.model._load_model = lambda: None
        self.model.fit(X, y)

    def predict(self, X):
        if self.regression:
            return self.model.predict(X)
        return self.model.predict_proba(X)
