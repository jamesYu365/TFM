"""Small, local-checkpoint adapters shared by partial and full evaluations."""

import gc
import importlib.resources
import json

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin

from tfm.io import recorded_hash, resources
from tfm.models.tabicl import TabICLAdapter
from tfm.paths import Paths


class AdapterSession:
    """One active model per GPU worker; contexts are replaced through each model's fit API."""

    def __init__(self):
        self.key = None
        self.adapter = None
        self.metadata = None

    def clear(self):
        if self.adapter is not None:
            if isinstance(self.adapter, LimiXAdapter):
                self.adapter.model.close()
            self.adapter = None
            self.metadata = None
            self.key = None
            if "tabpfn.model_loading" in __import__("sys").modules:
                from tabpfn.model_loading import clear_built_model_cache

                clear_built_model_cache()
            gc.collect()
            torch.cuda.empty_cache()

    def get(self, family, config, regression, categorical, seed, threads):
        key = (
            family,
            json.dumps(config, sort_keys=True),
            regression,
            tuple(categorical),
            seed,
            threads,
        )
        reused = self.key == key
        if not reused:
            self.clear()
            self.adapter, self.metadata = create_adapter(
                family, config, regression, categorical, seed, threads
            )
            self.key = key
        return self.adapter, {**self.metadata, "weights_reused": reused}


def create_adapter(family, config, regression, categorical, seed, threads):
    spec = resources()["models"][family]
    root = Paths.resolve().models / spec["directory"]
    task = "regression" if regression else "classification"
    filename = "regressor" if regression else "classifier"
    count = config["n_estimators"]
    if family == "tabicl":
        relative = f"tabicl-{filename}-v2-20260212.ckpt"
    elif family == "causilo":
        relative = f"{filename}/model.safetensors"
    elif family == "tabpfn":
        relative = "tabpfn-v3.5-20260909.safetensors"
    elif family == "kumo":
        relative = f"{config['size']}/{filename}.pt"
    elif family == "limix":
        relative = "LimiX-2.ckpt"
    else:
        raise ValueError(f"Unsupported model family: {family}")
    path = root / relative
    metadata = {
        **spec,
        "checkpoint": relative,
        "download_sha256": recorded_hash(root, relative, spec),
        "options": config,
        "runtime_file_verification": False,
    }
    if family == "tabicl":
        adapter = TabICLAdapter(
            {**config, "kv_cache": False, "use_fa3": False, "offload_mode": "gpu"},
            path,
            task,
            "cuda",
            threads,
            seed,
        )
    elif family == "causilo":
        from causilo import CausiloClassifier, CausiloRegressor

        cls = CausiloRegressor if regression else CausiloClassifier
        model = cls(
            checkpoint_path=str(path.parent),
            n_estimators=count,
            random_state=seed,
            device="cuda:0",
            use_kv_cache=False,
        )
        adapter = SklearnAdapter(model, regression)
    elif family == "tabpfn":
        from tabpfn import TabPFNClassifier, TabPFNRegressor

        cls = TabPFNRegressor if regression else TabPFNClassifier
        model = cls(
            model_path=str(path),
            n_estimators=count,
            categorical_features_indices=categorical,
            random_state=seed,
            device="cuda:0",
            n_preprocessing_jobs=threads,
            ignore_pretraining_limits=config.get("ignore_pretraining_limits", False),
            show_progress_bar=False,
        )
        adapter = SklearnAdapter(model, regression)
    elif family == "kumo":
        adapter = KumoAdapter(path, config, regression, seed)
    else:
        from ldm_limix import LimiXPredictor

        name = (
            "reg_default_noretrieval_v2.json" if regression else "cls_default_noretrieval_v2.json"
        )
        source = importlib.resources.files("ldm_limix.config").joinpath(name)
        inference = json.loads(source.read_text())
        inference["pipelines"] = inference["pipelines"][:count]
        # Resource retries must preserve all members and feature transforms.
        # Upstream otherwise permits skipping failed classification pipelines.
        inference.setdefault("adaptive_svd", {})["retry_on_cuda_resource_error"] = False
        metadata["effective_inference_config"] = inference
        model = LimiXPredictor(
            device=torch.device("cuda:0"),
            model_path=str(path),
            inference_config=inference,
            categorical_features_indices=categorical,
            seed=seed,
            gpu_ids=[0],
            enable_preprocess_parallel=False,
            preprocess_num_jobs=threads,
            use_data_cache=False,
        )
        adapter = LimiXAdapter(model, regression, seed)
    return adapter, metadata


class SklearnAdapter:
    def __init__(self, model, regression):
        self.model, self.regression = model, regression

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        if self.regression:
            return self.model.predict(X)
        probability = self.model.predict_proba(X)
        return probability[:, np.argsort(self.model.classes_)]


class LimiXAdapter:
    def __init__(self, model, regression, seed=42):
        self.model, self.regression = model, regression
        self.seed = seed
        self.many_class = None

    def fit(self, X, y):
        # LimiX public API prepares context and predicts together.
        self.X = X.to_numpy(dtype=np.float32, na_value=np.nan)
        self.y = np.asarray(y)
        self.many_class = None
        if not self.regression and len(np.unique(y)) > 10:
            from tabpfn_extensions.many_class import ManyClassClassifier

            self.many_class = ManyClassClassifier(
                estimator=LimiXClassifier(self.model), alphabet_size=10, random_state=self.seed
            ).fit(self.X, self.y)

    def predict(self, X):
        if self.many_class is not None:
            return self.many_class.predict_proba(X.to_numpy(dtype=np.float32, na_value=np.nan))
        return self.model.predict(
            self.X,
            self.y,
            X.to_numpy(dtype=np.float32, na_value=np.nan),
            task_type="Regression" if self.regression else "Classification",
        )

    def inference_metadata(self):
        return {
            "classification_strategy": "ecoc" if self.many_class is not None else "native",
            "ecoc_code_rows": (
                int(self.many_class.code_book_.shape[0]) if self.many_class is not None else None
            ),
            "native_ensemble_members": len(self.model.inference_pipeline_config),
            "partial_ensemble_allowed": False,
            "cuda_pipeline_fallback_audit": self.model.cuda_pipeline_fallback_audit,
        }


class LimiXClassifier(ClassifierMixin, BaseEstimator):
    """The official ECOC wrapper's sklearn interface, sharing only frozen weights."""

    def __init__(self, predictor):
        self.predictor = predictor

    def __sklearn_clone__(self):
        # ECOC executes code rows sequentially. Each clone has its own context;
        # the public predictor rebuilds preprocessing on every prediction.
        return type(self)(self.predictor)

    def fit(self, X, y):
        self.X_, self.y_ = X, y
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        return self.predictor.predict(self.X_, self.y_, X, task_type="Classification")


class KumoAdapter:
    def __init__(self, path, config, regression, seed):
        import sdm

        self.sdm, self.regression = sdm, regression
        self.device = torch.device("cuda:0")
        self.count, self.seed = config["n_estimators"], seed
        task = "regression" if regression else "classification"
        self.model = sdm.models.KumoTabular(
            task=task, size=config["size"], pretrained=False, device="meta"
        )
        # Same key migration as upstream, using the prepared local checkpoint.
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = {k.replace(".sdpa.query_scaling.", ".query_scaling."): v for k, v in state.items()}
        self.model.models[task].load_state_dict(state, assign=True)
        self.model.to(self.device).eval()

    def table(self, frame, stypes):
        return self.sdm.TableTensor.from_pandas(df=frame, stypes=stypes, device=self.device)

    def fit(self, X, y):
        # As in upstream's tabular benchmark: infer once on context, reuse for every query.
        y = np.asarray(y)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        if y.ndim != 1:
            raise ValueError("Kumo evaluation expects a single target column")
        self.stypes = self.sdm.infer_stypes(X)
        self.X = self.table(X, self.stypes)
        self.n_classes = len(np.unique(y))
        target = pd.Series(y, name="target")
        if not self.regression:
            target = target.astype("category")
        target_type = "numerical" if self.regression else "categorical"
        self.y = self.table(target.to_frame(), {"target": target_type})

    def predict(self, X):
        with torch.amp.autocast(
            self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"
        ):
            out = self.model(
                x_context=self.X,
                y_context=self.y,
                x_query=self.table(X, self.stypes),
                num_estimators=self.count,
                generator=torch.Generator(self.device).manual_seed(self.seed),
            )
        values = out.numerical.float().cpu().numpy()
        if self.regression:
            # Matches the upstream tabular benchmark's point estimate.
            return values.mean(axis=-1)
        probability = np.zeros((len(X), self.n_classes), dtype=np.float32)
        probability[:, [int(c) for c in out.numerical_columns]] = values
        return probability
