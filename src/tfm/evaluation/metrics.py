"""Prediction validation and task metrics."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def task_metrics(y, predictions, classes=None):
    predictions = np.asarray(predictions)
    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite predictions")
    if classes is None:
        return {
            "rmse": float(np.sqrt(mean_squared_error(y, predictions))),
            "mae": float(mean_absolute_error(y, predictions)),
            "r2": float(r2_score(y, predictions)),
        }
    if predictions.ndim != 2 or predictions.shape != (len(y), len(classes)):
        raise ValueError("Unexpected probability shape")
    if predictions.min() < 0 or predictions.max() > 1:
        raise ValueError("Probabilities outside [0, 1]")
    np.testing.assert_allclose(predictions.sum(1), 1, atol=1e-5, rtol=1e-5)
    result = {
        "accuracy": float(accuracy_score(y, np.asarray(classes)[predictions.argmax(1)])),
        "log_loss": float(log_loss(y, predictions, labels=classes)),
    }
    if len(classes) == 2 and len(np.unique(y)) == 2:
        result["auroc"] = float(roc_auc_score(np.asarray(y) == classes[1], predictions[:, 1]))
    return result
