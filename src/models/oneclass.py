import logging

import mlflow
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.svm import OneClassSVM

from src.config import RANDOM_SEED
from src.models.features import build_tfidf_vectorizer
from src.utils.metrics import threshold_metrics, binary_metrics

logger = logging.getLogger(__name__)


def _to_binary(y: np.ndarray) -> np.ndarray:
    return np.where(y == 1, 0, 1)


def _log_oneclass_metrics(pipeline, texts_val, y_val, prefix: str) -> None:
    y_pred_raw = pipeline.predict(texts_val)
    y_scores_raw = pipeline.decision_function(texts_val)
    y_prob = 1 - (y_scores_raw - y_scores_raw.min()) / (y_scores_raw.max() - y_scores_raw.min() + 1e-10)
    y_pred = _to_binary(y_pred_raw)

    y_val_arr = np.array(y_val)

    if len(set(y_val)) < 2 or len(set(y_pred)) < 2:
        mlflow.log_metric(f"{prefix}_n_val", len(y_val))
        mlflow.log_metric(f"{prefix}_n_pred_positive", int(y_pred.sum()))
        logger.info(f"  {prefix} WARNING: only one class in validation/prediction, skipping metrics")
        return

    metrics = threshold_metrics(y_prob, y_val_arr, f"{prefix}_")
    bm = binary_metrics(y_val_arr, y_pred)
    metrics[f"{prefix}_accuracy"] = bm["accuracy"]
    metrics[f"{prefix}_precision"] = bm["precision"]
    metrics[f"{prefix}_recall"] = bm["recall"]
    metrics[f"{prefix}_f1"] = bm["f1"]
    metrics[f"{prefix}_fpr"] = bm["fpr"]

    mlflow.log_metrics(metrics)

    logger.info(f"  {prefix} Accuracy: {bm['accuracy']:.4f}")
    logger.info(f"  {prefix} Precision (AI): {bm['precision']:.4f}")
    logger.info(f"  {prefix} Recall (AI): {bm['recall']:.4f}")
    logger.info(f"  {prefix} F1: {bm['f1']:.4f}")
    logger.info(f"  {prefix} FPR: {bm['fpr']:.4f}")


def train_oneclass_svm(texts_train, texts_val, y_val,
                       experiment_name: str = "oneclass_svm") -> tuple:
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run() as run:
        model_params = {
            "nu": 0.05,
            "kernel": "rbf",
            "gamma": "auto",
        }
        mlflow.log_params({"model_type": "OneClassSVM", **model_params})

        pipeline = Pipeline([
            ("tfidf", build_tfidf_vectorizer()),
            ("clf", OneClassSVM(**model_params)),
        ])
        pipeline.fit(texts_train)

        _log_oneclass_metrics(pipeline, texts_val, y_val, "val")
        mlflow.sklearn.log_model(pipeline, "model", pip_requirements=[])

        return pipeline, run.info.run_id


def train_isolation_forest(texts_train, texts_val, y_val,
                           experiment_name: str = "oneclass_if") -> tuple:
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run() as run:
        model_params = {
            "n_estimators": 200,
            "max_samples": "auto",
            "contamination": 0.05,
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
        }
        mlflow.log_params({"model_type": "IsolationForest", **model_params})

        pipeline = Pipeline([
            ("tfidf", build_tfidf_vectorizer()),
            ("clf", IsolationForest(**model_params)),
        ])
        pipeline.fit(texts_train)

        _log_oneclass_metrics(pipeline, texts_val, y_val, "val")
        mlflow.sklearn.log_model(pipeline, "model", pip_requirements=[])

        return pipeline, run.info.run_id
