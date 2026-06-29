import logging
import time


import mlflow
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import CLASSIFIER_THRESHOLDS, RANDOM_SEED
from src.models.features import build_tfidf_vectorizer
from src.utils.metrics import binary_metrics, threshold_metrics, calibrate_threshold

logger = logging.getLogger(__name__)


def _progress(msg: str) -> None:
    logger.info(f"[{time.strftime('%H:%M:%S')}] {msg}")


def train_logistic_regression(texts_train: list[str], y_train: list[int],
                              texts_val: list[str], y_val: list[int],
                              experiment_name: str = "baseline_lr") -> tuple:
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run() as run:
        _progress(f"Building TF-IDF vectorizer on {len(texts_train)} texts...")
        t0 = time.time()
        tfidf = build_tfidf_vectorizer()
        X_train = tfidf.fit_transform(texts_train)
        _progress(f"TF-IDF done ({len(tfidf.get_feature_names_out())} features, {time.time()-t0:.0f}s)")

        model_params = {
            "max_iter": 1000,
            "C": 1.0,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": RANDOM_SEED,
            "verbose": 1,
        }
        mlflow.log_params({"model_type": "LogisticRegression", **model_params})

        _progress("Training Logistic Regression (lbfgs, balanced)...")
        t0 = time.time()
        clf = LogisticRegression(**model_params)
        clf.fit(X_train, y_train)
        _progress(f"LR training done ({time.time()-t0:.0f}s)")

        pipeline = Pipeline([("tfidf", tfidf), ("clf", clf)])

        _progress("Computing validation metrics...")
        _log_metrics(pipeline, texts_val, y_val, "val")
        mlflow.sklearn.log_model(pipeline, "model", pip_requirements=[])

        _progress("LR training complete")
        return pipeline, run.info.run_id


def train_random_forest(texts_train: list[str], y_train: list[int],
                        texts_val: list[str], y_val: list[int],
                        experiment_name: str = "baseline_rf") -> tuple:
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run() as run:
        _progress(f"Building TF-IDF vectorizer on {len(texts_train)} texts...")
        t0 = time.time()
        tfidf = build_tfidf_vectorizer()
        X_train = tfidf.fit_transform(texts_train)
        _progress(f"TF-IDF done ({len(tfidf.get_feature_names_out())} features, {time.time()-t0:.0f}s)")

        model_params = {
            "n_estimators": 200,
            "max_depth": 50,
            "class_weight": "balanced",
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
            "verbose": 1,
        }
        mlflow.log_params({"model_type": "RandomForest", **model_params})

        _progress("Training Random Forest (200 trees, balanced)...")
        t0 = time.time()
        clf = RandomForestClassifier(**model_params)
        clf.fit(X_train, y_train)
        _progress(f"RF training done ({time.time()-t0:.0f}s)")

        pipeline = Pipeline([("tfidf", tfidf), ("clf", clf)])

        _progress("Computing validation metrics...")
        _log_metrics(pipeline, texts_val, y_val, "val")
        mlflow.sklearn.log_model(pipeline, "model", pip_requirements=[])

        _progress("RF training complete")
        return pipeline, run.info.run_id


def _log_metrics(pipeline, texts_val: list[str], y_val: list[int], prefix: str) -> None:
    y_prob = pipeline.predict_proba(texts_val)[:, 1]
    mlflow.log_metrics(threshold_metrics(y_prob, np.array(y_val), f"{prefix}_"))
    mlflow.log_metric(f"{prefix}_accuracy", pipeline.score(texts_val, y_val))


def train_logistic_regression_from_features(X_train, y_train: list[int], X_val, y_val: list[int],
                                            experiment_name: str = "baseline_lr") -> tuple:
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run() as run:
        model_params = {
            "max_iter": 1000,
            "C": 1.0,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": RANDOM_SEED,
            "verbose": 0,
        }
        mlflow.log_params({"model_type": "LogisticRegression", **model_params})

        _progress("Training Logistic Regression on pre-computed features...")
        t0 = time.time()
        clf = LogisticRegression(**model_params)
        clf.fit(X_train, y_train)
        _progress(f"LR training done ({time.time()-t0:.0f}s)")

        mlflow.log_metrics({"train_samples": X_train.shape[0], "train_features": X_train.shape[1]})
        _progress("Computing validation metrics...")
        y_prob = clf.predict_proba(X_val)[:, 1]
        _log_metrics_raw(y_prob, y_val, "val")
        mlflow.sklearn.log_model(clf, "model", pip_requirements=[])

        _progress("LR training complete")
        return clf, run.info.run_id


def train_random_forest_from_features(X_train, y_train: list[int], X_val, y_val: list[int],
                                      experiment_name: str = "baseline_rf") -> tuple:
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run() as run:
        model_params = {
            "n_estimators": 200,
            "max_depth": 50,
            "class_weight": "balanced",
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
            "verbose": 0,
        }
        mlflow.log_params({"model_type": "RandomForest", **model_params})

        _progress("Training Random Forest on pre-computed features...")
        t0 = time.time()
        clf = RandomForestClassifier(**model_params)
        clf.fit(X_train, y_train)
        _progress(f"RF training done ({time.time()-t0:.0f}s)")

        mlflow.log_metrics({"train_samples": X_train.shape[0], "train_features": X_train.shape[1]})
        _progress("Computing validation metrics...")
        y_prob = clf.predict_proba(X_val)[:, 1]
        _log_metrics_raw(y_prob, y_val, "val")
        mlflow.sklearn.log_model(clf, "model", pip_requirements=[])

        _progress("RF training complete")
        return clf, run.info.run_id


def _log_metrics_raw(y_prob: np.ndarray, y_val: list[int], prefix: str) -> None:
    mlflow.log_metrics(threshold_metrics(y_prob, np.array(y_val), f"{prefix}_"))


def train_baseline_pipeline(texts_train: list[str], labels_train: list[int],
                            texts_val: list[str], labels_val: list[int],
                            models: list[str] | None = None) -> dict[str, tuple]:
    if models is None:
        models = ["lr", "rf"]

    results: dict[str, tuple] = {}

    tfidf = None
    X_train = None
    X_val = None

    needs_features = any(m in models for m in ("lr", "rf"))
    if needs_features and len(models) > 1:
        _progress("Fitting shared TF-IDF for LR + RF...")
        t0 = time.time()
        tfidf = build_tfidf_vectorizer()
        X_train = tfidf.fit_transform(texts_train)
        X_val = tfidf.transform(texts_val)
        _progress(f"Shared TF-IDF done ({len(tfidf.get_feature_names_out())} features, {time.time()-t0:.0f}s)")

    if "lr" in models:
        if tfidf is not None and X_train is not None:
            logger.info("Training Logistic Regression on shared features...")
            lr_clf, lr_run_id = train_logistic_regression_from_features(
                X_train, labels_train, X_val, labels_val
            )
            from sklearn.pipeline import Pipeline
            lr_pipeline = Pipeline([("tfidf", tfidf), ("clf", lr_clf)])
            results["lr"] = (lr_pipeline, lr_run_id)
        else:
            logger.info("Training Logistic Regression pipeline...")
            results["lr"] = train_logistic_regression(
                texts_train, labels_train, texts_val, labels_val
            )

    if "rf" in models:
        if tfidf is not None and X_train is not None:
            logger.info("Training Random Forest on shared features...")
            rf_clf, rf_run_id = train_random_forest_from_features(
                X_train, labels_train, X_val, labels_val
            )
            from sklearn.pipeline import Pipeline
            rf_pipeline = Pipeline([("tfidf", tfidf), ("clf", rf_clf)])
            results["rf"] = (rf_pipeline, rf_run_id)
        else:
            logger.info("Training Random Forest pipeline...")
            results["rf"] = train_random_forest(
                texts_train, labels_train, texts_val, labels_val
            )

    logger.info("Baseline training complete")
    return results
