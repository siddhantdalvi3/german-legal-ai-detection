import json
import logging
import time
from collections import defaultdict

import mlflow
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve

from config import CLASSIFIER_THRESHOLDS

logger = logging.getLogger(__name__)

MAX_FPR = 0.01


def load_jsonl(path):
    from pathlib import Path
    from tqdm import tqdm
    import json as _json
    import os
    size = os.path.getsize(path)
    texts, labels = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        pbar = tqdm(desc=f"Loading {Path(path).name}", total=size, unit="B", unit_scale=True)
        for line in f:
            data = _json.loads(line)
            texts.append(data["text"])
            labels.append(data["label"])
            pbar.update(len(line.encode("utf-8")))
        pbar.close()
    return texts, labels


def load_jsonl_records(path):
    from tqdm import tqdm
    import json as _json
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    records = []
    for line in tqdm(lines, desc=f"Loading {path.name}", unit="rec"):
        records.append(_json.loads(line))
    return records


def calibrate_threshold(y_prob, y_true, max_fpr=MAX_FPR):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    valid = np.where(fpr <= max_fpr)[0]
    if len(valid) == 0:
        return CLASSIFIER_THRESHOLDS[0]
    return float(thresholds[valid[-1]])


def _prob_from_oneclass(pipeline, texts):
    y_pred_raw = pipeline.predict(texts)
    y_scores_raw = pipeline.decision_function(texts)
    y_prob = 1 - (y_scores_raw - y_scores_raw.min()) / (y_scores_raw.max() - y_scores_raw.min() + 1e-10)
    y_pred = np.where(y_pred_raw == 1, 0, 1)
    return y_prob, y_pred


def evaluate_oneclass(pipeline, texts, labels, texts_cal=None, labels_cal=None,
                      experiment_name: str = "", run_id: str = None):
    mlflow.set_experiment(experiment_name)
    cal_suffix = "_cal" if experiment_name else ""

    y_prob, y_pred = _prob_from_oneclass(pipeline, texts)
    results = _compute_metrics(y_prob, labels, prefix="test")

    if texts_cal is not None and labels_cal is not None:
        y_prob_cal, _ = _prob_from_oneclass(pipeline, texts_cal)
        cal_thresh = calibrate_threshold(y_prob_cal, labels_cal)
        y_pred_cal = (y_prob >= cal_thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(labels, y_pred_cal, labels=[0, 1]).ravel()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        cal_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        results[f"test_calibrated_threshold"] = cal_thresh
        results[f"test_calibrated_precision"] = prec
        results[f"test_calibrated_recall"] = rec
        results[f"test_calibrated_fpr"] = cal_fpr
        mlflow.log_metrics({
            f"test_calibrated_threshold": cal_thresh,
            f"test_calibrated_precision": prec,
            f"test_calibrated_recall": rec,
            f"test_calibrated_fpr": cal_fpr,
        })

    logger.info(f"\nOne-Class {experiment_name} — Test Results:")
    _print_results(results)

    cm = confusion_matrix(labels, y_pred, labels=[0, 1]).ravel()
    if len(cm) == 4:
        tn, fp, fn, tp = cm
    else:
        tn = fp = fn = tp = 0
    logger.info(f"  Default-threshold Precision (AI): {tp/(tp+fp):.4f}" if (tp+fp) > 0 else "  Default-threshold Precision: N/A")
    logger.info(f"  Default-threshold FPR:            {fp/(fp+tn):.4f}" if (fp+tn) > 0 else "  Default-threshold FPR: N/A")

    mlflow.end_run()
    with mlflow.start_run(run_id=run_id) if run_id else mlflow.start_run():
        mlflow.log_metrics({f"test_{k}": v for k, v in results.items()})

    return results


def evaluate_baseline(pipeline, texts, labels, texts_cal=None, labels_cal=None,
                      experiment_name: str = "", run_id: str = None):
    mlflow.set_experiment(experiment_name)

    y_prob = pipeline.predict_proba(texts)[:, 1]
    results = _compute_metrics(y_prob, labels, prefix="test")

    if texts_cal is not None and labels_cal is not None:
        y_prob_cal = pipeline.predict_proba(texts_cal)[:, 1]
        cal_thresh = calibrate_threshold(y_prob_cal, labels_cal)
        y_pred_cal = (y_prob >= cal_thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(labels, y_pred_cal, labels=[0, 1]).ravel()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        cal_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        results[f"test_calibrated_threshold"] = cal_thresh
        results[f"test_calibrated_precision"] = prec
        results[f"test_calibrated_recall"] = rec
        results[f"test_calibrated_fpr"] = cal_fpr
        mlflow.log_metrics({
            f"test_calibrated_threshold": cal_thresh,
            f"test_calibrated_precision": prec,
            f"test_calibrated_recall": rec,
            f"test_calibrated_fpr": cal_fpr,
        })

    logger.info(f"\nBaseline {experiment_name} — Test Results:")
    _print_results(results)

    mlflow.end_run()
    with mlflow.start_run(run_id=run_id) if run_id else mlflow.start_run():
        mlflow.log_metrics({f"test_{k}": v for k, v in results.items()})
        report = classification_report(
            labels, (y_prob >= 0.5).astype(int),
            target_names=["Human", "AI"],
            output_dict=True,
        )
        mlflow.log_dict(report, "classification_report.json")

    return results


def _compute_metrics(y_prob, y_true, prefix: str = ""):
    metrics = {}
    if len(set(y_true)) > 1:
        metrics[f"{prefix}_auroc"] = float(roc_auc_score(y_true, y_prob))

    for threshold in CLASSIFIER_THRESHOLDS:
        y_pred = (y_prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        metrics.update({
            f"{prefix}_precision_at_{threshold}": precision,
            f"{prefix}_recall_at_{threshold}": recall,
            f"{prefix}_f1_at_{threshold}": f1,
            f"{prefix}_fpr_at_{threshold}": fpr,
        })
    return metrics


def _print_results(metrics):
    for k, v in metrics.items():
        logger.info(f"  {k}: {v:.4f}")


def _progress(msg: str):
    logger.info(f"[{time.strftime('%H:%M:%S')}] {msg}")


AI_SOURCE_FAMILIES = {
    "gemma": ["ai_gemma3_12b", "ai_gemma4"],
    "mistral": ["ai_mistral"],
    "phi": ["ai_phi4"],
    "qwen": ["ai_qwen2.5", "ai_qwen2.5-7b", "ai_qwen2.5_7b"],
}

AI_SOURCE_TO_FAMILY = {}
for family, sources in AI_SOURCE_FAMILIES.items():
    for s in sources:
        AI_SOURCE_TO_FAMILY[s] = family


def cross_validate_baselines(train_records, test_records,
                             calibrate: bool = True,
                             holdout_mode: str = "family",
                             models: Optional[list[str]] = None):
    from scripts.models.baseline import (
        train_logistic_regression_from_features,
        train_random_forest_from_features,
    )

    if models is None:
        models = ["lr"]

    human_train = [r for r in train_records if r["label"] == 0]
    human_test = [r for r in test_records if r["label"] == 0]
    ai_train = [r for r in train_records if r["label"] == 1]
    ai_test = [r for r in test_records if r["label"] == 1]

    if holdout_mode == "family":
        groups = {f: [] for f in AI_SOURCE_FAMILIES}
        for r in ai_train + ai_test:
            fam = AI_SOURCE_TO_FAMILY.get(r["source"], "other")
            if fam in groups:
                groups[fam].append(r)
        group_names = sorted(groups.keys())
    else:
        group_names = sorted(set(r["source"] for r in ai_train + ai_test))

    if len(group_names) < 2:
        logger.info(f"Only {len(group_names)} group(s) found, skipping cross-validation")
        return {}

    logger.info(f"Cross-validating across {len(group_names)} held-out groups: {group_names}")

    from scripts.models.features import build_tfidf_vectorizer
    _progress("Fitting TF-IDF on full dataset...")
    all_texts = [r["text"] for r in human_train + ai_train + human_test + ai_test]
    tfidf_global = build_tfidf_vectorizer()
    tfidf_global.fit(all_texts)
    _progress(f"Global TF-IDF done ({len(tfidf_global.get_feature_names_out())} features)")

    results = {}

    for held_out in group_names:
        logger.info("=" * 60)
        logger.info(f"Hold-out: {held_out}")
        logger.info("=" * 60)

        if holdout_mode == "family":
            held_out_sources = AI_SOURCE_FAMILIES[held_out]
        else:
            held_out_sources = [held_out]

        train_texts = [r["text"] for r in human_train]
        train_labels = [0] * len(human_train)
        for r in ai_train:
            if r["source"] not in held_out_sources:
                train_texts.append(r["text"])
                train_labels.append(1)

        split = int(len(train_texts) * 0.9)
        tt, tl = train_texts[:split], train_labels[:split]
        tv, vl = train_texts[split:], train_labels[split:]

        test_texts = [r["text"] for r in human_test]
        test_labels = [0] * len(human_test)
        for r in ai_test:
            if r["source"] in held_out_sources:
                test_texts.append(r["text"])
                test_labels.append(1)

        ai_count = test_labels.count(1)
        human_count = test_labels.count(0)
        logger.info(f"  Test set: {human_count} human + {ai_count} AI ({held_out})")

        if ai_count == 0:
            logger.warning(f"  No AI test samples for {held_out}, skipping")
            continue

        _progress(f"Transforming {len(tt)} train texts with global TF-IDF...")
        import scipy.sparse as sp
        chunk_size = 250000
        chunks = [tt[i:i+chunk_size] for i in range(0, len(tt), chunk_size)]
        parts = []
        for i, chunk in enumerate(chunks):
            parts.append(tfidf_global.transform(chunk))
            _progress(f"  Transform chunk {i+1}/{len(chunks)} ({len(chunks)-i-1} remaining)")
        X_train = sp.vstack(parts) if len(parts) > 1 else parts[0]
        _progress(f"Transforming {len(tv)} val texts...")
        X_val = tfidf_global.transform(tv)
        _progress(f"Transforming {len(test_texts)} test texts...")
        X_test = tfidf_global.transform(test_texts)
        _progress("Transform complete")

        lr_results = None
        if "lr" in models:
            _progress(f"Training LR for holdout {held_out}...")
            lr_model, lr_id = train_logistic_regression_from_features(
                X_train, tl, X_val, vl,
                experiment_name=f"cv_lr_holdout_{held_out}")
            y_prob = lr_model.predict_proba(X_test)[:, 1]
            lr_results = _compute_metrics(y_prob, test_labels, prefix="test")
            if calibrate:
                cal_y_prob = lr_model.predict_proba(X_val)[:, 1]
                cal_thresh = calibrate_threshold(cal_y_prob, vl)
                y_pred_cal = (y_prob >= cal_thresh).astype(int)
                tn, fp, fn, tp = confusion_matrix(test_labels, y_pred_cal, labels=[0, 1]).ravel()
                prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                cal_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
                lr_results.update({
                    "test_calibrated_threshold": cal_thresh,
                    "test_calibrated_precision": prec,
                    "test_calibrated_recall": rec,
                    "test_calibrated_fpr": cal_fpr,
                })
            _print_results(lr_results)
            mlflow.end_run()
            with mlflow.start_run(run_id=lr_id):
                mlflow.log_metrics({f"test_{k}": v for k, v in lr_results.items()})
            lr_results["test_ai_count"] = ai_count
            lr_results["test_human_count"] = human_count

        rf_results = None
        if "rf" in models:
            _progress(f"Training RF for holdout {held_out}...")
            rf_model, rf_id = train_random_forest_from_features(
                X_train, tl, X_val, vl,
                experiment_name=f"cv_rf_holdout_{held_out}")
            y_prob = rf_model.predict_proba(X_test)[:, 1]
            rf_results = _compute_metrics(y_prob, test_labels, prefix="test")
            if calibrate:
                cal_y_prob = rf_model.predict_proba(X_val)[:, 1]
                cal_thresh = calibrate_threshold(cal_y_prob, vl)
                y_pred_cal = (y_prob >= cal_thresh).astype(int)
                tn, fp, fn, tp = confusion_matrix(test_labels, y_pred_cal, labels=[0, 1]).ravel()
                prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                cal_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
                rf_results.update({
                    "test_calibrated_threshold": cal_thresh,
                    "test_calibrated_precision": prec,
                    "test_calibrated_recall": rec,
                    "test_calibrated_fpr": cal_fpr,
                })
            _print_results(rf_results)
            mlflow.end_run()
            with mlflow.start_run(run_id=rf_id):
                mlflow.log_metrics({f"test_{k}": v for k, v in rf_results.items()})
            rf_results["test_ai_count"] = ai_count
            rf_results["test_human_count"] = human_count

        results[held_out] = {"lr": lr_results, "rf": rf_results}

    logger.info("=" * 60)
    logger.info(f"Cross-validation summary ({holdout_mode}-level holdout):")
    logger.info(f"{'Held-out':20s} {'AI test':>8s} {'LR AUROC':>10s} {'LR Recall':>10s} {'LR FPR':>8s} {'RF AUROC':>10s}")
    logger.info("-" * 66)
    for held_out in sorted(results.keys()):
        res = results[held_out]
        ai_cnt = (res.get("lr") or res.get("rf", {})).get("test_ai_count", 0)
        lr_auroc = res["lr"].get("test_auroc", 0) if res.get("lr") else None
        lr_recall = res["lr"].get("test_recall_at_0.9", 0) if res.get("lr") else None
        lr_fpr = res["lr"].get("test_fpr_at_0.9", 0) if res.get("lr") else None
        rf_auroc = res["rf"].get("test_auroc", 0) if res.get("rf") else None
        lr_str = f"{lr_auroc:.4f}" if lr_auroc is not None else "N/A"
        lr_rec_str = f"{lr_recall:.4f}" if lr_recall is not None else "N/A"
        lr_fpr_str = f"{lr_fpr:.4f}" if lr_fpr is not None else "N/A"
        rf_str = f"{rf_auroc:.4f}" if rf_auroc is not None else "N/A"
        logger.info(f"{held_out:20s} {ai_cnt:>8d} {lr_str:>10s} {lr_rec_str:>10s} {lr_fpr_str:>8s} {rf_str:>10s}")

    return results
