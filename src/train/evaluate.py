import logging
import time


import mlflow
import numpy as np
from sklearn.metrics import classification_report

from src.utils.metrics import threshold_metrics, calibrated_metrics

logger = logging.getLogger(__name__)

MAX_FPR = 0.01


def load_jsonl(path) -> tuple[list[str], list[int]]:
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


def load_jsonl_records(path) -> list[dict]:
    from tqdm import tqdm
    import json as _json
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    records = []
    for line in tqdm(lines, desc=f"Loading {path.name}", unit="rec"):
        records.append(_json.loads(line))
    return records


def evaluate_baseline(pipeline, texts, labels, texts_cal=None, labels_cal=None,
                      experiment_name: str = "", run_id: str = None) -> dict:
    mlflow.set_experiment(experiment_name)

    y_prob = pipeline.predict_proba(texts)[:, 1]
    results = threshold_metrics(y_prob, np.array(labels), prefix="test_")

    if texts_cal is not None and labels_cal is not None:
        y_prob_cal = pipeline.predict_proba(texts_cal)[:, 1]
        cal_results = calibrated_metrics(y_prob, np.array(labels), y_prob_cal, np.array(labels_cal), MAX_FPR)
        results.update(cal_results)

    logger.info(f"\nBaseline {experiment_name} — Test Results:")
    _print_results(results)

    mlflow.end_run()
    with mlflow.start_run(run_id=run_id) if run_id else mlflow.start_run():
        mlflow.log_metrics(results)
        report = classification_report(
            labels, (y_prob >= 0.5).astype(int),
            target_names=["Human", "AI"],
            output_dict=True,
        )
        mlflow.log_dict(report, "classification_report.json")

    return results


def evaluate_oneclass(pipeline, texts, labels, texts_cal=None, labels_cal=None,
                      experiment_name: str = "", run_id: str = None) -> dict:
    mlflow.set_experiment(experiment_name)

    y_prob, y_pred = _prob_from_oneclass(pipeline, texts)
    results = threshold_metrics(y_prob, np.array(labels), prefix="test_")
    results.update(_binary_at_default(y_pred, labels))

    if texts_cal is not None and labels_cal is not None:
        y_prob_cal, _ = _prob_from_oneclass(pipeline, texts_cal)
        cal_results = calibrated_metrics(y_prob, np.array(labels), y_prob_cal, np.array(labels_cal), MAX_FPR)
        results.update(cal_results)

    logger.info(f"\nOne-Class {experiment_name} — Test Results:")
    _print_results(results)

    mlflow.end_run()
    with mlflow.start_run(run_id=run_id) if run_id else mlflow.start_run():
        mlflow.log_metrics(results)

    return results


def _prob_from_oneclass(pipeline, texts) -> tuple[np.ndarray, np.ndarray]:
    y_pred_raw = pipeline.predict(texts)
    y_scores_raw = pipeline.decision_function(texts)
    y_prob = 1 - (y_scores_raw - y_scores_raw.min()) / (y_scores_raw.max() - y_scores_raw.min() + 1e-10)
    y_pred = np.where(y_pred_raw == 1, 0, 1)
    return y_prob, y_pred


def _binary_at_default(y_pred, y_true) -> dict:
    from src.utils.metrics import binary_metrics
    return binary_metrics(np.array(y_true), y_pred)


def evaluate_transformer(model, tokenizer, texts, labels,
                         experiment_name: str = "transformer",
                         run_id: str | None = None) -> dict:
    import torch
    from src.config import BERT_MAX_LENGTH

    mlflow.set_experiment(experiment_name)

    device = next(model.parameters()).device
    y_prob_list = []
    batch_size = 32
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        inputs = tokenizer(
            batch, return_tensors="pt", padding=True,
            truncation=True, max_length=BERT_MAX_LENGTH,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)
            y_prob_list.extend(probs[:, 1].cpu().tolist())

    y_prob = np.array(y_prob_list)
    results = threshold_metrics(y_prob, np.array(labels), prefix="test_")

    logger.info(f"\nTransformer {experiment_name} — Test Results:")
    _print_results(results)

    mlflow.end_run()
    with mlflow.start_run(run_id=run_id) if run_id else mlflow.start_run():
        mlflow.log_metrics(results)

    return results


def _print_results(metrics: dict) -> None:
    for k, v in metrics.items():
        logger.info(f"  {k}: {v:.4f}")


def _progress(msg: str) -> None:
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


def _setup_cv_groups(train_records, test_records, holdout_mode: str = "family") -> tuple:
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

    return human_train, human_test, ai_train, ai_test, group_names


def _prepare_holdout_data(held_out: str, human_train, human_test, ai_train, ai_test,
                          holdout_mode: str = "family"):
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

    return tt, tl, tv, vl, test_texts, test_labels, held_out_sources


def _transform_texts(texts, tfidf_vectorizer):
    import scipy.sparse as sp
    chunk_size = 250000
    chunks = [texts[i:i+chunk_size] for i in range(0, len(texts), chunk_size)]
    parts = []
    for i, chunk in enumerate(chunks):
        parts.append(tfidf_vectorizer.transform(chunk))
        _progress(f"  Transform chunk {i+1}/{len(chunks)} ({len(chunks)-i-1} remaining)")
    return sp.vstack(parts) if len(parts) > 1 else parts[0]


def _run_cv_model(model_fn, model_name: str, X_train, y_train, X_val, y_val,
                  X_test, y_test, held_out: str, calibrate: bool, max_fpr: float) -> dict | None:
    _progress(f"Training {model_name} for holdout {held_out}...")
    model, run_id = model_fn(X_train, y_train, X_val, y_val,
                             experiment_name=f"cv_{model_name}_holdout_{held_out}")
    y_prob = model.predict_proba(X_test)[:, 1]
    results = threshold_metrics(y_prob, np.array(y_test), prefix="test_")
    if calibrate:
        cal_y_prob = model.predict_proba(X_val)[:, 1]
        cal_results = calibrated_metrics(y_prob, np.array(y_test), cal_y_prob, np.array(y_val), max_fpr)
        results.update(cal_results)
    _print_results(results)
    mlflow.end_run()
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(results)
    results["test_ai_count"] = int(np.array(y_test).sum())
    results["test_human_count"] = len(y_test) - int(np.array(y_test).sum())
    return results


def _log_cv_summary(results: dict, holdout_mode: str) -> None:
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
        logger.info(f"{held_out:20s} {ai_cnt:>8d} "
                    f"{f'{lr_auroc:.4f}' if lr_auroc is not None else 'N/A':>10s} "
                    f"{f'{lr_recall:.4f}' if lr_recall is not None else 'N/A':>10s} "
                    f"{f'{lr_fpr:.4f}' if lr_fpr is not None else 'N/A':>8s} "
                    f"{f'{rf_auroc:.4f}' if rf_auroc is not None else 'N/A':>10s}")


def cross_validate_baselines(train_records, test_records,
                             calibrate: bool = True,
                             holdout_mode: str = "family",
                             models: list[str] | None = None) -> dict:
    from src.models.baseline import (
        train_logistic_regression_from_features,
        train_random_forest_from_features,
    )

    if models is None:
        models = ["lr"]

    human_train, human_test, ai_train, ai_test, group_names = _setup_cv_groups(
        train_records, test_records, holdout_mode
    )

    if len(group_names) < 2:
        logger.info(f"Only {len(group_names)} group(s) found, skipping cross-validation")
        return {}

    logger.info(f"Cross-validating across {len(group_names)} held-out groups: {group_names}")

    from src.models.features import build_tfidf_vectorizer
    _progress("Fitting TF-IDF on full dataset...")
    all_texts = [r["text"] for r in human_train + ai_train + human_test + ai_test]
    tfidf_global = build_tfidf_vectorizer()
    tfidf_global.fit(all_texts)
    _progress(f"Global TF-IDF done ({len(tfidf_global.get_feature_names_out())} features)")

    results = {}
    model_fns = {"lr": train_logistic_regression_from_features,
                 "rf": train_random_forest_from_features}

    for held_out in group_names:
        logger.info("=" * 60)
        logger.info(f"Hold-out: {held_out}")
        logger.info("=" * 60)

        tt, tl, tv, vl, test_texts, test_labels, _ = _prepare_holdout_data(
            held_out, human_train, human_test, ai_train, ai_test, holdout_mode
        )

        ai_count = test_labels.count(1)
        if ai_count == 0:
            logger.warning(f"  No AI test samples for {held_out}, skipping")
            continue

        logger.info(f"  Test set: {test_labels.count(0)} human + {ai_count} AI ({held_out})")

        X_train = _transform_texts(tt, tfidf_global)
        X_val = _transform_texts(tv, tfidf_global)
        X_test = _transform_texts(test_texts, tfidf_global)

        holdout_results = {}
        for model_name in models:
            if model_name not in model_fns:
                continue
            result = _run_cv_model(
                model_fns[model_name], model_name,
                X_train, tl, X_val, vl, X_test, test_labels,
                held_out, calibrate, MAX_FPR,
            )
            if result is not None:
                holdout_results[model_name] = result

        results[held_out] = holdout_results

    _log_cv_summary(results, holdout_mode)
    return results
