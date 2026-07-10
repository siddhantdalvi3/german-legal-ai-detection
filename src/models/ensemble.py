import logging

import mlflow
import numpy as np
from sklearn.pipeline import Pipeline

from src.config import MODELS_DIR, BERT_MODEL, AVAILABLE_TRANSFORMER_MODELS
from src.utils.metrics import binary_metrics, threshold_metrics

HF_NAME_TO_KEY = {v: k for k, v in AVAILABLE_TRANSFORMER_MODELS.items()}

logger = logging.getLogger(__name__)

LR_THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
GBERT_THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]


def _load_gbert():
    from peft import PeftModel
    from transformers import BertConfig, BertForSequenceClassification, AutoTokenizer

    from src.config import get_device

    key = HF_NAME_TO_KEY.get(BERT_MODEL, "gbert")
    model_dir = MODELS_DIR / f"{key}_lora"
    if not model_dir.exists():
        raise FileNotFoundError(f"No saved GBERT model at {model_dir}")
    config = BertConfig.from_pretrained(BERT_MODEL, num_labels=2)
    base = BertForSequenceClassification.from_pretrained(BERT_MODEL, config=config)
    model = PeftModel.from_pretrained(base, str(model_dir))
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    device = get_device()
    model.to(device)
    model.eval()
    logger.info(f"Loaded GBERT from {model_dir} on {device}")
    return model, tokenizer


def _gbert_predict(texts, model, tokenizer):
    import torch

    from src.config import BERT_MAX_LENGTH

    device = next(model.parameters()).device
    y_prob = []
    batch_size = 32
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=BERT_MAX_LENGTH,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)
            y_prob.extend(probs[:, 1].cpu().tolist())
    return np.array(y_prob)


def _ensemble_predict(lr_prob, gbert_prob, lr_thresh, gbert_thresh):
    y_pred = np.zeros(len(lr_prob), dtype=int)
    lr_pos = lr_prob >= lr_thresh
    y_pred[lr_pos] = 1
    remaining = ~lr_pos
    y_pred[remaining & (gbert_prob >= gbert_thresh)] = 1
    return y_pred


def _grid_search_thresholds(lr_prob, gbert_prob, y_true):
    best_f1 = -1.0
    best_pair = (0.9, 0.9)
    best_metrics = None
    for lr_t in LR_THRESHOLDS:
        for gbert_t in GBERT_THRESHOLDS:
            y_pred = _ensemble_predict(lr_prob, gbert_prob, lr_t, gbert_t)
            m = binary_metrics(y_true, y_pred)
            if m["f1"] > best_f1:
                best_f1 = m["f1"]
                best_pair = (lr_t, gbert_t)
                best_metrics = m
    logger.info(
        f"Best ensemble thresholds: LR≥{best_pair[0]}, GBERT≥{best_pair[1]} "
        f"(F1={best_metrics['f1']:.4f}, recall={best_metrics['recall']:.4f}, "
        f"FPR={best_metrics['fpr']:.4f})"
    )
    return best_pair, best_metrics


def evaluate_lr_gbert_ensemble(texts_train, labels_train, texts_val, labels_val,
                                texts_test, labels_test):
    mlflow.set_experiment("ensemble_lr_gbert")

    logger.info("=" * 50)
    logger.info("LR + GBERT Ensemble")
    logger.info("=" * 50)

    logger.info("Training LR...")
    from src.models.baseline import train_logistic_regression
    lr_pipeline, _ = train_logistic_regression(
        texts_train, labels_train, texts_val, labels_val,
        experiment_name="ensemble_lr_gbert",
    )
    mlflow.end_run()
    lr_prob_val = lr_pipeline.predict_proba(texts_val)[:, 1]
    lr_prob_test = lr_pipeline.predict_proba(texts_test)[:, 1]

    logger.info("Loading GBERT...")
    model, tokenizer = _load_gbert()
    gbert_prob_val = _gbert_predict(texts_val, model, tokenizer)
    gbert_prob_test = _gbert_predict(texts_test, model, tokenizer)

    logger.info("Finding optimal thresholds on validation set...")
    best_pair, cal_metrics = _grid_search_thresholds(
        lr_prob_val, gbert_prob_val, np.array(labels_val)
    )

    with mlflow.start_run() as run:
        logger.info(f"Evaluating ensemble on test set (LR≥{best_pair[0]}, GBERT≥{best_pair[1]})...")
        y_pred_test = _ensemble_predict(
            lr_prob_test, gbert_prob_test, best_pair[0], best_pair[1]
        )
        y_true_test = np.array(labels_test)
        test_metrics = binary_metrics(y_true_test, y_pred_test)
        test_metrics["lr_threshold"] = best_pair[0]
        test_metrics["gbert_threshold"] = best_pair[1]

        lr_only_metrics = threshold_metrics(lr_prob_test, y_true_test, prefix="lr_only_")
        gbert_only_metrics = threshold_metrics(
            gbert_prob_test, y_true_test, prefix="gbert_only_"
        )

        logger.info("\nComparison:")
        logger.info(f"  {'':20s} {'Precision':>10s} {'Recall':>10s} {'FPR':>8s} {'F1':>8s}")
        logger.info(f"  {'LR only (0.9)':20s} "
                    f"{lr_only_metrics.get('lr_only_precision_at_0.9', 0):10.4f} "
                    f"{lr_only_metrics.get('lr_only_recall_at_0.9', 0):10.4f} "
                    f"{lr_only_metrics.get('lr_only_fpr_at_0.9', 0):8.4f} "
                    f"{lr_only_metrics.get('lr_only_f1_at_0.9', 0):8.4f}")
        logger.info(f"  {'GBERT only (0.9)':20s} "
                    f"{gbert_only_metrics.get('gbert_only_precision_at_0.9', 0):10.4f} "
                    f"{gbert_only_metrics.get('gbert_only_recall_at_0.9', 0):10.4f} "
                    f"{gbert_only_metrics.get('gbert_only_fpr_at_0.9', 0):8.4f} "
                    f"{gbert_only_metrics.get('gbert_only_f1_at_0.9', 0):8.4f}")
        logger.info(f"  {'Ensemble':20s} "
                    f"{test_metrics['precision']:10.4f} "
                    f"{test_metrics['recall']:10.4f} "
                    f"{test_metrics['fpr']:8.4f} "
                    f"{test_metrics['f1']:8.4f}")

        mlflow.log_params({
            "lr_threshold": best_pair[0],
            "gbert_threshold": best_pair[1],
            "ensemble_type": "lr_gate_then_gbert",
        })
        mlflow.log_metrics({
            **{f"ensemble_{k}": v for k, v in test_metrics.items()},
            **{f"cal_{k}": v for k, v in cal_metrics.items()},
            **lr_only_metrics,
            **gbert_only_metrics,
        })

        logger.info("Ensemble evaluation complete.")
        return test_metrics
