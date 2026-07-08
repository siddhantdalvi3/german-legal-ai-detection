import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from src.config import CLASSIFIER_THRESHOLDS


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tn, fp, fn, tp = cm if len(cm) == 4 else (0, 0, 0, 0)
    return {
        "precision": tp / (tp + fp) if (tp + fp) > 0 else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "f1": (2 * tp / (2 * tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0,
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "fpr": fp / (fp + tn) if (fp + tn) > 0 else 0.0,
        "accuracy": (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0,
    }


def threshold_metrics(y_prob: np.ndarray, y_true: np.ndarray, prefix: str = "") -> dict[str, float]:
    metrics: dict[str, float] = {}
    if len(set(y_true)) > 1:
        metrics[f"{prefix}auroc"] = float(roc_auc_score(y_true, y_prob))
    for threshold in CLASSIFIER_THRESHOLDS:
        y_pred = (y_prob >= threshold).astype(int)
        bm = binary_metrics(y_true, y_pred)
        for k, v in bm.items():
            metrics[f"{prefix}{k}_at_{threshold}"] = v
    return metrics


def calibrate_threshold(y_prob_cal: np.ndarray, y_true_cal: np.ndarray, max_fpr: float = 0.01) -> float:
    fpr, tpr, thresholds = roc_curve(y_true_cal, y_prob_cal)
    valid = np.where(fpr <= max_fpr)[0]
    if len(valid) == 0:
        return float(CLASSIFIER_THRESHOLDS[0])
    return float(thresholds[valid[-1]])


def calibrated_metrics(y_prob_test: np.ndarray, y_test: np.ndarray,
                       y_prob_cal: np.ndarray, y_cal: np.ndarray,
                       max_fpr: float = 0.01, prefix: str = "test_") -> dict[str, float]:
    cal_thresh = calibrate_threshold(y_prob_cal, y_cal, max_fpr)
    y_pred_cal = (y_prob_test >= cal_thresh).astype(int)
    bm = binary_metrics(y_test, y_pred_cal)
    return {
        f"{prefix}calibrated_threshold": cal_thresh,
        f"{prefix}calibrated_precision": bm["precision"],
        f"{prefix}calibrated_recall": bm["recall"],
        f"{prefix}calibrated_fpr": bm["fpr"],
    }
