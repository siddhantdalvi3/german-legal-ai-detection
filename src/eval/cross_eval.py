import logging
import json
import sys
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import PROCESSED_DIR
from src.utils.metrics import threshold_metrics, calibrated_metrics

logger = logging.getLogger(__name__)

ADAPTER_PATHS = {
    "GBERT": "mlruns/1/bd82a8e015154ddebb9f753041483a27/artifacts/gbert-base_lora_model",
    "XLM-RoBERTa": "mlruns/2/051641d78c9d4db0ab2a5f37c89e161e/artifacts/xlm-roberta-base_lora_model",
    "German BERT": "mlruns/3/e746b8650ac54f8e9d3627ec4d69e270/artifacts/bert-base-german-cased_lora_model",
}

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

def get_base_model_name(adapter_path: Path) -> str:
    import json
    with open(adapter_path / "adapter_config.json") as f:
        cfg = json.load(f)
    return cfg["base_model_name_or_path"]


def load_transformer(name: str, adapter_path: Path):
    base_model_name = get_base_model_name(adapter_path)
    logger.info(f"Loading {name} from {base_model_name} + adapter {adapter_path}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    except Exception:
        try:
            tokenizer = AutoTokenizer.from_pretrained(base_model_name, use_fast=False)
        except Exception:
            from transformers import BertTokenizer
            tokenizer = BertTokenizer.from_pretrained(base_model_name)

    try:
        base = AutoModelForSequenceClassification.from_pretrained(base_model_name, num_labels=2)
    except Exception:
        try:
            from transformers import BertForSequenceClassification
            base = BertForSequenceClassification.from_pretrained(base_model_name, num_labels=2)
        except Exception:
            base = AutoModelForSequenceClassification.from_pretrained(base_model_name, num_labels=2, ignore_mismatched_sizes=True)

    model = PeftModel.from_pretrained(base, adapter_path)
    model = model.merge_and_unload()
    model.to(DEVICE)
    model.eval()
    return model, tokenizer


def evaluate_transformer(model, tokenizer, texts, labels, batch_size=128):
    model.eval()
    all_probs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
            probs = torch.softmax(out.logits, dim=1)[:, 1].cpu().numpy()
        all_probs.append(probs)
    return np.concatenate(all_probs)


def train_lr(texts_train, labels_train):
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction.text import TfidfVectorizer
    logger.info("Training LR baseline...")
    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 3), sublinear_tf=True)
    X = vec.fit_transform(texts_train)
    clf = LogisticRegression(max_iter=2000, random_state=42, n_jobs=-1)
    clf.fit(X, labels_train)
    return vec, clf


def evaluate_lr(vec, clf, texts, labels):
    X = vec.transform(texts)
    probs = clf.predict_proba(X)[:, 1]
    return probs


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("=" * 70)
    logger.info("  CROSS-MODEL EVALUATION ON TEST SET")
    logger.info("=" * 70)

    test_path = PROCESSED_DIR / "test.jsonl"
    logger.info(f"\nLoading test set from {test_path}...")
    with open(test_path) as f:
        records = [json.loads(line) for line in f]
    texts = [r["text"] for r in records]
    labels = np.array([r["label"] for r in records])

    ai_mask = labels == 1
    human_mask = labels == 0
    logger.info(f"  Total: {len(texts)}  Human: {human_mask.sum()}  AI: {ai_mask.sum()}")

    results = {}

    # LR baseline
    logger.info("\n" + "-" * 70)
    logger.info("LR Baseline (retrained from scratch)")
    logger.info("-" * 70)
    train_path = PROCESSED_DIR / "train.jsonl"
    with open(train_path) as f:
        train_records = [json.loads(line) for line in f]
    texts_train = [r["text"] for r in train_records]
    labels_train = [r["label"] for r in train_records]

    split = int(len(texts_train) * 0.9)
    vec, clf = train_lr(texts_train[:split], labels_train[:split])
    probs = evaluate_lr(vec, clf, texts, labels)
    metrics = threshold_metrics(probs, labels, prefix="")
    results["LR"] = metrics

    # Transformers
    for name, adapter_rel in ADAPTER_PATHS.items():
        logger.info("\n" + "-" * 70)
        logger.info(f"{name}")
        logger.info("-" * 70)
        adapter_path = BASE_DIR / adapter_rel
        try:
            model, tokenizer = load_transformer(name, adapter_path)
            probs = evaluate_transformer(model, tokenizer, texts, labels)
            metrics = threshold_metrics(probs, labels, prefix="")
            results[name] = metrics
        except Exception as e:
            logger.error(f"  Failed to evaluate {name}: {e}", exc_info=True)
            results[name] = None

    # Summary table
    logger.info("\n" + "=" * 70)
    logger.info("  COMPARISON TABLE")
    logger.info("=" * 70)
    header = f"{'Model':20s} {'AUROC':>8s} {'Acc@0.5':>8s} {'Prec@0.9':>8s} {'Recall@0.9':>9s} {'FPR@0.9':>8s} {'F1@0.9':>8s}"
    logger.info(header)
    logger.info("-" * 70)
    for model_name, metrics in results.items():
        if metrics is None:
            logger.info(f"{model_name:20s} {'FAILED':>8s}")
            continue
        auroc = metrics.get("auroc", 0)
        acc = metrics.get("accuracy_at_0.5", 0)
        prec = metrics.get("precision_at_0.9", 0)
        rec = metrics.get("recall_at_0.9", 0)
        fpr = metrics.get("fpr_at_0.9", 0)
        f1 = metrics.get("f1_at_0.9", 0)
        logger.info(f"{model_name:20s} {auroc:>8.4f} {acc:>8.4f} {prec:>8.4f} {rec:>9.4f} {fpr:>8.4f} {f1:>8.4f}")

    logger.info("=" * 70)

    # Also print all-threshold table
    logger.info("\n" + "-" * 70)
    logger.info("  DETAILED METRICS PER MODEL (threshold 0.9)")
    logger.info("-" * 70)
    detail_header = f"{'Model':20s} {'Precision':>10s} {'Recall':>8s} {'F1':>8s} {'FPR':>8s} {'Specificity':>12s}"
    logger.info(detail_header)
    logger.info("-" * 60)
    for model_name, metrics in results.items():
        if metrics is None:
            continue
        prec = metrics.get("precision_at_0.9", 0)
        rec = metrics.get("recall_at_0.9", 0)
        f1 = metrics.get("f1_at_0.9", 0)
        fpr = metrics.get("fpr_at_0.9", 0)
        spec = metrics.get("specificity_at_0.9", 0)
        logger.info(f"{model_name:20s} {prec:>10.4f} {rec:>8.4f} {f1:>8.4f} {fpr:>8.4f} {spec:>12.4f}")

    return results


if __name__ == "__main__":
    main()
