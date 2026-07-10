"""Compute ensemble pseudo-score AUROC on test set."""
import json
import logging
import os
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

# Compatibility shim: torch 2.6+ removed LongTensor/FloatTensor aliases,
# but transformers still uses them in type annotations.
if not hasattr(torch, "LongTensor"):
    torch.LongTensor = torch.Tensor
if not hasattr(torch, "FloatTensor"):
    torch.FloatTensor = torch.Tensor

from src.config import PROCESSED_DIR, MODELS_DIR, BERT_MODEL, BERT_MAX_LENGTH
from src.utils.mining import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


def load_test_set(n=None):
    texts, labels = [], []
    with open(PROCESSED_DIR / "test.jsonl") as f:
        for line in f:
            d = json.loads(line)
            texts.append(d["text"])
            labels.append(d["label"])
    if n:
        texts, labels = texts[:n], labels[:n]
    logger.info(f"Loaded {len(texts)} test samples")
    return texts, np.array(labels)


def load_lr_pipeline():
    """Load the trained LR pipeline from the ensemble run artifacts."""
    import pickle
    model_path = "mlruns/6/models/m-3a5388c5e03b448196ce6e00ec6a2864/artifacts/model.pkl"
    logger.info(f"Loading LR pipeline from {model_path}...")
    with open(model_path, "rb") as f:
        pipeline = pickle.load(f)
    logger.info("LR pipeline loaded (trained on 2M sentences on A40)")
    return pipeline


def load_gbert():
    import os as _os
    from peft import PeftModel
    from transformers import BertConfig, BertForSequenceClassification, AutoTokenizer

    key = "gbert"
    model_dir = MODELS_DIR / f"{key}_lora"
    real_path = _os.path.realpath(str(model_dir))
    logger.info(f"Loading GBERT from {real_path} on cpu...")
    config = BertConfig.from_pretrained(BERT_MODEL, num_labels=2)
    base = BertForSequenceClassification.from_pretrained(BERT_MODEL, config=config)
    model = PeftModel.from_pretrained(base, real_path)
    tokenizer = AutoTokenizer.from_pretrained(real_path)
    device = "cpu"  # force CPU — MPS is broken for this model
    model.to(device)
    model.eval()
    return model, tokenizer


def gbert_predict(texts, model, tokenizer):
    import torch

    device = next(model.parameters()).device
    y_prob = []
    batch_size = 128
    n = len(texts)
    log_every = 100  # log every 100 batches
    t0 = time.time()
    for i in range(0, n, batch_size):
        batch = texts[i : i + batch_size]
        inputs = tokenizer(
            batch, return_tensors="pt", padding=True, truncation=True,
            max_length=BERT_MAX_LENGTH,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)
            y_prob.extend(probs[:, 1].cpu().tolist())
        batch_num = i // batch_size
        if batch_num % log_every == 0 and i > 0:
            elapsed = time.time() - t0
            rate = i / elapsed
            remaining = (n - i) / rate
            logger.info(f"  GBERT: {i}/{n} ({100*i//n}%) — {rate:.0f} samples/s, ~{remaining/60:.0f} min left")
    return np.array(y_prob)


def main():
    logger.info("=" * 60)
    logger.info("Ensemble AUROC Computation")
    logger.info("=" * 60)

    test_texts, y_true = load_test_set()

    # LR — use pre-trained pipeline from A40 run
    pipeline = load_lr_pipeline()
    logger.info("LR predicting on test set...")
    t0 = time.time()
    lr_prob = pipeline.predict_proba(test_texts)[:, 1]
    logger.info(f"LR prediction done ({time.time()-t0:.1f}s)")
    lr_auroc = roc_auc_score(y_true, lr_prob)
    logger.info(f"LR AUROC: {lr_auroc:.4f}")

    # GBERT — load from cache if exists, else compute
    gbert_cache = "gbert_test_probs.npy"
    if os.path.exists(gbert_cache):
        gbert_prob = np.load(gbert_cache)
        logger.info(f"Loaded cached GBERT predictions from {gbert_cache}")
    else:
        model, tokenizer = load_gbert()
        logger.info("GBERT predicting on test set...")
        t0 = time.time()
        gbert_prob = gbert_predict(test_texts, model, tokenizer)
        logger.info(f"GBERT prediction done ({time.time()-t0:.1f}s)")
        np.save(gbert_cache, gbert_prob)
        logger.info(f"Saved GBERT predictions to {gbert_cache}")
    gbert_auroc = roc_auc_score(y_true, gbert_prob)
    logger.info(f"GBERT AUROC: {gbert_auroc:.4f}")

    # Ensemble pseudo-score: max of the two probabilities
    ensemble_score = np.maximum(lr_prob, gbert_prob)
    ensemble_auroc = roc_auc_score(y_true, ensemble_score)
    logger.info(f"Ensemble (max) AUROC: {ensemble_auroc:.4f}")

    # Also try: min, average
    for name, score in [
        ("min", np.minimum(lr_prob, gbert_prob)),
        ("avg", (lr_prob + gbert_prob) / 2),
    ]:
        auroc = roc_auc_score(y_true, score)
        logger.info(f"  Ensemble ({name}) AUROC: {auroc:.4f}")

    logger.info("=" * 60)
    logger.info("Done.")


if __name__ == "__main__":
    main()
