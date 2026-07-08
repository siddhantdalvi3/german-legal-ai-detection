import logging

from src.config import PROCESSED_DIR, AVAILABLE_TRANSFORMER_MODELS
from src.train.evaluate import load_jsonl
from src.models.baseline import train_baseline_pipeline
from src.models.transformer import train_gbert, train_transformer

logger = logging.getLogger(__name__)


def train_all(one_class: bool = False, models: list[str] | None = None,
              resume: bool = False, subsample: int | None = None,
              eval_test: bool = True,
              model_name: str | None = None):
    train_path = PROCESSED_DIR / "train.jsonl"

    if not train_path.exists():
        logger.error(f"Training data not found at {train_path}. Run preprocessing first.")
        return

    if models is None:
        models = ["lr", "rf", "gbert"]

    logger.info("Loading training data...")
    texts, labels = load_jsonl(train_path)

    if one_class:
        _train_oneclass(texts, labels)
        return

    split = int(len(texts) * 0.9)
    texts_train, labels_train = texts[:split], labels[:split]
    texts_val, labels_val = texts[split:], labels[split:]

    logger.info(f"Train: {len(texts_train)} sentences, Val: {len(texts_val)} sentences")

    if "lr" in models or "rf" in models:
        logger.info("=" * 50)
        logger.info("Training baseline models...")
        logger.info("=" * 50)
        baseline_results = train_baseline_pipeline(
            texts_train, labels_train, texts_val, labels_val,
            models=[m for m in models if m in ("lr", "rf")]
        )
        for m in models:
            if m in baseline_results:
                logger.info(f"Baseline {m.upper()} run:   {baseline_results[m][1]}")

        if eval_test:
            _evaluate_on_test(baseline_results, texts_val, labels_val)

    if "gbert" in models:
        logger.info("=" * 50)
        logger.info("Training gbert-base + LoRA...")
        logger.info("=" * 50)
        hf_model = AVAILABLE_TRANSFORMER_MODELS.get(model_name or "gbert", "deepset/gbert-base")
        if model_name and model_name != "gbert":
            logger.info(f"  Using custom model: {hf_model}")
            gbert_result = train_transformer(
                texts_train, labels_train, texts_val, labels_val,
                model_name=hf_model,
                experiment_name=f"transformer_{model_name}",
                resume=resume, subsample=subsample,
            )
            logger.info(f"Transformer run ({model_name}): {gbert_result[2]}")
        else:
            gbert_result = train_gbert(
                texts_train, labels_train, texts_val, labels_val,
                resume=resume, subsample=subsample,
            )
            logger.info(f"GBERT LoRA run:    {gbert_result[2]}")

        if eval_test:
            _evaluate_transformer_on_test(gbert_result, model_name)

    logger.info("=" * 50)
    logger.info("Training complete!")
    logger.info("=" * 50)


def _train_oneclass(texts, labels):
    from src.models.oneclass import train_oneclass_svm, train_isolation_forest

    human_mask = [lb == 0 for lb in labels]
    texts_human = [t for t, m in zip(texts, human_mask) if m]
    texts_ai = [t for t, m in zip(texts, human_mask) if not m]
    logger.info(f"One-class mode: {len(texts_human)} human, {len(texts_ai)} AI (AI only for validation)")

    split = int(len(texts_human) * 0.9)
    texts_train = texts_human[:split]
    texts_val_human = texts_human[split:]
    texts_val = texts_val_human + texts_ai
    labels_val = [0] * len(texts_val_human) + [1] * len(texts_ai)

    logger.info(f"Train (human only): {len(texts_train)} sentences, Val (human+AI): {len(texts_val)} sentences")

    logger.info("=" * 50)
    logger.info("Training One-Class SVM...")
    logger.info("=" * 50)
    svm_result = train_oneclass_svm(texts_train, texts_val, labels_val)

    logger.info("=" * 50)
    logger.info("Training Isolation Forest...")
    logger.info("=" * 50)
    if_result = train_isolation_forest(texts_train, texts_val, labels_val)

    logger.info("=" * 50)
    logger.info("One-class training complete!")
    logger.info("=" * 50)
    logger.info(f"One-Class SVM run:     {svm_result[1]}")
    logger.info(f"Isolation Forest run:  {if_result[1]}")
    logger.info("=" * 50)


def _evaluate_on_test(baseline_results: dict, texts_val: list[str], labels_val: list[int]):
    from src.train.evaluate import evaluate_baseline, load_jsonl

    test_path = PROCESSED_DIR / "test.jsonl"
    if not test_path.exists():
        logger.warning("No test set found, skipping test evaluation")
        return

    logger.info("Evaluating on test set...")
    texts_test, labels_test = load_jsonl(test_path)
    logger.info(f"Test set loaded: {len(texts_test)} sentences")

    for name, (pipeline, run_id) in baseline_results.items():
        logger.info(f"  Evaluating {name.upper()} on test set...")
        evaluate_baseline(
            pipeline, texts_test, labels_test,
            texts_cal=texts_val, labels_cal=labels_val,
            experiment_name=f"baseline_{name}",
            run_id=run_id,
        )


def _evaluate_transformer_on_test(gbert_result, model_name: str | None = None):
    from src.train.evaluate import evaluate_transformer, load_jsonl

    test_path = PROCESSED_DIR / "test.jsonl"
    if not test_path.exists():
        logger.warning("No test set found, skipping transformer test evaluation")
        return

    model, tokenizer, run_id = gbert_result
    texts_test, labels_test = load_jsonl(test_path)
    logger.info(f"Evaluating transformer on test set: {len(texts_test)} sentences")

    exp_name = f"transformer_{model_name}" if model_name and model_name != "gbert" else "gbert_lora"
    evaluate_transformer(
        model, tokenizer, texts_test, labels_test,
        experiment_name=exp_name, run_id=run_id,
    )


if __name__ == "__main__":
    import logging as _logging
    _logging.basicConfig(level=logging.INFO)
    train_all()
