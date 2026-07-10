import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import random

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import logging

from src.utils.env import stage
from src.utils.mining import setup_logging

logger = logging.getLogger(__name__)


@stage
def mine(
    use_openlegaldata: bool = False,
    use_rii: bool = False,
    fobbe_datasets: list[str] | None = None,
    use_legal_commons: bool = False,
    use_dip: bool = False,
    use_gesp: bool = False,
    gesp_all: bool = False,
):
    from src.data.mine.gesetze import Miner

    has_explicit_sources = any(
        [
            use_openlegaldata,
            use_rii,
            fobbe_datasets is not None,
            use_legal_commons,
            use_dip,
            use_gesp,
        ]
    )

    if not has_explicit_sources:
        miner = Miner()
        miner.mine_gesetze_im_internet()

    if use_openlegaldata:
        from src.data.mine.openlegaldata import mine_openlegaldata

        try:
            mine_openlegaldata()
        except Exception as e:
            logger.warning(f"OpenLegalData mining failed (optional): {e}")

    if use_rii:
        from src.data.mine.rii import mine_rii

        try:
            mine_rii()
        except Exception as e:
            logger.warning(f"RII mining failed: {e}")

    if fobbe_datasets is not None:
        from src.data.mine.fobbe import extract_court_decisions

        try:
            extract_court_decisions(datasets=fobbe_datasets or None)
        except Exception as e:
            logger.warning(f"Fobbe mining failed: {e}")

    if use_legal_commons:
        from src.data.mine.legal_commons import extract_court_decisions

        try:
            extract_court_decisions()
        except Exception as e:
            logger.warning(f"Legal Commons mining failed: {e}")

    if use_dip:
        from src.data.mine.dip_bundestag import mine_dip_bundestag

        try:
            mine_dip_bundestag()
        except Exception as e:
            logger.warning(f"DIP Bundestag mining failed: {e}")

    if use_gesp:
        from src.data.mine.gesp import mine_gesp

        try:
            mine_gesp(all_files=gesp_all)
        except Exception as e:
            logger.warning(f"GESP mining failed: {e}")

    logger.info("All mining complete!")


@stage
def generate_ai(
    models: list[str] | None = None,
    temps: list[float] | None = None,
    device: int | None = None,
    count: int | None = None,
):
    from src.data.generate.generate import generate_ai_corpus

    generate_ai_corpus(models, temps, device, count)


@stage
def preprocess(
    use_openlegaldata: bool = False,
    use_rii: bool = False,
    use_fobbe: bool = False,
    use_legal_commons: bool = False,
    use_dip: bool = False,
    use_gesp: bool = False,
    force_rebuild: bool = False,
):
    from src.data.process.preprocess import build_dataset

    build_dataset(
        use_openlegaldata=use_openlegaldata,
        use_rii=use_rii,
        use_fobbe=use_fobbe,
        use_legal_commons=use_legal_commons,
        use_dip=use_dip,
        use_gesp=use_gesp,
        force_rebuild=force_rebuild,
    )


@stage
def train(one_class: bool = False, models: list[str] | None = None,
          resume: bool = False, subsample: int | None = None,
          model_name: str | None = None):
    from src.train.train import train_all

    train_all(one_class=one_class, models=models, resume=resume, subsample=subsample,
              model_name=model_name)


@stage
def cross_validate(models: list[str] | None = None):
    from src.config import PROCESSED_DIR
    from src.train.evaluate import cross_validate_baselines, load_jsonl_records

    train_path = PROCESSED_DIR / "train.jsonl"
    test_path = PROCESSED_DIR / "test.jsonl"

    if not train_path.exists() or not test_path.exists():
        logger.error("Run --preprocess first")
        return

    train_records = load_jsonl_records(train_path)
    test_records = load_jsonl_records(test_path)

    cross_validate_baselines(train_records, test_records, models=models)


@stage
def ensemble():
    from src.config import PROCESSED_DIR, RANDOM_SEED
    from src.models.ensemble import evaluate_lr_gbert_ensemble
    from src.train.evaluate import load_jsonl

    import random

    train_path = PROCESSED_DIR / "train.jsonl"
    test_path = PROCESSED_DIR / "test.jsonl"
    if not train_path.exists() or not test_path.exists():
        logger.error("Run --preprocess first")
        return

    texts_train, labels_train = load_jsonl(train_path)
    texts_test, labels_test = load_jsonl(test_path)

    combined = list(zip(texts_train, labels_train))
    random.seed(RANDOM_SEED)
    random.shuffle(combined)
    texts_train, labels_train = zip(*combined) if combined else ([], [])

    split = int(len(texts_train) * 0.9)
    texts_val, labels_val = texts_train[split:], labels_train[split:]
    texts_train_part, labels_train_part = texts_train[:split], labels_train[:split]

    evaluate_lr_gbert_ensemble(
        texts_train_part, labels_train_part,
        texts_val, labels_val,
        texts_test, labels_test,
    )


@stage
def evaluate(one_class: bool = False):
    from src.config import PROCESSED_DIR

    train_path = PROCESSED_DIR / "train.jsonl"
    test_path = PROCESSED_DIR / "test.jsonl"

    if not test_path.exists():
        logger.error("No test set found. Run --preprocess first.")
        return

    if one_class:
        _evaluate_oneclass(train_path, test_path)
    else:
        _evaluate_binary(train_path, test_path)
    _evaluate_transformer(test_path)


def _evaluate_oneclass(train_path, test_path):
    from src.train.evaluate import evaluate_oneclass, load_jsonl
    from src.models.oneclass import train_isolation_forest, train_oneclass_svm

    texts_test, labels_test = load_jsonl(test_path)
    texts_train, labels_train = load_jsonl(train_path)

    human_mask = [lb == 0 for lb in labels_train]
    texts_train_human = [t for t, m in zip(texts_train, human_mask) if m]
    split = int(len(texts_train_human) * 0.9)
    texts_cal = texts_train_human[split:]
    labels_cal = [0] * len(texts_cal)
    texts_train_human_part = texts_train_human[:split]
    texts_ai_for_val = [t for t, m in zip(texts_train, human_mask) if not m][:5000]
    texts_val = texts_cal + texts_ai_for_val
    labels_val = labels_cal + [1] * len(texts_ai_for_val)

    logger.info("Retraining One-Class SVM for evaluation...")
    svm_model, svm_id = train_oneclass_svm(
        texts_train_human_part, texts_val, labels_val
    )
    evaluate_oneclass(
        svm_model, texts_test, labels_test,
        texts_cal=texts_cal, labels_cal=labels_cal,
        experiment_name="oneclass_svm", run_id=svm_id,
    )

    logger.info("Retraining Isolation Forest for evaluation...")
    if_model, if_id = train_isolation_forest(
        texts_train_human_part, texts_val, labels_val
    )
    evaluate_oneclass(
        if_model, texts_test, labels_test,
        texts_cal=texts_cal, labels_cal=labels_cal,
        experiment_name="oneclass_if", run_id=if_id,
    )

    logger.info("One-class evaluation complete!")


def _evaluate_binary(train_path, test_path):
    from src.config import RANDOM_SEED
    from src.models.baseline import train_logistic_regression, train_random_forest
    from src.train.evaluate import evaluate_baseline, load_jsonl

    texts_test, labels_test = load_jsonl(test_path)
    texts_train, labels_train = load_jsonl(train_path)

    combined = list(zip(texts_train, labels_train))
    random.seed(RANDOM_SEED)
    random.shuffle(combined)
    texts_train, labels_train = zip(*combined) if combined else ([], [])

    split = int(len(texts_train) * 0.9)
    texts_val, labels_val = texts_train[split:], labels_train[split:]
    texts_train_part, labels_train_part = texts_train[:split], labels_train[:split]

    import time as _time
    _lr_start = _time.time()
    logger.info("Retraining LR for evaluation...")
    lr_model, lr_id = train_logistic_regression(
        texts_train_part, labels_train_part, texts_val, labels_val
    )
    evaluate_baseline(
        lr_model, texts_test, labels_test,
        texts_cal=texts_val, labels_cal=labels_val,
        experiment_name="baseline_lr", run_id=lr_id,
    )
    logger.info(f"LR done ({_time.time() - _lr_start:.0f}s)")

    _rf_start = _time.time()
    logger.info("Retraining RF for evaluation...")
    rf_model, rf_id = train_random_forest(
        texts_train_part, labels_train_part, texts_val, labels_val
    )
    evaluate_baseline(
        rf_model, texts_test, labels_test,
        texts_cal=texts_val, labels_cal=labels_val,
        experiment_name="baseline_rf", run_id=rf_id,
    )
    logger.info(f"RF done ({_time.time() - _rf_start:.0f}s)")


def _evaluate_transformer(test_path):
    from src.config import MODELS_DIR, BERT_MODEL, get_device
    from src.models.transformer import HF_NAME_TO_KEY
    from src.train.evaluate import evaluate_transformer, load_jsonl

    key = HF_NAME_TO_KEY.get(BERT_MODEL, "gbert")
    model_dir = MODELS_DIR / f"{key}_lora"
    if not model_dir.exists():
        logger.info("No gbert model found, skipping transformer evaluation")
        return

    logger.info("Loading gbert model for evaluation...")
    from peft import PeftModel
    from transformers import BertConfig, BertForSequenceClassification, AutoTokenizer

    config = BertConfig.from_pretrained(BERT_MODEL, num_labels=2)
    base = BertForSequenceClassification.from_pretrained(BERT_MODEL, config=config)
    model = PeftModel.from_pretrained(base, str(model_dir))
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    device = get_device()
    model.to(device)
    model.eval()

    texts_test, labels_test = load_jsonl(test_path)
    valid_mask = [len(t) > 0 for t in texts_test]
    texts_test = [t for t, m in zip(texts_test, valid_mask) if m]
    labels_test = [lb for lb, m in zip(labels_test, valid_mask) if m]
    logger.info(f"Evaluating gbert on test set: {len(texts_test)} sentences")

    evaluate_transformer(
        model, tokenizer, texts_test, labels_test,
        experiment_name="gbert_lora",
    )


@stage
def predict(args):
    from src.infer.predict import PredictionPipeline

    pipeline = PredictionPipeline(model_type=args.model, threshold=args.threshold)

    text = args.text or (args.predict if isinstance(args.predict, str) else None)
    if text:
        result = pipeline.predict(text)
        import json as j

        print(j.dumps(result, indent=2, ensure_ascii=False))
    else:
        logger.info("Interactive mode. Enter text (Ctrl+D to quit):")
        try:
            while True:
                text = input("> ")
                if text.strip():
                    result = pipeline.predict(text)
                    print(
                        f"  → {result['label']} (confidence: {result['confidence']:.4f})"
                    )
        except (EOFError, KeyboardInterrupt):
            print()


@stage
def serve():
    import uvicorn

    from src.infer.serve import app

    uvicorn.run(app, host="0.0.0.0", port=8000)


def main():
    from src.cli import dispatch
    setup_logging()
    dispatch()


if __name__ == "__main__":
    main()
