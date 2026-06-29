import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import argparse
import random
import subprocess
from typing import Optional

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.utils.mining import logger, setup_logging

LEVELS = {
    "--mine": "Mining: Downloading human text sources...",
    "--generate": "Generation: Creating AI text corpus...",
    "--preprocess": "Preprocessing: Building dataset...",
    "--train": "Training: Training models...",
    "--evaluate": "Evaluation: Evaluating models...",
    "--cross-validate": "Cross-validation: Leave-one-out by model family...",
    "--predict": "Inference: Making predictions...",
    "--serve": "Serving: Starting API server...",
    "--setup": "Setup: Checking environment...",
    "--all": "Full Pipeline: Running all stages...",
}


def stage(func):
    def wrapper(*args, **kwargs):
        logger.info(f"{'=' * 60}")
        logger.info(f"STAGE: {func.__name__.replace('_', ' ').title()}")
        logger.info(f"{'=' * 60}")
        return func(*args, **kwargs)

    return wrapper


@stage
def setup_environment():
    logger.info("Checking Python version...")
    v = sys.version_info
    assert v.major == 3 and v.minor >= 12, (
        f"Need Python >= 3.12, got {v.major}.{v.minor}"
    )

    logger.info("Checking spaCy model...")
    try:
        import spacy

        spacy.load("de_core_news_sm")
        logger.info("  ✓ de_core_news_sm loaded")
    except OSError:
        logger.warning("  ✗ de_core_news_sm not found, will download")
        subprocess.run([sys.executable, "-m", "spacy", "download", "de_core_news_sm"])

    from src.config import get_device, is_macos

    device = get_device()
    logger.info(f"Detected device: {device}")

    if device == "cuda":
        logger.info("Checking vLLM (CUDA detected)...")
        try:
            import vllm

            logger.info("  ✓ vLLM available")
        except ImportError:
            logger.warning("  ✗ vLLM not found. Falling back to Ollama.")
            try:
                subprocess.run(["ollama", "--version"], capture_output=True, check=True)
                logger.info("  ✓ Ollama found (fallback)")
            except (subprocess.CalledProcessError, FileNotFoundError):
                logger.warning("  ✗ Ollama not found either.")
    elif device == "mps" or is_macos():
        logger.info("Checking MLX (MPS detected)...")
        try:
            import mlx_lm

            logger.info("  ✓ MLX available")
        except ImportError:
            logger.warning("  ✗ MLX not found. Falling back to Ollama.")
            try:
                subprocess.run(["ollama", "--version"], capture_output=True, check=True)
                logger.info("  ✓ Ollama found (fallback)")
            except (subprocess.CalledProcessError, FileNotFoundError):
                logger.warning("  ✗ Ollama not found either.")
    else:
        logger.info("Checking Ollama (CPU)...")
        try:
            subprocess.run(["ollama", "--version"], capture_output=True, check=True)
            logger.info("  ✓ Ollama found")
        except (subprocess.CalledProcessError, FileNotFoundError):
            logger.warning(
                "  ✗ Ollama not found. Some AI generation features may be unavailable."
            )

    logger.info("Environment check complete!")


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
):
    from src.data.process.preprocess import build_dataset

    build_dataset(
        use_openlegaldata=use_openlegaldata,
        use_rii=use_rii,
        use_fobbe=use_fobbe,
        use_legal_commons=use_legal_commons,
        use_dip=use_dip,
        use_gesp=use_gesp,
    )


@stage
def train(one_class: bool = False, models: Optional[list[str]] = None,
          resume: bool = False, subsample: int | None = None):
    from src.train.train import train_all

    train_all(one_class=one_class, models=models, resume=resume, subsample=subsample)


@stage
def cross_validate():
    from src.config import PROCESSED_DIR, RANDOM_SEED
    from src.train.evaluate import cross_validate_baselines, load_jsonl_records

    train_path = PROCESSED_DIR / "train.jsonl"
    test_path = PROCESSED_DIR / "test.jsonl"

    if not train_path.exists() or not test_path.exists():
        logger.error("Run --preprocess first")
        return

    train_records = load_jsonl_records(train_path)
    test_records = load_jsonl_records(test_path)

    cross_validate_baselines(train_records, test_records)


@stage
def evaluate(one_class: bool = False):
    from src.config import PROCESSED_DIR, RANDOM_SEED
    from src.models.baseline import train_logistic_regression, train_random_forest
    from src.train.evaluate import evaluate_baseline, evaluate_oneclass, load_jsonl

    train_path = PROCESSED_DIR / "train.jsonl"
    test_path = PROCESSED_DIR / "test.jsonl"

    if not test_path.exists():
        logger.error("No test set found. Run --preprocess first.")
        return

    import time as _time

    _eval_start = _time.time()
    texts_test, labels_test = load_jsonl(test_path)
    logger.info(
        f"Test set loaded ({len(texts_test)} records, {_time.time() - _eval_start:.0f}s)"
    )

    if one_class:
        texts_train, labels_train = load_jsonl(train_path)
        human_mask = [l == 0 for l in labels_train]
        texts_train_human = [t for t, m in zip(texts_train, human_mask) if m]
        split = int(len(texts_train_human) * 0.9)
        texts_cal = texts_train_human[split:]
        labels_cal = [0] * len(texts_cal)
        texts_train_human_part = texts_train_human[:split]
        texts_ai_for_val = [t for t, m in zip(texts_train, human_mask) if not m][:5000]
        texts_val = texts_cal + texts_ai_for_val
        labels_val = labels_cal + [1] * len(texts_ai_for_val)

        from src.models.oneclass import train_isolation_forest, train_oneclass_svm

        logger.info("Retraining One-Class SVM for evaluation...")
        svm_model, svm_id = train_oneclass_svm(
            texts_train_human_part, texts_val, labels_val
        )
        evaluate_oneclass(
            svm_model,
            texts_test,
            labels_test,
            texts_cal=texts_cal,
            labels_cal=labels_cal,
            experiment_name="oneclass_svm",
            run_id=svm_id,
        )

        logger.info("Retraining Isolation Forest for evaluation...")
        if_model, if_id = train_isolation_forest(
            texts_train_human_part, texts_val, labels_val
        )
        evaluate_oneclass(
            if_model,
            texts_test,
            labels_test,
            texts_cal=texts_cal,
            labels_cal=labels_cal,
            experiment_name="oneclass_if",
            run_id=if_id,
        )

        logger.info("One-class evaluation complete!")
        return

    _t_train_load = _time.time()
    texts_train, labels_train = load_jsonl(train_path)
    logger.info(
        f"Train set loaded ({len(texts_train)} records, {_time.time() - _t_train_load:.0f}s)"
    )

    combined = list(zip(texts_train, labels_train))
    random.seed(RANDOM_SEED)
    random.shuffle(combined)
    texts_train, labels_train = zip(*combined) if combined else ([], [])

    split = int(len(texts_train) * 0.9)
    texts_val, labels_val = texts_train[split:], labels_train[split:]
    texts_train_part, labels_train_part = texts_train[:split], labels_train[:split]

    _lr_start = _time.time()
    logger.info("Retraining LR for evaluation...")
    lr_model, lr_id = train_logistic_regression(
        texts_train_part, labels_train_part, texts_val, labels_val
    )
    logger.info(f"LR evaluation on test set...")
    evaluate_baseline(
        lr_model,
        texts_test,
        labels_test,
        texts_cal=texts_val,
        labels_cal=labels_val,
        experiment_name="baseline_lr",
        run_id=lr_id,
    )
    logger.info(f"LR done ({_time.time() - _lr_start:.0f}s)")

    _rf_start = _time.time()
    logger.info("Retraining RF for evaluation...")
    rf_model, rf_id = train_random_forest(
        texts_train_part, labels_train_part, texts_val, labels_val
    )
    logger.info(f"RF evaluation on test set...")
    evaluate_baseline(
        rf_model,
        texts_test,
        labels_test,
        texts_cal=texts_val,
        labels_cal=labels_val,
        experiment_name="baseline_rf",
        run_id=rf_id,
    )
    logger.info(f"RF done ({_time.time() - _rf_start:.0f}s)")

    logger.info(f"Evaluation complete! (total {_time.time() - _eval_start:.0f}s)")


@stage
def predict(args):
    from src.infer.predict import PredictionPipeline

    pipeline = PredictionPipeline(model_type=args.model, threshold=args.threshold)

    if args.text:
        result = pipeline.predict(args.text)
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
    setup_logging()

    parser = argparse.ArgumentParser(description="German AI-Text Detector Pipeline")
    args = parser.parse_known_args()[0]

    parser.add_argument("--setup", action="store_true", help="Check environment")
    parser.add_argument(
        "--mine",
        action="store_true",
        help="Mine human text sources (Gesetze-im-Internet only)",
    )
    parser.add_argument(
        "--openlegaldata",
        action="store_true",
        help="Include OpenLegalData (ODbL) in mining/preprocessing",
    )
    parser.add_argument(
        "--rii",
        action="store_true",
        help="Include Rechtsprechung-im-Internet (gov open data) in mining/preprocessing",
    )
    parser.add_argument(
        "--fobbe",
        nargs="*",
        default=None,
        help="Include Fobbe datasets (CC0) in mining/preprocessing. "
        "Specify names: bverwg bpatg bgh_strafsachen, or all if omitted",
    )
    parser.add_argument(
        "--legal-commons",
        action="store_true",
        help="Include CUI03/german-commons Legal Commons in mining/preprocessing",
    )
    parser.add_argument(
        "--dip",
        action="store_true",
        help="Include DIP Bundestag (Drucksachen + Plenarprotokolle) in mining/preprocessing",
    )
    parser.add_argument(
        "--gesp",
        action="store_true",
        help="Include state court decisions via gesp in mining/preprocessing",
    )
    parser.add_argument(
        "--gesp-all",
        action="store_true",
        help="GESP: download all files from all states (no per-state cap)",
    )
    parser.add_argument(
        "--generate", action="store_true", help="Generate AI text corpus"
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Models for generation (e.g. --models mistral qwen2.5 mlx)",
    )
    parser.add_argument(
        "--temps",
        nargs="*",
        type=float,
        default=None,
        help="Temperatures to use (e.g. --temps 0.1 0.3 0.7)",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="GPU device ID to pin (CUDA_VISIBLE_DEVICES)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="Override target sentences per model/temp combination",
    )
    parser.add_argument(
        "--list-models", action="store_true", help="List available generation models"
    )
    parser.add_argument(
        "--sources", action="store_true", help="Show detailed data source report"
    )
    parser.add_argument("--preprocess", action="store_true", help="Build dataset")
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train models (all by default; use --lr/--rf/--gbert to select)",
    )
    parser.add_argument(
        "--lr",
        action="store_true",
        help="Train Logistic Regression (only with --train)",
    )
    parser.add_argument(
        "--rf", action="store_true", help="Train Random Forest (only with --train)"
    )
    parser.add_argument(
        "--gbert", action="store_true", help="Train GBERT-LoRA (only with --train)"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume GBERT training from latest checkpoint (only with --train --gbert)"
    )
    parser.add_argument(
        "--subsample", type=int, default=None,
        help="Subsample N training sentences for GBERT (only with --train --gbert)"
    )
    parser.add_argument(
        "--one-class",
        action="store_true",
        help="Train one-class models (OC-SVM, Isolation Forest) on human data only",
    )
    parser.add_argument("--evaluate", action="store_true", help="Evaluate all models")
    parser.add_argument(
        "--cross-validate",
        action="store_true",
        help="Leave-one-out cross-validation by model family",
    )
    parser.add_argument("--predict", nargs="?", const=True, help="Make predictions")
    parser.add_argument("--serve", action="store_true", help="Start API server")
    parser.add_argument("--all", action="store_true", help="Run full pipeline")
    parser.add_argument("--text", type=str, help="Text for prediction")
    parser.add_argument("--file", type=str, help="File for batch prediction")
    parser.add_argument(
        "--model", type=str, default="lr", choices=["lr", "rf", "gbert"]
    )
    parser.add_argument("--threshold", type=float, default=0.9)

    args = parser.parse_args()

    if args.sources:
        from src.data.mine.report_sources import report_sources

        report_sources()
        return

    if args.list_models:
        from src.config import AVAILABLE_MODELS

        logger.info("Available generation models:")
        for key, info in AVAILABLE_MODELS.items():
            logger.info(f"  {key:12s}  {info['type']:6s}  {info['desc']}")
        return

    if args.setup:
        setup_environment()
    if args.mine:
        mine(
            use_openlegaldata=args.openlegaldata,
            use_rii=args.rii,
            fobbe_datasets=args.fobbe,
            use_legal_commons=args.legal_commons,
            use_dip=args.dip,
            use_gesp=args.gesp,
        )
    if args.generate:
        generate_ai(args.models, args.temps, args.device, args.count)
    if args.preprocess:
        preprocess(
            use_openlegaldata=args.openlegaldata,
            use_rii=args.rii,
            use_fobbe=args.fobbe is not None,
            use_legal_commons=args.legal_commons,
            use_dip=args.dip,
            use_gesp=args.gesp,
        )
    if args.train:
        models = [m for m in ["lr", "rf", "gbert"] if getattr(args, m)]
        train(one_class=args.one_class, models=models or None,
              resume=args.resume, subsample=args.subsample)
    if args.evaluate:
        evaluate(one_class=args.one_class)
    if args.cross_validate:
        cross_validate()
    if args.serve:
        serve()

    if args.all:
        logger.info("Starting full pipeline...")
        setup_environment()
        mine(
            use_openlegaldata=args.openlegaldata,
            use_rii=args.rii,
            fobbe_datasets=args.fobbe,
            use_legal_commons=args.legal_commons,
            use_dip=args.dip,
            use_gesp=args.gesp,
        )
        generate_ai(args.models, args.temps, args.device, args.count)
        preprocess(
            use_openlegaldata=args.openlegaldata,
            use_rii=args.rii,
            use_fobbe=args.fobbe is not None,
            use_legal_commons=args.legal_commons,
            use_dip=args.dip,
            use_gesp=args.gesp,
        )
        train(one_class=args.one_class)
        evaluate(one_class=args.one_class)

    has_input = args.text or args.file
    if args.predict is not None or has_input:
        predict(args)

    if not any(
        [
            args.setup,
            args.mine,
            args.generate,
            args.preprocess,
            args.train,
            args.evaluate,
            args.cross_validate,
            args.serve,
            args.all,
            args.list_models,
            args.sources,
            args.predict is not None,
            has_input,
            args.openlegaldata,
            args.rii,
            args.fobbe is not None,
            args.legal_commons,
            args.dip,
            args.gesp,
            args.one_class,
            args.resume,
            args.subsample,
        ]
    ):
        parser.print_help()


if __name__ == "__main__":
    main()
