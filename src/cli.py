import argparse

from src.config import AVAILABLE_TRANSFORMER_MODELS
from src.utils.mining import logger


def dispatch():
    from src.main import mine, generate_ai, preprocess, train, evaluate, cross_validate, predict, serve
    from src.utils.env import setup_environment

    parser = argparse.ArgumentParser(description="German AI-Text Detector Pipeline")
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
    parser.add_argument("--force-rebuild", action="store_true", help="Force rebuild dataset from scratch (skip sentence cache)")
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
        "--gbert", action="store_true", help="Train transformer model (only with --train)"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume transformer training from latest checkpoint (only with --train)"
    )
    parser.add_argument(
        "--subsample", type=int, default=None,
        help="Subsample N training sentences for transformer (only with --train)"
    )
    parser.add_argument(
        "--model-name", type=str, default=None,
        choices=list(AVAILABLE_TRANSFORMER_MODELS.keys()),
        help="Transformer model to train (default: gbert). Choices: " +
        ", ".join(f"{k} ({v})" for k, v in AVAILABLE_TRANSFORMER_MODELS.items())
    )
    parser.add_argument(
        "--one-class",
        action="store_true",
        help="Train one-class models (OC-SVM, Isolation Forest) on human data only",
    )
    parser.add_argument("--evaluate", action="store_true", help="Evaluate all models")
    parser.add_argument(
        "--ensemble",
        action="store_true",
        help="Evaluate LR+GBERT ensemble (gating: LR gatekeeper, GBERT for uncertain)",
    )
    parser.add_argument(
        "--cross-validate",
        action="store_true",
        help="Leave-one-out cross-validation by model family",
    )
    parser.add_argument("--predict", nargs="?", const=True, help="Make predictions")
    parser.add_argument("--serve", action="store_true", help="Start API server + web UI at http://localhost:8000")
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
            gesp_all=args.gesp_all,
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
            force_rebuild=args.force_rebuild,
        )
    if args.train:
        models = [m for m in ["lr", "rf", "gbert"] if getattr(args, m)]
        if not models and args.model_name:
            models = ["gbert"]
        train(one_class=args.one_class, models=models or None,
              resume=args.resume, subsample=args.subsample,
              model_name=args.model_name)
    if args.evaluate:
        evaluate(one_class=args.one_class)
    if args.ensemble:
        from src.main import ensemble as _ensemble
        _ensemble()
    if args.cross_validate:
        cv_models = [m for m in ["lr", "rf"] if getattr(args, m)]
        cross_validate(models=cv_models or None)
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
            gesp_all=args.gesp_all,
        )
        generate_ai(args.models, args.temps, args.device, args.count)
        preprocess(
            use_openlegaldata=args.openlegaldata,
            use_rii=args.rii,
            use_fobbe=args.fobbe is not None,
            use_legal_commons=args.legal_commons,
            use_dip=args.dip,
            use_gesp=args.gesp,
            force_rebuild=args.force_rebuild,
        )
        models = [m for m in ["lr", "rf", "gbert"] if getattr(args, m)]
        if not models and args.model_name:
            models = ["gbert"]
        train(one_class=args.one_class, models=models or None,
              resume=args.resume, subsample=args.subsample,
              model_name=args.model_name)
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
            args.ensemble,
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
            args.one_class,
            args.resume,
            args.subsample,
            args.force_rebuild,
            args.gesp_all,
        ]
    ):
        parser.print_help()
