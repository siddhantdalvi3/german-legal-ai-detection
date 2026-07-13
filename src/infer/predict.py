import json
import logging
from pathlib import Path

from src.config import (
    CLASSIFIER_THRESHOLDS,
    DEFAULT_THRESHOLD,
    BERT_MODEL,
    BERT_MAX_LENGTH,
    MODELS_DIR,
    get_device,
)

logger = logging.getLogger(__name__)


class PredictionPipeline:
    def __init__(self, model_type: str = "lr", threshold: float = DEFAULT_THRESHOLD):
        self.model_type = model_type
        self.threshold = threshold
        self.model = None
        self.tokenizer = None
        self._load_model()

    def _load_model(self):
        if self.model_type == "gbert":
            self._load_gbert()
        else:
            self._load_sklearn()

    def _load_sklearn(self):
        from pathlib import Path
        from mlflow.sklearn import load_model

        fallback_exp_ids = {"lr": "6", "rf": "8"}
        exp_id = fallback_exp_ids.get(self.model_type)
        if exp_id:
            models_root = Path("mlruns") / exp_id / "models"
            if models_root.exists():
                candidates = []
                for d in models_root.iterdir():
                    artifact_dir = d / "artifacts"
                    if not (artifact_dir / "MLmodel").exists():
                        continue
                    try:
                        m = load_model(str(artifact_dir))
                        candidates.append((artifact_dir, m))
                    except Exception:
                        continue
                if candidates:
                    for artifact_dir, m in candidates:
                        if hasattr(m, "steps"):
                            self.model = m
                            logger.info(f"Loaded {self.model_type} pipeline from {artifact_dir}")
                            return
                    artifact_dir, self.model = candidates[-1]
                    logger.info(f"Loaded {self.model_type} (no pipeline found) from {artifact_dir}")
                    return

        logger.warning(f"No local model found for {self.model_type}")
        raise RuntimeError(f"Model not found: {self.model_type}")

    def _load_gbert(self):
        import mlflow
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        default_path = MODELS_DIR / f"{self.model_type}_lora"
        if default_path.exists():
            model_path = str(default_path)
        else:
            client = mlflow.tracking.MlflowClient()
            experiment = client.get_experiment_by_name("gbert_lora")
            if not experiment:
                raise RuntimeError("No gbert_lora experiment found")
            runs = client.search_runs(
                experiment.experiment_id,
                order_by=["attributes.start_time DESC"],
                max_results=1,
            )
            if not runs:
                raise RuntimeError("No gbert_lora runs found")
            run_id = runs[0].info.run_id
            model_uri = f"runs:/{run_id}/model"
            model_path = mlflow.artifacts.download_artifacts(
                model_uri, dst_path=str(MODELS_DIR / "gbert_mlflow")
            )

        base = AutoModelForSequenceClassification.from_pretrained(BERT_MODEL)
        self.model = PeftModel.from_pretrained(base, model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path if (Path(model_path) / "tokenizer.json").exists() else BERT_MODEL
        )

        device = get_device()
        self.model.to(device)
        self.model.eval()
        logger.info(f"Loaded gbert model on {device} from {model_path}")

    def predict(self, text: str, threshold: float | None = None) -> dict:
        threshold = threshold if threshold is not None else self.threshold
        if self.model_type == "gbert":
            return self._predict_gbert(text, threshold)
        return self._predict_sklearn(text, threshold)

    def _predict_sklearn(self, text: str, threshold: float | None = None) -> dict:
        y_prob = self.model.predict_proba([text])[0, 1]
        return self._format_prediction(y_prob, threshold or self.threshold)

    def _predict_gbert(self, text: str, threshold: float | None = None) -> dict:
        import torch

        device = next(self.model.parameters()).device
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=BERT_MAX_LENGTH,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
            y_prob = probabilities[0, 1].item()

        return self._format_prediction(y_prob, threshold or self.threshold)

    def _format_prediction(self, y_prob: float, threshold: float) -> dict:
        probs = {}
        for t in CLASSIFIER_THRESHOLDS:
            probs[f"ai_prob_at_{t}"] = float(y_prob)
            probs[f"label_at_{t}"] = "AI" if y_prob >= t else "Human"

        return {
            "label": "AI" if y_prob >= threshold else "Human",
            "confidence": float(y_prob) if y_prob >= threshold else float(1 - y_prob),
            "ai_probability": float(y_prob),
            "human_probability": float(1 - y_prob),
            "threshold_used": threshold,
            **probs,
        }

    def predict_batch(self, texts: list[str]) -> list[dict]:
        return [self.predict(t) for t in texts]


def main():
    import argparse

    parser = argparse.ArgumentParser(description="German AI-Text Detector")
    parser.add_argument("--text", type=str, help="Text to classify")
    parser.add_argument("--file", type=str, help="File with texts (one per line)")
    parser.add_argument(
        "--model", type=str, default="lr",
        choices=["lr", "rf", "gbert"],
        help="Model type (default: lr)",
    )
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD,
        help=f"Classification threshold (default: {DEFAULT_THRESHOLD})",
    )
    args = parser.parse_args()

    pipeline = PredictionPipeline(model_type=args.model, threshold=args.threshold)

    if args.text:
        result = pipeline.predict(args.text)
        print(json.dumps(result, indent=2, ensure_ascii=False))

    elif args.file:
        with open(args.file, encoding="utf-8", errors="replace") as f:
            texts = [line.strip() for line in f if line.strip()]
        results = pipeline.predict_batch(texts)
        for text, result in zip(texts, results):
            print(f"{text[:80]:80s} → {result['label']:5s} (conf={result['confidence']:.3f})")

    else:
        print("Interactive mode. Enter text (Ctrl+D to quit):")
        try:
            while True:
                text = input("> ")
                if text.strip():
                    result = pipeline.predict(text)
                    print(
                        f"  → {result['label']} "
                        f"(confidence: {result['confidence']:.4f}, "
                        f"AI prob: {result['ai_probability']:.4f})"
                    )
        except (EOFError, KeyboardInterrupt):
            print()


if __name__ == "__main__":
    main()
