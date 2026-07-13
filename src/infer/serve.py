import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.config import DEFAULT_THRESHOLD
from src.infer.predict import PredictionPipeline

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="German AI-Text Detector API")

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _static_index():
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"error": "Frontend not found"}

_pipelines: dict[str, PredictionPipeline] | None = None


VALID_MODELS = {"lr", "rf", "gbert", "ensemble", "all"}


def _get_pipeline(model_type: str) -> PredictionPipeline:
    global _pipelines
    if model_type not in VALID_MODELS:
        raise HTTPException(status_code=400, detail=f"Invalid model: {model_type}. Choose from {sorted(VALID_MODELS)}")
    if _pipelines is None:
        _pipelines = {}
    if model_type not in _pipelines:
        try:
            _pipelines[model_type] = PredictionPipeline(model_type=model_type, threshold=DEFAULT_THRESHOLD)
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"Failed to load model {model_type}: {e}")
    return _pipelines[model_type]


class PredictRequest(BaseModel):
    text: str
    model: str = "lr"
    threshold: float | None = None


class SingleModelResult(BaseModel):
    label: str
    confidence: float
    ai_probability: float
    human_probability: float

class PredictResponse(BaseModel):
    label: str
    confidence: float
    ai_probability: float
    human_probability: float
    model_used: str
    threshold_used: float
    individual_results: dict[str, SingleModelResult] | None = None


ENSEMBLE_LR_THRESHOLD = 0.6
ENSEMBLE_GBERT_THRESHOLD = 0.95


def _predict_ensemble(text: str, threshold: float) -> dict:
    lr = _get_pipeline("lr")
    gbert = _get_pipeline("gbert")
    lr_prob = lr.predict(text, threshold=0.5)["ai_probability"]

    if lr_prob < ENSEMBLE_LR_THRESHOLD:
        ai_prob = lr_prob
    else:
        gbert_prob = gbert.predict(text, threshold=0.5)["ai_probability"]
        ai_prob = gbert_prob if gbert_prob >= ENSEMBLE_GBERT_THRESHOLD else gbert_prob

    label = "AI" if ai_prob >= threshold else "Human"
    return {
        "label": label,
        "confidence": ai_prob if label == "AI" else 1 - ai_prob,
        "ai_probability": ai_prob,
        "human_probability": 1 - ai_prob,
        "threshold_used": threshold,
        "model_used": "ensemble",
    }


@app.on_event("startup")
def on_startup():
    logger.info("Starting German AI-Text Detector API")
    for m in ["lr", "rf", "gbert"]:
        try:
            _get_pipeline(m)
            logger.info(f"  {m}: loaded")
        except Exception as e:
            logger.warning(f"  {m}: failed ({e})")
    logger.info(f"  Default threshold: {DEFAULT_THRESHOLD}")


@app.get("/")
@app.get("/index.html")
def index():
    return _static_index()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    logger.info(f"Predict request: model={req.model}, text_len={len(req.text)}")
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    threshold = req.threshold if req.threshold is not None else DEFAULT_THRESHOLD

    if req.model == "ensemble":
        result = _predict_ensemble(req.text, threshold)
        return PredictResponse(**result)

    if req.model == "all":
        individual = {}
        for m in ["lr", "rf", "gbert"]:
            try:
                p = _get_pipeline(m)
                r = p.predict(req.text, threshold=threshold)
                individual[m] = SingleModelResult(
                    label=r["label"],
                    confidence=r["confidence"],
                    ai_probability=r["ai_probability"],
                    human_probability=r["human_probability"],
                )
            except Exception as e:
                individual[m] = SingleModelResult(label="Error", confidence=0, ai_probability=0, human_probability=0)

        all_probs = [v.ai_probability for v in individual.values() if v.label != "Error"]
        avg_prob = sum(all_probs) / len(all_probs) if all_probs else 0
        label = "AI" if avg_prob >= threshold else "Human"

        return PredictResponse(
            label=label,
            confidence=avg_prob if label == "AI" else 1 - avg_prob,
            ai_probability=avg_prob,
            human_probability=1 - avg_prob,
            model_used="all",
            threshold_used=threshold,
            individual_results=individual,
        )

    pipeline = _get_pipeline(req.model)
    result = pipeline.predict(req.text, threshold=threshold)
    logger.info(f"Predict result: {result['label']} (confidence={result['confidence']:.4f})")

    return PredictResponse(
        label=result["label"],
        confidence=result["confidence"],
        ai_probability=result["ai_probability"],
        human_probability=result["human_probability"],
        model_used=req.model,
        threshold_used=result["threshold_used"],
    )
