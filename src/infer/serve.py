import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.config import DEFAULT_THRESHOLD
from src.infer.predict import PredictionPipeline

logger = logging.getLogger(__name__)

app = FastAPI(title="German AI-Text Detector API")

_pipelines: dict[str, PredictionPipeline] | None = None


def _get_pipeline(model_type: str) -> PredictionPipeline:
    global _pipelines
    if _pipelines is None:
        _pipelines = {
            "lr": PredictionPipeline(model_type="lr", threshold=DEFAULT_THRESHOLD),
            "rf": PredictionPipeline(model_type="rf", threshold=DEFAULT_THRESHOLD),
            "gbert": PredictionPipeline(model_type="gbert", threshold=DEFAULT_THRESHOLD),
        }
    return _pipelines[model_type]


class PredictRequest(BaseModel):
    text: str
    model: str = "lr"
    threshold: float | None = None


class PredictResponse(BaseModel):
    label: str
    confidence: float
    ai_probability: float
    human_probability: float
    model_used: str
    threshold_used: float


@app.on_event("startup")
def on_startup():
    logger.info("Starting German AI-Text Detector API")
    try:
        _get_pipeline("lr")
        logger.info("  LR pipeline: loaded")
    except Exception as e:
        logger.warning(f"  LR pipeline: failed ({e})")
    try:
        _get_pipeline("rf")
        logger.info("  RF pipeline: loaded")
    except Exception as e:
        logger.warning(f"  RF pipeline: failed ({e})")
    try:
        _get_pipeline("gbert")
        logger.info("  GBERT pipeline: loaded")
    except Exception as e:
        logger.warning(f"  GBERT pipeline: failed ({e})")
    logger.info(f"  Default threshold: {DEFAULT_THRESHOLD}")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    logger.info(f"Predict request: model={req.model}, text_len={len(req.text)}")
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    pipeline = _get_pipeline(req.model)
    result = pipeline.predict(req.text)
    logger.info(f"Predict result: {result['label']} (confidence={result['confidence']:.4f})")

    return PredictResponse(
        label=result["label"],
        confidence=result["confidence"],
        ai_probability=result["ai_probability"],
        human_probability=result["human_probability"],
        model_used=req.model,
        threshold_used=result["threshold_used"],
    )
