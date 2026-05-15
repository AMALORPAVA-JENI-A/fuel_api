"""
Health & readiness endpoints.
  GET /health   — liveness check (is the API running?)
  GET /ready    — readiness check (is the model loaded?)
"""
import logging
from fastapi import APIRouter, HTTPException
from app.schemas import HealthResponse
from app.model import load_model, load_meta

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Returns API status and model metadata. Use this to verify the service is running.",
)
def health_check() -> HealthResponse:
    try:
        model = load_model()
        meta  = load_meta()
        return HealthResponse(
            status       = "ok",
            model_loaded = model is not None,
            model_r2     = meta.get("train_r2",  0.888),
            model_mae    = meta.get("train_mae", 2.007),
            api_version  = "1.0.0",
        )
    except FileNotFoundError as e:
        logger.error(f"Health check failed — model not found: {e}")
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"Health check error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/ready",
    summary="Readiness check",
    description="Kubernetes-style readiness probe. Returns 200 if ready to serve traffic.",
)
def readiness_check():
    try:
        load_model()   # will raise if model file is missing
        return {"ready": True, "message": "Model loaded and ready to serve predictions."}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Not ready: {str(e)}")
