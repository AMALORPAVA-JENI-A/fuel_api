"""
Prediction endpoints:
  POST /api/v1/predict        — single vehicle
  POST /api/v1/predict/batch  — batch (up to 100 vehicles)
  GET  /api/v1/predict/example — example payload
"""
import logging
from fastapi import APIRouter, HTTPException

from app.schemas import (
    VehicleInput, PredictionResponse,
    BatchVehicleInput, BatchPredictionResponse,
    mpg_category,
)
from app.model import predict_single, predict_batch, load_meta

logger = logging.getLogger(__name__)
router = APIRouter()

MODEL_VERSION = "1.0.0-rf-tuned"


# ── Single prediction ─────────────────────────────────────────────────────────
@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict MPG for a single vehicle",
    description="""
Submit a vehicle's engineering specifications and receive a predicted
fuel efficiency (MPG) value.

**Origin codes:**  1 = USA  |  2 = Europe  |  3 = Japan

**Model year:**  70–82  (represents 1970–1982)
    """,
)
def predict_mpg(vehicle: VehicleInput) -> PredictionResponse:
    try:
        mpg = predict_single(
            cylinders    = vehicle.cylinders,
            displacement = vehicle.displacement,
            horsepower   = vehicle.horsepower,
            weight       = vehicle.weight,
            acceleration = vehicle.acceleration,
            model_year   = vehicle.model_year,
            origin       = vehicle.origin,
        )
        logger.info(f"Prediction: {mpg} MPG | {vehicle.car_name or 'unnamed'}")
        return PredictionResponse(
            predicted_mpg        = mpg,
            efficiency_category  = mpg_category(mpg),
            car_name             = vehicle.car_name,
            model_version        = MODEL_VERSION,
            inputs_received      = vehicle.model_dump(exclude={"car_name"}),
        )
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


# ── Batch prediction ──────────────────────────────────────────────────────────
@router.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    summary="Predict MPG for multiple vehicles",
    description="Submit a list of up to **100 vehicles** and receive predictions for all in one call.",
)
def predict_batch_endpoint(payload: BatchVehicleInput) -> BatchPredictionResponse:
    try:
        vehicle_dicts = [v.model_dump() for v in payload.vehicles]
        mpg_values    = predict_batch(vehicle_dicts)

        predictions = [
            {
                "car_name":            v.car_name or f"Vehicle {i+1}",
                "predicted_mpg":       mpg,
                "efficiency_category": mpg_category(mpg),
                "inputs":              vehicle_dicts[i],
            }
            for i, (v, mpg) in enumerate(zip(payload.vehicles, mpg_values))
        ]
        logger.info(f"Batch prediction: {len(predictions)} vehicles processed.")
        return BatchPredictionResponse(
            predictions   = predictions,
            total         = len(predictions),
            model_version = MODEL_VERSION,
        )
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


# ── Example payload ───────────────────────────────────────────────────────────
@router.get(
    "/predict/example",
    summary="Get an example request payload",
    description="Returns a ready-to-use example request body for the predict endpoint.",
)
def example_payload():
    return {
        "description": "Example vehicles to copy-paste into /api/v1/predict or /api/v1/predict/batch",
        "single_vehicle_example": {
            "cylinders":    4,
            "displacement": 140.0,
            "horsepower":   90.0,
            "weight":       2500.0,
            "acceleration": 15.5,
            "model_year":   80,
            "origin":       3,
            "car_name":     "Toyota Corolla",
        },
        "batch_example": {
            "vehicles": [
                {"cylinders": 4, "displacement": 98,  "horsepower": 70,  "weight": 2200, "acceleration": 17.5, "model_year": 82, "origin": 3, "car_name": "Honda Civic"},
                {"cylinders": 6, "displacement": 225, "horsepower": 110, "weight": 3100, "acceleration": 17.0, "model_year": 76, "origin": 1, "car_name": "Dodge Aspen"},
                {"cylinders": 4, "displacement": 121, "horsepower": 115, "weight": 2700, "acceleration": 15.0, "model_year": 80, "origin": 2, "car_name": "VW Dasher"},
            ]
        },
        "origin_codes": {"1": "USA", "2": "Europe", "3": "Japan"},
        "model_year_range": "70–82 (1970–1982)",
    }
