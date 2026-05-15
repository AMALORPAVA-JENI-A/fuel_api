"""
Model loader — loads the trained Random Forest model once at startup
and keeps it in memory for fast inference.
"""
import joblib
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from functools import lru_cache
from app.config import settings

logger = logging.getLogger(__name__)

# Feature list — must match training exactly
FEATURES = [
    "cylinders", "displacement", "horsepower", "weight",
    "acceleration", "model_year", "origin",
    "power_to_weight", "displacement_per_cyl", "weight_x_displacement",
    "hp_per_cylinder", "log_weight", "log_displacement", "post_oil_crisis",
]


def engineer_features(
    cylinders: int,
    displacement: float,
    horsepower: float,
    weight: float,
    acceleration: float,
    model_year: int,
    origin: int,
) -> dict:
    """
    Reproduce the exact feature engineering used during training.
    Returns a dict with all 14 model features.
    """
    return {
        "cylinders":             cylinders,
        "displacement":          displacement,
        "horsepower":            horsepower,
        "weight":                weight,
        "acceleration":          acceleration,
        "model_year":            model_year,
        "origin":                origin,
        "power_to_weight":       horsepower / weight,
        "displacement_per_cyl":  displacement / cylinders,
        "weight_x_displacement": weight * displacement,
        "hp_per_cylinder":       horsepower / cylinders,
        "log_weight":            float(np.log(weight)),
        "log_displacement":      float(np.log(displacement)),
        "post_oil_crisis":       int(model_year >= 74),
    }


@lru_cache(maxsize=1)
def load_model():
    """Load and cache the trained model (loaded once at startup)."""
    model_path = Path(settings.model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. "
            "Please run train_model.py first."
        )
    logger.info(f"Loading model from {model_path}")
    model = joblib.load(model_path)
    logger.info("Model loaded successfully.")
    return model


@lru_cache(maxsize=1)
def load_meta() -> dict:
    """Load model metadata (feature ranges, metrics)."""
    meta_path = Path(settings.meta_path)
    if not meta_path.exists():
        return {}
    with open(meta_path) as f:
        return json.load(f)


def predict_single(
    cylinders: int,
    displacement: float,
    horsepower: float,
    weight: float,
    acceleration: float,
    model_year: int,
    origin: int,
) -> float:
    """Run inference for a single vehicle. Returns predicted MPG."""
    model   = load_model()
    feat    = engineer_features(cylinders, displacement, horsepower,
                                weight, acceleration, model_year, origin)
    X       = pd.DataFrame([feat])[FEATURES]
    result  = model.predict(X)[0]
    return round(float(result), 2)


def predict_batch(vehicles: list[dict]) -> list[float]:
    """Run inference for a list of vehicle dicts. Returns list of MPG values."""
    model  = load_model()
    rows   = [
        engineer_features(
            v["cylinders"], v["displacement"], v["horsepower"],
            v["weight"], v["acceleration"], v["model_year"], v["origin"]
        )
        for v in vehicles
    ]
    X      = pd.DataFrame(rows)[FEATURES]
    preds  = model.predict(X)
    return [round(float(p), 2) for p in preds]
