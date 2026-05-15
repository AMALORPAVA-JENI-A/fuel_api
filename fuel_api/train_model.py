"""
train_model.py
==============
Trains the Random Forest model and saves it as fuel_model.pkl.
Run this once before starting the API:

    python train_model.py --data autos_mpg.csv

The script outputs:
  - fuel_model.pkl   : serialized trained model
  - model_meta.json  : training metrics and feature ranges
"""
import argparse
import json
import logging
import numpy as np
import pandas as pd
import joblib
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

FEATURES = [
    "cylinders", "displacement", "horsepower", "weight",
    "acceleration", "model_year", "origin",
    "power_to_weight", "displacement_per_cyl", "weight_x_displacement",
    "hp_per_cylinder", "log_weight", "log_displacement", "post_oil_crisis",
]


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["horsepower"] = pd.to_numeric(df["horsepower"], errors="coerce")
    df.dropna(subset=["horsepower"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    logger.info(f"Loaded {len(df)} rows after cleaning missing values.")
    return df


def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    num_cols = ["mpg", "cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year"]
    z = np.abs(stats.zscore(df[num_cols]))
    df_clean = df[(z < 3).all(axis=1)].copy()
    logger.info(f"Removed {len(df) - len(df_clean)} outlier rows. Remaining: {len(df_clean)}")
    return df_clean


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["power_to_weight"]       = df["horsepower"] / df["weight"]
    df["displacement_per_cyl"]  = df["displacement"] / df["cylinders"]
    df["weight_x_displacement"] = df["weight"] * df["displacement"]
    df["hp_per_cylinder"]       = df["horsepower"] / df["cylinders"]
    df["log_weight"]            = np.log(df["weight"])
    df["log_displacement"]      = np.log(df["displacement"])
    df["post_oil_crisis"]       = (df["model_year"] >= 74).astype(int)
    logger.info("Feature engineering complete. 14 features ready.")
    return df


def train(data_path: str, output_dir: str = "."):
    # ── Load & prepare ────────────────────────────────────────────────────────
    df = load_and_clean(data_path)
    df = remove_outliers(df)
    df = engineer_features(df)

    X = df[FEATURES]
    y = df["mpg"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    logger.info(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # ── Train ─────────────────────────────────────────────────────────────────
    logger.info("Training Random Forest (n_estimators=500)...")
    model = RandomForestRegressor(
        n_estimators   = 500,
        max_depth      = 20,
        max_features   = "sqrt",
        min_samples_split = 2,
        min_samples_leaf  = 1,
        random_state   = 42,
        n_jobs         = -1,
    )
    model.fit(X_train, y_train)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    preds = model.predict(X_test)
    r2    = r2_score(y_test, preds)
    mae   = mean_absolute_error(y_test, preds)
    rmse  = np.sqrt(mean_squared_error(y_test, preds))

    kf       = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X, y, cv=kf, scoring="r2")

    logger.info(f"Test  R²  = {r2:.4f}")
    logger.info(f"Test  MAE = {mae:.4f} MPG")
    logger.info(f"Test  RMSE= {rmse:.4f} MPG")
    logger.info(f"CV R² = {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── Save model ────────────────────────────────────────────────────────────
    out = Path(output_dir)
    model_path = out / "fuel_model.pkl"
    meta_path  = out / "model_meta.json"

    joblib.dump(model, model_path)
    logger.info(f"Model saved → {model_path}")

    meta = {
        "features":     FEATURES,
        "train_r2":     round(r2, 4),
        "train_mae":    round(mae, 4),
        "train_rmse":   round(rmse, 4),
        "cv_r2_mean":   round(cv_scores.mean(), 4),
        "cv_r2_std":    round(cv_scores.std(), 4),
        "n_estimators": 500,
        "training_rows": len(X_train),
        "test_rows":    len(X_test),
        "feature_ranges": {
            col: {"min": float(X[col].min()), "max": float(X[col].max())}
            for col in ["cylinders", "displacement", "horsepower",
                        "weight", "acceleration", "model_year", "origin"]
        },
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info(f"Metadata saved → {meta_path}")
    return model, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the fuel efficiency model")
    parser.add_argument("--data",   default="autos_mpg.csv", help="Path to CSV dataset")
    parser.add_argument("--output", default=".",             help="Output directory for model files")
    args = parser.parse_args()
    train(args.data, args.output)
