"""
tests/test_api.py
=================
Unit & integration tests for the Fuel Efficiency Prediction API.
Run with:
    pytest tests/ -v
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from fastapi.testclient import TestClient

# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def client():
    from app.main import app
    return TestClient(app)


VALID_VEHICLE = {
    "cylinders":    4,
    "displacement": 140.0,
    "horsepower":   90.0,
    "weight":       2500.0,
    "acceleration": 15.5,
    "model_year":   80,
    "origin":       3,
    "car_name":     "Test Car",
}


# ── Root ──────────────────────────────────────────────────────────────────────
class TestRoot:
    def test_root_returns_200(self, client):
        r = client.get("/")
        assert r.status_code == 200

    def test_root_contains_endpoints(self, client):
        data = client.get("/").json()
        assert "predict" in data
        assert "health"  in data
        assert "docs"    in data


# ── Health ────────────────────────────────────────────────────────────────────
class TestHealth:
    def test_health_ok(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"]       == "ok"
        assert data["model_loaded"] is True
        assert 0 < data["model_r2"] <= 1.0

    def test_ready_ok(self, client):
        r = client.get("/ready")
        assert r.status_code == 200
        assert r.json()["ready"] is True


# ── Single prediction ─────────────────────────────────────────────────────────
class TestPredict:
    def test_valid_prediction_returns_200(self, client):
        r = client.post("/api/v1/predict", json=VALID_VEHICLE)
        assert r.status_code == 200

    def test_prediction_has_mpg_field(self, client):
        r    = client.post("/api/v1/predict", json=VALID_VEHICLE)
        data = r.json()
        assert "predicted_mpg"       in data
        assert "efficiency_category" in data
        assert "model_version"       in data

    def test_prediction_is_positive(self, client):
        r   = client.post("/api/v1/predict", json=VALID_VEHICLE)
        mpg = r.json()["predicted_mpg"]
        assert mpg > 0

    def test_prediction_in_realistic_range(self, client):
        r   = client.post("/api/v1/predict", json=VALID_VEHICLE)
        mpg = r.json()["predicted_mpg"]
        assert 5 <= mpg <= 60, f"MPG {mpg} outside realistic range"

    def test_heavy_us_v8_gets_low_mpg(self, client):
        heavy = {**VALID_VEHICLE, "cylinders": 8, "displacement": 390,
                 "horsepower": 190, "weight": 4200, "origin": 1}
        r   = client.post("/api/v1/predict", json=heavy)
        mpg = r.json()["predicted_mpg"]
        assert mpg < 20, f"Expected low MPG for heavy V8, got {mpg}"

    def test_light_japanese_gets_high_mpg(self, client):
        light = {**VALID_VEHICLE, "cylinders": 4, "displacement": 85,
                 "horsepower": 65, "weight": 1850, "origin": 3, "model_year": 82}
        r   = client.post("/api/v1/predict", json=light)
        mpg = r.json()["predicted_mpg"]
        assert mpg > 25, f"Expected high MPG for light Japanese car, got {mpg}"

    def test_car_name_echoed_in_response(self, client):
        r    = client.post("/api/v1/predict", json=VALID_VEHICLE)
        data = r.json()
        assert data["car_name"] == "Test Car"


# ── Validation errors ─────────────────────────────────────────────────────────
class TestValidation:
    def test_missing_required_field(self, client):
        bad = {k: v for k, v in VALID_VEHICLE.items() if k != "cylinders"}
        r   = client.post("/api/v1/predict", json=bad)
        assert r.status_code == 422

    def test_cylinders_out_of_range(self, client):
        r = client.post("/api/v1/predict", json={**VALID_VEHICLE, "cylinders": 20})
        assert r.status_code == 422

    def test_invalid_origin_code(self, client):
        r = client.post("/api/v1/predict", json={**VALID_VEHICLE, "origin": 5})
        assert r.status_code == 422

    def test_negative_horsepower(self, client):
        r = client.post("/api/v1/predict", json={**VALID_VEHICLE, "horsepower": -50})
        assert r.status_code == 422

    def test_model_year_out_of_range(self, client):
        r = client.post("/api/v1/predict", json={**VALID_VEHICLE, "model_year": 99})
        assert r.status_code == 422


# ── Batch prediction ──────────────────────────────────────────────────────────
class TestBatch:
    def test_batch_two_vehicles(self, client):
        payload = {"vehicles": [VALID_VEHICLE, {**VALID_VEHICLE, "cylinders": 8,
                                                 "displacement": 350, "horsepower": 160,
                                                 "weight": 3900, "origin": 1}]}
        r    = client.post("/api/v1/predict/batch", json=payload)
        assert r.status_code == 200
        data = r.json()
        assert data["total"] == 2
        assert len(data["predictions"]) == 2

    def test_batch_all_mpg_positive(self, client):
        payload = {"vehicles": [VALID_VEHICLE, VALID_VEHICLE]}
        r    = client.post("/api/v1/predict/batch", json=payload)
        preds = r.json()["predictions"]
        for p in preds:
            assert p["predicted_mpg"] > 0

    def test_batch_empty_list_rejected(self, client):
        r = client.post("/api/v1/predict/batch", json={"vehicles": []})
        assert r.status_code == 422


# ── Example endpoint ──────────────────────────────────────────────────────────
class TestExample:
    def test_example_returns_200(self, client):
        r = client.get("/api/v1/predict/example")
        assert r.status_code == 200

    def test_example_has_expected_keys(self, client):
        data = client.get("/api/v1/predict/example").json()
        assert "single_vehicle_example" in data
        assert "batch_example"          in data
        assert "origin_codes"           in data
