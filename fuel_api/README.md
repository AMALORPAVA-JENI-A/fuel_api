# 🚗 Fuel Efficiency Prediction API

A production-style **FastAPI** REST API that predicts vehicle fuel efficiency (MPG)
using a tuned **Random Forest** model (R² = 0.888, MAE ≈ 2.0 MPG).

---

## 📁 Project Structure

```
fuel_api/
├── app/
│   ├── main.py          # FastAPI app, middleware, routers
│   ├── config.py        # Settings (env-var driven)
│   ├── model.py         # Model loader + feature engineering
│   ├── schemas.py       # Pydantic request/response schemas
│   └── routers/
│       ├── predict.py   # POST /api/v1/predict  (single + batch)
│       └── health.py    # GET  /health  /ready
├── tests/
│   └── test_api.py      # 20+ unit & integration tests
├── train_model.py       # Train & save the model
├── fuel_model.pkl       # Serialized trained model
├── model_meta.json      # Model metrics & feature ranges
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## ⚙️ Setup & Run (Local)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model (generates fuel_model.pkl)
```bash
python train_model.py --data autos_mpg.csv
```

### 3. Start the API
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Open the UI (no coding required!)
```
http://localhost:8000/           ← Interactive web UI for everyone
```

### 5. Open API / developer docs
```
http://localhost:8000/docs       ← Swagger UI (try endpoints live)
http://localhost:8000/redoc      ← ReDoc alternative
```

---

## 🐳 Run with Docker

```bash
# Build image
docker build -t fuel-api:latest .

# Run container
docker run -d -p 8000:8000 --name fuel-api fuel-api:latest

# Check logs
docker logs fuel-api

# Stop
docker stop fuel-api
```

---

## 🔌 API Endpoints

| Method | Endpoint                   | Description                        |
|--------|----------------------------|------------------------------------|
| GET    | `/`                        | Interactive web UI (no code needed)|
| GET    | `/ui`                      | Same UI (alternate URL)            |
| GET    | `/health`                  | Status + model metrics             |
| GET    | `/ready`                   | Readiness probe (Kubernetes)       |
| POST   | `/api/v1/predict`          | Predict MPG for one vehicle        |
| POST   | `/api/v1/predict/batch`    | Predict MPG for up to 100 vehicles |
| GET    | `/api/v1/predict/example`  | Example request payloads           |
| GET    | `/docs`                    | Swagger interactive documentation  |

---

## 📨 Example Requests

### Single Vehicle
```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "cylinders":    4,
    "displacement": 140.0,
    "horsepower":   90.0,
    "weight":       2500.0,
    "acceleration": 15.5,
    "model_year":   80,
    "origin":       3,
    "car_name":     "Toyota Corolla"
  }'
```

**Response:**
```json
{
  "predicted_mpg": 31.45,
  "efficiency_category": "High 🟡",
  "car_name": "Toyota Corolla",
  "model_version": "1.0.0-rf-tuned",
  "inputs_received": { ... }
}
```

### Batch Prediction
```bash
curl -X POST http://localhost:8000/api/v1/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "vehicles": [
      {"cylinders": 4, "displacement": 98,  "horsepower": 70,  "weight": 2200, "acceleration": 17.5, "model_year": 82, "origin": 3, "car_name": "Honda Civic"},
      {"cylinders": 8, "displacement": 390, "horsepower": 190, "weight": 4200, "acceleration": 12.0, "model_year": 70, "origin": 1, "car_name": "Ford Mustang"}
    ]
  }'
```

### Health Check
```bash
curl http://localhost:8000/health
```

---

## 🧪 Run Tests

```bash
pytest tests/ -v
```

Expected: **20+ tests**, all passing.

---

## 📐 Input Field Reference

| Field         | Type  | Range       | Description                          |
|---------------|-------|-------------|--------------------------------------|
| cylinders     | int   | 3–12        | Number of engine cylinders           |
| displacement  | float | 0–500       | Engine displacement (cubic inches)   |
| horsepower    | float | 0–600       | Engine horsepower                    |
| weight        | float | 500–8000    | Vehicle weight (pounds)              |
| acceleration  | float | 0–30        | 0-to-speed time (seconds)            |
| model_year    | int   | 70–82       | Year (70 = 1970, 82 = 1982)          |
| origin        | int   | 1, 2, or 3  | 1=USA, 2=Europe, 3=Japan             |
| car_name      | str   | optional    | Label only, not used in prediction   |

---

## ⚡ Efficiency Categories

| MPG Range | Category     |
|-----------|--------------|
| ≥ 35      | Very High 🟢 |
| 25–34     | High 🟡      |
| 18–24     | Medium 🟠    |
| < 18      | Low 🔴       |

---

## 🏭 Production Checklist

- [ ] Set `CORS` origins to specific domains (not `*`)
- [ ] Add API key authentication (`APIKeyHeader`)
- [ ] Use `gunicorn` with multiple `uvicorn` workers
- [ ] Set up logging to external service (Datadog, CloudWatch)
- [ ] Add rate limiting (`slowapi`)
- [ ] Monitor with Prometheus + Grafana
- [ ] Set up model drift detection
- [ ] Configure auto-retraining pipeline

---

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| R²     | 0.888 |
| MAE    | ~2.0 MPG |
| RMSE   | ~2.4 MPG |
| CV R²  | 0.877 ± 0.024 |

Algorithm: **Random Forest** (500 trees, max_depth=20)  
Training data: Auto MPG dataset (385 vehicles, 1970–1982)
