"""
Fuel Efficiency Prediction API
================================
A production-style FastAPI application that serves the trained
Random Forest model for predicting vehicle fuel efficiency (MPG).

Run with:
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

UI available at:
    http://localhost:8000/

API docs at:
    http://localhost:8000/docs
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import time
import logging
from pathlib import Path

from app.routers import predict, health
from app.config import settings

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── App initialisation ────────────────────────────────────────────────────────
app = FastAPI(
    title="Fuel Efficiency Prediction API",
    description="""
## 🚗 Automotive Fuel Efficiency Predictor

Predict a vehicle's **fuel efficiency (MPG)** from its engineering specifications
using a tuned **Random Forest** model (R² = 0.888).

### Features
- Interactive web UI at [/ui](/ui)
- Single vehicle prediction
- Batch prediction (up to 100 vehicles)
- Health & readiness endpoints
- Full input validation with clear error messages
- Request latency tracking

### Model Info
- **Algorithm**: Random Forest Regressor (500 trees)
- **R² Score**: 0.888
- **MAE**: ~2.0 MPG
- **Training data**: Auto MPG dataset (385 vehicles, 1970–1982)
    """,
    version="1.0.0",
    contact={"name": "Automotive Insights Team"},
    license_info={"name": "MIT"},
)

# ── Static files (UI) ─────────────────────────────────────────────────────────
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request timing middleware ─────────────────────────────────────────────────
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start    = time.time()
    response = await call_next(request)
    duration = round((time.time() - start) * 1000, 2)
    response.headers["X-Process-Time-Ms"] = str(duration)
    logger.info(
        f"{request.method} {request.url.path} "
        f"— {response.status_code} ({duration}ms)"
    )
    return response

# ── Global exception handler ──────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error on {request.url.path}: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Please try again later."},
    )

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(health.router,  tags=["Health"])
app.include_router(predict.router, tags=["Predictions"], prefix="/api/v1")

# ── UI route — serves the interactive web interface ───────────────────────────
@app.get("/ui", tags=["UI"], summary="Interactive web interface",
         include_in_schema=False)
@app.get("/",   tags=["UI"], summary="Interactive web interface",
         include_in_schema=False)
def serve_ui():
    """
    Serves the interactive Fuel Efficiency Predictor UI.
    Open this in any browser — no coding or JSON required.
    """
    index = STATIC_DIR / "index.html"
    if not index.exists():
        raise HTTPException(
            status_code=404,
            detail="UI not found. Make sure static/index.html exists.",
        )
    return FileResponse(str(index), media_type="text/html")
