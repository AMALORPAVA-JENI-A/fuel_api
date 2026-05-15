"""
Pydantic schemas for request & response validation.
FastAPI uses these to auto-validate inputs and generate OpenAPI docs.
"""
from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Optional


class VehicleInput(BaseModel):
    """
    Input schema for a single vehicle prediction request.
    All fields are validated with realistic automotive ranges.
    """
    cylinders: int = Field(
        ..., ge=3, le=12,
        description="Number of engine cylinders (3–12)",
        examples=[4],
    )
    displacement: float = Field(
        ..., gt=0, le=500,
        description="Engine displacement in cubic inches (>0 to 500)",
        examples=[140.0],
    )
    horsepower: float = Field(
        ..., gt=0, le=600,
        description="Engine horsepower (>0 to 600)",
        examples=[90.0],
    )
    weight: float = Field(
        ..., gt=500, le=8000,
        description="Vehicle weight in pounds (500–8000)",
        examples=[2500.0],
    )
    acceleration: float = Field(
        ..., gt=0, le=30,
        description="0-to-speed time in seconds (0–30)",
        examples=[15.5],
    )
    model_year: int = Field(
        ..., ge=70, le=82,
        description="Model year (70–82, representing 1970–1982)",
        examples=[80],
    )
    origin: int = Field(
        ..., ge=1, le=3,
        description="Country of origin: 1=USA, 2=Europe, 3=Japan",
        examples=[3],
    )
    car_name: Optional[str] = Field(
        None,
        description="Optional: vehicle name/identifier (not used in prediction)",
        examples=["Toyota Corolla"],
    )

    @field_validator("displacement")
    @classmethod
    def displacement_positive(cls, v):
        if v <= 0:
            raise ValueError("Displacement must be positive.")
        return v

    @model_validator(mode="after")
    def hp_per_cyl_sanity(self):
        """Warn if horsepower per cylinder is unrealistically high."""
        if self.horsepower / self.cylinders > 150:
            raise ValueError(
                f"Horsepower per cylinder ({self.horsepower/self.cylinders:.1f}) "
                "is unrealistically high. Please check your inputs."
            )
        return self

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "cylinders": 4,
                    "displacement": 140.0,
                    "horsepower": 90.0,
                    "weight": 2500.0,
                    "acceleration": 15.5,
                    "model_year": 80,
                    "origin": 3,
                    "car_name": "Toyota Corolla",
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    """Response schema for a single prediction."""
    predicted_mpg: float = Field(..., description="Predicted fuel efficiency in MPG")
    efficiency_category: str  = Field(..., description="Low / Medium / High / Very High")
    car_name: Optional[str]   = Field(None, description="Vehicle name if provided")
    model_version: str        = Field(..., description="Model version used")
    inputs_received: dict     = Field(..., description="Echo of validated input values")


class BatchVehicleInput(BaseModel):
    """Request schema for batch prediction."""
    vehicles: list[VehicleInput] = Field(
        ...,
        description="List of vehicles to predict (max 100)",
        min_length=1,
        max_length=100,
    )


class BatchPredictionResponse(BaseModel):
    """Response schema for batch prediction."""
    predictions: list[dict]  = Field(..., description="List of prediction results")
    total:       int          = Field(..., description="Number of vehicles processed")
    model_version: str        = Field(..., description="Model version used")


class HealthResponse(BaseModel):
    """Health check response schema."""
    status:        str  = Field(..., description="ok or degraded")
    model_loaded:  bool = Field(..., description="Whether model is in memory")
    model_r2:      float= Field(..., description="Model R² on test set")
    model_mae:     float= Field(..., description="Model MAE on test set (MPG)")
    api_version:   str  = Field(..., description="API version")


def mpg_category(mpg: float) -> str:
    """Classify MPG into human-readable efficiency tier."""
    if   mpg >= 35: return "Very High 🟢"
    elif mpg >= 25: return "High 🟡"
    elif mpg >= 18: return "Medium 🟠"
    else:           return "Low 🔴"
