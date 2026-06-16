"""Pydantic schemas for the FastAPI service.

The request model is built dynamically from the canonical raw-input columns so
it always stays in sync with the dataset schema, while still producing fully
typed OpenAPI/Swagger documentation with a realistic example.
"""

from __future__ import annotations

from typing import Dict

from pydantic import BaseModel, Field, create_model

from src.inference.predictor import RAW_INPUT_COLUMNS

# A representative (genuine-looking) example transaction for Swagger docs.
_EXAMPLE_TRANSACTION: Dict[str, float] = {
    "Time": 40000.0,
    "Amount": 149.62,
    **{
        f"V{i}": round(val, 5)
        for i, val in enumerate(
            [
                -1.359807, -0.072781, 2.536347, 1.378155, -0.338321, 0.462388,
                0.239599, 0.098698, 0.363787, 0.090794, -0.551600, -0.617801,
                -0.991390, -0.311169, 1.468177, -0.470401, 0.207971, 0.025791,
                0.403993, 0.251412, -0.018307, 0.277838, -0.110474, 0.066928,
                0.128539, -0.189115, 0.133558, -0.021053,
            ],
            start=1,
        )
    },
}

# Build the request model with one float field per raw input column.
_field_definitions = {
    col: (
        float,
        Field(
            ...,
            description=(
                "Seconds elapsed since the first transaction"
                if col == "Time"
                else "Transaction amount"
                if col == "Amount"
                else f"Anonymised PCA component {col}"
            ),
        ),
    )
    for col in RAW_INPUT_COLUMNS
}

TransactionRequest = create_model(  # type: ignore[call-overload]
    "TransactionRequest",
    __base__=BaseModel,
    **_field_definitions,
)
TransactionRequest.model_config = {
    "json_schema_extra": {"example": _EXAMPLE_TRANSACTION}
}


class PredictionResponse(BaseModel):
    """Response body returned by ``POST /predict``."""

    fraud_probability: float = Field(
        ..., ge=0.0, le=1.0, description="Predicted probability of fraud."
    )
    is_fraud: bool = Field(..., description="Decision at the model's threshold.")
    threshold: float = Field(..., description="Decision threshold applied.")
    model_name: str = Field(..., description="Name of the deployed model.")
    model_version: str = Field(..., description="Version of the deployed model.")

    model_config = {
        "protected_namespaces": (),
        "json_schema_extra": {
            "example": {
                "fraud_probability": 0.0123,
                "is_fraud": False,
                "threshold": 0.5,
                "model_name": "xgboost",
                "model_version": "20260101_120000",
            }
        },
    }


class HealthResponse(BaseModel):
    """Response body returned by ``GET /health``."""

    status: str = Field(..., description="Service status.")
    model_loaded: bool = Field(..., description="Whether a model is loaded.")
    model_name: str = Field(..., description="Loaded model name, if any.")
    model_version: str = Field(..., description="Loaded model version, if any.")

    model_config = {"protected_namespaces": ()}
