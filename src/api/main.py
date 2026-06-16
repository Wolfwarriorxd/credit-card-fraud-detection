"""FastAPI application exposing the fraud detection model.

Endpoints
---------
``GET  /health``   Liveness/readiness probe with model status.
``POST /predict``  Score a single transaction.

The model is loaded once at startup via the lifespan handler. If no model is
available the service still starts (and reports it via ``/health``) so that the
container is never wedged in a crash loop during deployment.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import HealthResponse, PredictionResponse, TransactionRequest
from src.inference.predictor import get_predictor
from src.utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model at startup; degrade gracefully if unavailable."""
    predictor = get_predictor()
    try:
        predictor.load()
        logger.info("Model loaded and ready to serve.")
    except FileNotFoundError as exc:
        logger.warning("Starting without a model: %s", exc)
    yield
    logger.info("API shutting down.")


app = FastAPI(
    title="Credit Card Fraud Detection API",
    description=(
        "Production-grade REST API that scores credit-card transactions for "
        "fraud using a gradient-boosted model trained on the public ULB dataset."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
async def root() -> dict:
    return {"message": "Credit Card Fraud Detection API. See /docs for usage."}


@app.get("/health", response_model=HealthResponse, tags=["monitoring"])
async def health() -> HealthResponse:
    """Report service health and whether a model is currently loaded."""
    predictor = get_predictor()
    if predictor.is_loaded:
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_name=predictor.model_name,
            model_version=predictor.version,
        )
    return HealthResponse(
        status="degraded",
        model_loaded=False,
        model_name="none",
        model_version="none",
    )


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
async def predict(transaction: TransactionRequest) -> PredictionResponse:
    """Score a single transaction and return its fraud probability."""
    predictor = get_predictor()
    if not predictor.is_loaded:
        try:
            predictor.load()
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            )
    try:
        result = predictor.predict(transaction.model_dump())
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        )
    return PredictionResponse(**result)
