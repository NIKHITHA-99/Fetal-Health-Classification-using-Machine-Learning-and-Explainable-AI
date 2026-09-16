"""Prediction endpoints."""

from fastapi import APIRouter, Request

from schemas import (
    BatchRequest,
    BatchResponse,
    CTGFeatures,
    PredictResponse,
    features_to_row,
)

router = APIRouter(tags=["predict"])


@router.post("/predict", response_model=PredictResponse)
def predict(features: CTGFeatures, request: Request) -> PredictResponse:
    """Predict fetal health for a single CTG reading, with SHAP for the predicted class."""
    engine = request.app.state.engine
    result = engine.predict_one(features_to_row(features))
    return PredictResponse(**result)


@router.post("/predict/batch", response_model=BatchResponse)
def predict_batch(payload: BatchRequest, request: Request) -> BatchResponse:
    """Predict for up to 500 CTG readings and summarise counts per class (no SHAP)."""
    engine = request.app.state.engine
    rows = [features_to_row(s) for s in payload.samples]
    result = engine.predict_batch(rows)
    return BatchResponse(**result)
