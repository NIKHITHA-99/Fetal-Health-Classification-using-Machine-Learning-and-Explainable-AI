"""Prediction endpoints."""

from fastapi import APIRouter, Request

from schemas import (
    BatchRequest,
    BatchResponse,
    CalibratedPredictResponse,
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


@router.post("/predict/calibrated", response_model=CalibratedPredictResponse)
def predict_calibrated(features: CTGFeatures, request: Request) -> CalibratedPredictResponse:
    """Single-reading prediction with calibrated probabilities and an abstention flag.

    Superset of /api/predict: every field that endpoint returns (including the
    SHAP block) is present, plus the calibrated probabilities, the prediction
    margin, the recommended threshold tau, and whether this case should be
    referred for specialist review. /api/predict itself is unchanged.
    """
    engine = request.app.state.engine
    result = engine.predict_calibrated(features_to_row(features))
    return CalibratedPredictResponse(**result)


@router.post("/predict/batch", response_model=BatchResponse)
def predict_batch(payload: BatchRequest, request: Request) -> BatchResponse:
    """Predict for up to 500 CTG readings and summarise counts per class (no SHAP)."""
    engine = request.app.state.engine
    rows = [features_to_row(s) for s in payload.samples]
    result = engine.predict_batch(rows)
    return BatchResponse(**result)
