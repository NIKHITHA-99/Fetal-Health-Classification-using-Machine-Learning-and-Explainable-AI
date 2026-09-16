"""Metrics and health endpoints."""

from fastapi import APIRouter, Request

import artifacts
from constants import CLASS_NAMES
from schemas import HealthResponse, MetricsResponse

router = APIRouter(tags=["metrics"])

HEADLINE_MODELS = ["xgboost", "ensemble_softmax", "ensemble_xgb_rf"]


def _report_from_cm(cm: list[list[int]]) -> dict:
    """Per-class precision / recall / f1 / support derived from a confusion matrix."""
    n = len(cm)
    report = {}
    total = sum(sum(row) for row in cm)
    correct = sum(cm[i][i] for i in range(n))
    for c in range(n):
        tp = cm[c][c]
        col = sum(cm[r][c] for r in range(n))
        row = sum(cm[c])
        precision = tp / col if col else 0.0
        recall = tp / row if row else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        report[CLASS_NAMES[c]] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "support": int(row),
        }
    report["accuracy"] = round(correct / total, 4) if total else 0.0
    return report


@router.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    """Full ten-model ranked table, confusion matrices, and headline per-class reports."""
    mj = artifacts.metrics_json()
    per_model = mj["per_model"]

    confusion = {name: per_model[name]["confusion_matrix"] for name in per_model}
    reports = {name: _report_from_cm(per_model[name]["confusion_matrix"]) for name in HEADLINE_MODELS}

    return MetricsResponse(
        n_test=mj["n_test"],
        baseline=mj["baseline"],
        ranked_table=artifacts.test_results(),
        confusion_matrices=confusion,
        classification_reports=reports,
    )


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Model loaded status, primary model name, and library versions."""
    import fastapi
    import numpy
    import shap
    import sklearn
    import xgboost

    engine = getattr(request.app.state, "engine", None)
    loaded = engine is not None
    return HealthResponse(
        status="ok" if loaded else "loading",
        model_loaded=loaded,
        model_name=engine.model_name if loaded else "",
        classes=CLASS_NAMES,
        versions={
            "fastapi": fastapi.__version__,
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "shap": shap.__version__,
            "numpy": numpy.__version__,
        },
    )
