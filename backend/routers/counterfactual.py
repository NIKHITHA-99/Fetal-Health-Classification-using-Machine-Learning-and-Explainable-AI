"""Counterfactual explanation endpoint (FA3).

Answers "what would have to change for this reading to be classified
differently", as opposed to SHAP's "why was it classified this way".
"""

import time

from fastapi import APIRouter, Request

from schemas import (
    CounterfactualRequest,
    CounterfactualResponse,
    features_to_row,
)

router = APIRouter(tags=["counterfactual"])


@router.post("/counterfactual", response_model=CounterfactualResponse)
def counterfactual(payload: CounterfactualRequest, request: Request) -> CounterfactualResponse:
    """Constraint-guarded counterfactuals toward a target class.

    Every returned counterfactual has been re-scored through the model and
    re-checked against the training-derived constraint table: values inside the
    1st-99th percentile range, integer features integer, immutable features
    untouched, target class reached with margin above the abstention threshold.
    If nothing survives, `counterfactuals` is empty and `message` says why --
    the constraints are never relaxed to manufacture a result.
    """
    engine = request.app.state.cf_engine
    row = features_to_row(payload.features)

    t0 = time.perf_counter()
    result, message = engine.generate(row, target_class=payload.target_class, k=payload.k)
    elapsed = (time.perf_counter() - t0) * 1000.0

    return CounterfactualResponse(
        original_class=result["original_class"],
        original_label=result["original_label"],
        original_probability=result["original_probability"],
        target_class=result["target_class"],
        target_label=result["target_label"],
        counterfactuals=result["counterfactuals"],
        message=message,
        tau=engine.tau,
        calibration_variant=engine.variant,
        elapsed_ms=round(elapsed, 3),
    )
