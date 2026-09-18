"""Calibration and abstention endpoints (FC4).

Serves the offline calibration/abstention analysis as JSON so the frontend can
render the reliability diagram, the ECE/Brier comparison and the tau sweep
without re-deriving any of it.
"""

from fastapi import APIRouter

import artifacts
from schemas import CalibrationResponse

router = APIRouter(tags=["calibration"])

FIGURES = {
    "reliability_diagram": "artifacts/calibration_reliability.png",
    "abstention_curve": "artifacts/abstention_curve.png",
}


@router.get("/calibration", response_model=CalibrationResponse)
def calibration() -> CalibrationResponse:
    """Calibration report, abstention threshold, full tau sweep, and figure paths."""
    return CalibrationResponse(
        calibration=artifacts.calibration_json(),
        abstention=artifacts.abstention_json(),
        abstention_sweep=artifacts.abstention_sweep(),
        figures=FIGURES,
    )
