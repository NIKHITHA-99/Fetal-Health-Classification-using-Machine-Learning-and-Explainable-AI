"""FC1: Probability calibration of the served soft-voting ensemble.

Wraps models/ensemble_softmax.pkl in CalibratedClassifierCV under two methods
(Platt sigmoid and isotonic) and saves both. Reports 5-fold CV macro-F1 for the
uncalibrated ensemble and both calibrated variants so we can confirm that
calibration did not degrade the classifier itself.

Leakage guarantee: this file loads ONLY the training split, via
data.load_train_split(). A runtime guard (_TestSplitGuard) raises if anything in
this process attempts to read X_test.csv / y_test.csv. No test evaluation
happens here -- that is FC2's job.

Calibration-set choice: we deliberately do NOT carve out a separate calibration
hold-out. CalibratedClassifierCV(cv=5) fits the calibrator on out-of-fold
predictions across ALL 1,700 training rows, so every row contributes to both the
classifier and the calibrator (in different folds). A single hold-out would strip
~20% of the rarest class, leaving roughly 28 of the 141 Pathological training
cases to fit the calibration map on -- far too few for a stable isotonic fit.
The cost is compute: cv=5 refits the whole three-model ensemble inside every
fold, which is expected and accepted.
"""

import json
import sys
import time
import warnings
from pathlib import Path

# SVC(probability=True) is required upstream; silence its deprecation flood.
warnings.filterwarnings(
    "ignore",
    message="The `probability` parameter was deprecated",
    category=FutureWarning,
)

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_score

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"

# src/ must be importable so joblib can resolve BalancedXGBClassifier (defined
# in src/ensemble.py) when unpickling the saved VotingClassifier.
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from constants import RANDOM_STATE  # noqa: E402
from data import load_train_split  # noqa: E402
from ensemble import BalancedXGBClassifier  # noqa: E402,F401  (unpickle support)

SOURCE_MODEL = "ensemble_softmax"
CALIBRATION_CV = 5
METHODS = ("sigmoid", "isotonic")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


class _TestSplitGuard:
    """Hard guard: raise if any code path in this process reads the test split.

    Patches pandas.read_csv for the lifetime of the run. This is an assertion,
    not a convenience -- calibrating on test data would invalidate every number
    downstream.
    """

    FORBIDDEN = ("X_test.csv", "y_test.csv")

    def __enter__(self):
        self._orig = pd.read_csv

        def guarded(filepath_or_buffer, *args, **kwargs):
            name = str(filepath_or_buffer)
            for bad in self.FORBIDDEN:
                if name.endswith(bad):
                    raise AssertionError(
                        f"LEAKAGE GUARD: attempted to read the test split ({bad}) "
                        f"in calibrate.py. Calibration must never see test data."
                    )
            return self._orig(filepath_or_buffer, *args, **kwargs)

        pd.read_csv = guarded
        return self

    def __exit__(self, *exc):
        pd.read_csv = self._orig
        return False


def _cv_macro_f1(estimator, X, y, label):
    """5-fold CV macro-F1 on the training split. Returns (mean, std, seconds)."""
    t0 = time.perf_counter()
    scores = cross_val_score(
        clone(estimator), X, y, scoring="f1_macro", cv=skf, n_jobs=1
    )
    elapsed = time.perf_counter() - t0
    print(
        f"  {label:<34} mean_f1 = {scores.mean():.4f}   std = {scores.std():.4f}"
        f"   ({elapsed:.1f}s)"
    )
    print(f"  {'':<34} folds   = {np.round(scores, 4).tolist()}")
    return float(scores.mean()), float(scores.std()), elapsed


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("FC1: Calibrated ensemble (sigmoid + isotonic)")
    print("=" * 76)

    with _TestSplitGuard():
        X_train, y_train = load_train_split()
        print(f"Loaded training split ONLY: X_train={X_train.shape}, y_train={y_train.shape}")
        counts = y_train.value_counts().sort_index()
        print(
            "Training class counts: "
            + ", ".join(f"{cls}={int(n)}" for cls, n in counts.items())
        )
        print("Test files are NOT read in this file (enforced by _TestSplitGuard).\n")

        base = joblib.load(MODELS_DIR / f"{SOURCE_MODEL}.pkl")
        print(f"Loaded models/{SOURCE_MODEL}.pkl -> {type(base).__name__}")
        if hasattr(base, "weights") and base.weights is not None:
            names = [n for n, _ in base.estimators]
            ws = ", ".join(f"{n}={w:.4f}" for n, w in zip(names, base.weights))
            print(f"  voting weights: {ws}")
        print()

        # ---- Fit the two calibrated variants on the FULL training set ----
        print("-" * 76)
        print(f"Fitting CalibratedClassifierCV(cv={CALIBRATION_CV}) on all "
              f"{len(X_train)} training rows")
        print("-" * 76)

        calibrated = {}
        for method in METHODS:
            t0 = time.perf_counter()
            cal = CalibratedClassifierCV(
                estimator=clone(base), method=method, cv=CALIBRATION_CV
            )
            cal.fit(X_train, y_train)
            elapsed = time.perf_counter() - t0
            out_path = MODELS_DIR / f"{SOURCE_MODEL}_{method}.pkl"
            joblib.dump(cal, out_path)
            calibrated[method] = cal
            print(
                f"  method={method:<9} fitted in {elapsed:6.1f}s  "
                f"({len(cal.calibrated_classifiers_)} fold calibrators)  "
                f"-> {out_path.relative_to(ROOT)}"
            )
        print()

        # ---- CV macro-F1: did calibration degrade the classifier? ----
        print("-" * 76)
        print("5-fold CV macro-F1 on TRAINING split (StratifiedKFold, shuffle, rs=42)")
        print("-" * 76)

        results = {}
        results["uncalibrated"] = _cv_macro_f1(
            base, X_train, y_train, f"{SOURCE_MODEL} (uncalibrated)"
        )
        for method in METHODS:
            est = CalibratedClassifierCV(
                estimator=clone(base), method=method, cv=CALIBRATION_CV
            )
            results[method] = _cv_macro_f1(
                est, X_train, y_train, f"{SOURCE_MODEL} + {method}"
            )

    # ---- Summary ----
    print()
    print("-" * 76)
    print("Summary (training CV only -- no test evaluation in FC1)")
    print("-" * 76)
    ref = results["uncalibrated"][0]
    print(f"  {'variant':<24}{'mean_f1':>10}{'std':>10}{'delta_vs_uncal':>16}")
    print("  " + "-" * 60)
    for name in ("uncalibrated",) + METHODS:
        mean, std, _ = results[name]
        delta = "  reference" if name == "uncalibrated" else f"{mean - ref:+.6f}"
        print(f"  {name:<24}{mean:>10.4f}{std:>10.4f}{delta:>16}")

    payload = {
        "source_model": SOURCE_MODEL,
        "calibration_cv": CALIBRATION_CV,
        "random_state": RANDOM_STATE,
        "n_train": int(len(X_train)),
        "train_class_counts": {int(k): int(v) for k, v in counts.items()},
        "cv_macro_f1": {
            name: {
                "mean": results[name][0],
                "std": results[name][1],
                "fit_seconds": results[name][2],
            }
            for name in results
        },
        "delta_vs_uncalibrated": {
            m: results[m][0] - ref for m in METHODS
        },
        "calibration_set_choice": (
            "CalibratedClassifierCV(cv=5) -- calibrator fitted on out-of-fold "
            "predictions across all training rows; no separate hold-out, to avoid "
            "starving the 141 Pathological training cases."
        ),
        "note": "Training CV only. Test-set evaluation is deliberately deferred.",
    }
    out_json = ARTIFACTS_DIR / "calibration_cv.json"
    with open(out_json, "w") as fh:
        json.dump(payload, fh, indent=2)

    print()
    print("Saved:")
    print(f"  models/{SOURCE_MODEL}_sigmoid.pkl")
    print(f"  models/{SOURCE_MODEL}_isotonic.pkl")
    print(f"  {out_json.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
