"""M3: Weighted soft-voting ensemble.

Builds a soft-voting ensemble of the three M2 base learners, with voting weights
derived from out-of-fold (OOF) macro ROC-AUC, and a comparison equal-weight
ensemble.

Leakage guarantee: loads ONLY the training split via data.load_train_split().
Test files are never read.

XGBoost imbalance handling inside the ensemble: VotingClassifier applies a single
`sample_weight` uniformly to every sub-estimator, which would wrongly re-weight the
RF and SVM (they already use class_weight='balanced'). So we BAKE the balanced
sample weights into a cloned XGB pipeline via `BalancedXGBClassifier`, which
recomputes compute_sample_weight('balanced', y) at each fit (full-train fit and
every CV fold) -- matching how M2 trained XGBoost per-fold.
"""

import json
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
import sklearn
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from constants import RANDOM_STATE
from data import load_train_split

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"

ESTIMATOR_NAMES = ["xgb", "rf", "svm"]
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


class BalancedXGBClassifier(XGBClassifier):
    """XGBClassifier that bakes in balanced sample weights at fit time.

    Recomputes compute_sample_weight('balanced', y) on whatever y it is fit on
    (full training set for the final fit, each training fold during CV), so the
    ensemble trains XGBoost exactly as M2 did without needing metadata routing.
    """

    def fit(self, X, y, sample_weight=None, **kwargs):
        if sample_weight is None:
            sample_weight = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=sample_weight, **kwargs)


def _make_balanced_xgb_pipeline(xgb_pipe: Pipeline) -> Pipeline:
    """Return a fresh (unfitted) XGB pipeline with balanced weights baked in."""
    clf_params = xgb_pipe.named_steps["clf"].get_params()
    balanced_clf = BalancedXGBClassifier(**clf_params)
    return Pipeline([("clf", balanced_clf)])


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train = load_train_split()
    print("=" * 72)
    print("M3: Weighted soft-voting ensemble")
    print("=" * 72)
    print(f"Loaded training split ONLY: X_train={X_train.shape}, y_train={y_train.shape}")
    print("Test files are NOT read in this file.\n")

    xgb_best = joblib.load(MODELS_DIR / "xgboost.pkl")
    rf_best = joblib.load(MODELS_DIR / "random_forest.pkl")
    svm_best = joblib.load(MODELS_DIR / "svm.pkl")

    balanced_weight = compute_sample_weight("balanced", y_train)

    # ---- Step 1: OOF probabilities -> macro ROC-AUC (ovr) ----
    print("-" * 72)
    print("Step 1: out-of-fold macro ROC-AUC (ovr) per base model")

    # Enable metadata routing only for the XGB OOF call so its folds receive the
    # balanced sample_weight (same as M2). RF/SVM use no extra params.
    sklearn.set_config(enable_metadata_routing=True)
    xgb_for_oof = joblib.load(MODELS_DIR / "xgboost.pkl")
    xgb_for_oof.named_steps["clf"].set_fit_request(sample_weight=True)
    xgb_oof = cross_val_predict(
        xgb_for_oof, X_train, y_train, cv=skf, method="predict_proba",
        n_jobs=-1, params={"sample_weight": balanced_weight},
    )
    sklearn.set_config(enable_metadata_routing=False)

    rf_oof = cross_val_predict(
        rf_best, X_train, y_train, cv=skf, method="predict_proba", n_jobs=-1
    )
    svm_oof = cross_val_predict(
        svm_best, X_train, y_train, cv=skf, method="predict_proba", n_jobs=-1
    )

    auc_scores = np.array(
        [
            roc_auc_score(y_train, xgb_oof, multi_class="ovr", average="macro"),
            roc_auc_score(y_train, rf_oof, multi_class="ovr", average="macro"),
            roc_auc_score(y_train, svm_oof, multi_class="ovr", average="macro"),
        ]
    )

    # ---- Step 2: normalise ----
    weights = auc_scores / auc_scores.sum()
    for name, auc, w in zip(ESTIMATOR_NAMES, auc_scores, weights):
        print(f"  {name:<4} OOF macro AUC = {auc:.4f}   normalised weight = {w:.4f}")

    # ---- Step 3: weighted soft-voting ensemble (balanced XGB baked in) ----
    xgb_pipe_balanced = _make_balanced_xgb_pipeline(xgb_best)
    estimators = [
        ("xgb", xgb_pipe_balanced),
        ("rf", rf_best),
        ("svm", svm_best),
    ]
    ensemble_weighted = VotingClassifier(
        estimators=estimators, voting="soft", weights=list(weights), n_jobs=-1
    )
    ensemble_weighted.fit(X_train, y_train)

    # ---- Step 4: equal-weight comparison ensemble ----
    xgb_pipe_balanced_eq = _make_balanced_xgb_pipeline(xgb_best)
    estimators_eq = [
        ("xgb", xgb_pipe_balanced_eq),
        ("rf", rf_best),
        ("svm", svm_best),
    ]
    ensemble_equal = VotingClassifier(
        estimators=estimators_eq, voting="soft", weights=None, n_jobs=-1
    )
    ensemble_equal.fit(X_train, y_train)

    joblib.dump(ensemble_weighted, MODELS_DIR / "ensemble.pkl")
    joblib.dump(ensemble_equal, MODELS_DIR / "ensemble_equal.pkl")

    # ---- Step 5: CV-score both ensembles ----
    print("\n" + "-" * 72)
    print("Step 5: 5-fold CV macro-F1 (StratifiedKFold, shuffle, rs=42)")

    weighted_scores = cross_val_score(
        VotingClassifier(
            estimators=[
                ("xgb", _make_balanced_xgb_pipeline(xgb_best)),
                ("rf", rf_best),
                ("svm", svm_best),
            ],
            voting="soft", weights=list(weights), n_jobs=-1,
        ),
        X_train, y_train, scoring="f1_macro", cv=skf,
    )
    equal_scores = cross_val_score(
        VotingClassifier(
            estimators=[
                ("xgb", _make_balanced_xgb_pipeline(xgb_best)),
                ("rf", rf_best),
                ("svm", svm_best),
            ],
            voting="soft", weights=None, n_jobs=-1,
        ),
        X_train, y_train, scoring="f1_macro", cv=skf,
    )

    with open(ARTIFACTS_DIR / "base_model_summary.json") as fh:
        base_summary = json.load(fh)

    # Ranked table
    rows = [
        ("ensemble_weighted", weighted_scores.mean(), weighted_scores.std(), "cross_val_score"),
        ("ensemble_equal", equal_scores.mean(), equal_scores.std(), "cross_val_score"),
        ("xgboost", base_summary["xgboost"]["best_cv_macro_f1"], None, "base (summary)"),
        ("random_forest", base_summary["random_forest"]["best_cv_macro_f1"], None, "base (summary)"),
        ("svm", base_summary["svm"]["best_cv_macro_f1"], None, "base (summary)"),
    ]
    rows.sort(key=lambda r: r[1], reverse=True)

    print(f"\n  {'rank':<5}{'model':<20}{'mean_f1':>10}{'std':>10}   source")
    print("  " + "-" * 60)
    for i, (name, mean, std, src) in enumerate(rows, 1):
        std_str = f"{std:.4f}" if std is not None else "   —"
        print(f"  {i:<5}{name:<20}{mean:>10.4f}{std_str:>10}   {src}")

    # ---- Outputs ----
    out = {
        "oof_macro_auc_ovr": {n: float(a) for n, a in zip(ESTIMATOR_NAMES, auc_scores)},
        "normalised_weights": {n: float(w) for n, w in zip(ESTIMATOR_NAMES, weights)},
        "ensemble_cv_f1_macro": {
            "weighted": {"mean": float(weighted_scores.mean()), "std": float(weighted_scores.std())},
            "equal": {"mean": float(equal_scores.mean()), "std": float(equal_scores.std())},
        },
    }
    with open(ARTIFACTS_DIR / "ensemble_weights.json", "w") as fh:
        json.dump(out, fh, indent=2)

    print("\n" + "=" * 72)
    print("Notes")
    print("=" * 72)
    print("XGBoost weighting inside the ensemble: BAKED IN via BalancedXGBClassifier")
    print("  (VotingClassifier's uniform sample_weight would wrongly re-weight RF/SVM).")
    print("OOF weighting used out-of-fold probabilities (cross_val_predict), NOT")
    print("  refit-on-full-train probabilities, to avoid inflated AUCs.")
    print("Saved: models/ensemble.pkl, models/ensemble_equal.pkl,")
    print("       artifacts/ensemble_weights.json")


if __name__ == "__main__":
    main()
