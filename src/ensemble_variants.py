"""M3b: Ensemble weighting ablation.

Compares seven soft/hard voting configurations against the three M2 base learners,
using out-of-fold (OOF) probabilities and predictions on the TRAINING set only.
Test files are never read.

Nothing here is tuned to make an ensemble win; the ranking is reported as-is.
"""

import json
import warnings
from pathlib import Path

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
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)
from sklearn.utils.class_weight import compute_sample_weight

from constants import RANDOM_STATE
from data import load_train_split
from ensemble import _make_balanced_xgb_pipeline  # noqa: F401 (reuse baked XGB)

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"

BEST_BASE_F1 = 0.9247  # XGBoost best CV macro-F1 from M2 (artifacts/base_model_summary.json)
SOFTMAX_T = 0.02
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def _normalise(v):
    v = np.asarray(v, dtype=float)
    return v / v.sum()


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train = load_train_split()
    print("=" * 78)
    print("M3b: Ensemble weighting ablation")
    print("=" * 78)
    print(f"Loaded training split ONLY: X_train={X_train.shape}, y_train={y_train.shape}")
    print("Test files are NOT read in this file.\n")

    xgb_best = joblib.load(MODELS_DIR / "xgboost.pkl")
    rf_best = joblib.load(MODELS_DIR / "random_forest.pkl")
    svm_best = joblib.load(MODELS_DIR / "svm.pkl")

    balanced_weight = compute_sample_weight("balanced", y_train)

    # ---- OOF probabilities and predictions per base model ----
    sklearn.set_config(enable_metadata_routing=True)
    xgb_route = joblib.load(MODELS_DIR / "xgboost.pkl")
    xgb_route.named_steps["clf"].set_fit_request(sample_weight=True)
    xgb_oof_proba = cross_val_predict(
        xgb_route, X_train, y_train, cv=skf, method="predict_proba",
        n_jobs=-1, params={"sample_weight": balanced_weight},
    )
    xgb_oof_pred = cross_val_predict(
        xgb_route, X_train, y_train, cv=skf, method="predict",
        n_jobs=-1, params={"sample_weight": balanced_weight},
    )
    sklearn.set_config(enable_metadata_routing=False)

    rf_oof_proba = cross_val_predict(rf_best, X_train, y_train, cv=skf, method="predict_proba", n_jobs=-1)
    rf_oof_pred = cross_val_predict(rf_best, X_train, y_train, cv=skf, method="predict", n_jobs=-1)
    svm_oof_proba = cross_val_predict(svm_best, X_train, y_train, cv=skf, method="predict_proba", n_jobs=-1)
    svm_oof_pred = cross_val_predict(svm_best, X_train, y_train, cv=skf, method="predict", n_jobs=-1)

    names = ["xgb", "rf", "svm"]
    oof_auc = np.array([
        roc_auc_score(y_train, xgb_oof_proba, multi_class="ovr", average="macro"),
        roc_auc_score(y_train, rf_oof_proba, multi_class="ovr", average="macro"),
        roc_auc_score(y_train, svm_oof_proba, multi_class="ovr", average="macro"),
    ])
    oof_f1 = np.array([
        f1_score(y_train, xgb_oof_pred, average="macro"),
        f1_score(y_train, rf_oof_pred, average="macro"),
        f1_score(y_train, svm_oof_pred, average="macro"),
    ])

    print("-" * 78)
    print("OOF metrics per base model (training set, out-of-fold)")
    print(f"  {'model':<6}{'OOF macro AUC':>16}{'OOF macro F1':>16}")
    for n, a, f in zip(names, oof_auc, oof_f1):
        print(f"  {n:<6}{a:>16.4f}{f:>16.4f}")

    # ---- Weight schemes ----
    w_auc = _normalise(oof_auc)
    w_f1 = _normalise(oof_f1)
    w_softmax = _normalise(np.exp(oof_f1 / SOFTMAX_T))  # softmax
    ranks = oof_f1.argsort().argsort()  # 0=lowest ... 2=highest
    rank_points = ranks + 1.0          # 1..3
    # highest OOF-F1 model gets 3
    w_rank = _normalise(rank_points)

    print("\n" + "-" * 78)
    print("Weight schemes (order: xgb, rf, svm)")
    print(f"  auc     : {np.round(w_auc, 4)}")
    print(f"  f1      : {np.round(w_f1, 4)}")
    print(f"  softmax : {np.round(w_softmax, 4)}   (T={SOFTMAX_T})")
    print(f"  rank    : {np.round(w_rank, 4)}   (points {rank_points.astype(int)} by OOF-F1 rank)")

    # ---- Build ensemble configs ----
    def full_estimators():
        return [
            ("xgb", _make_balanced_xgb_pipeline(xgb_best)),
            ("rf", rf_best),
            ("svm", svm_best),
        ]

    def xgb_rf_estimators():
        return [
            ("xgb", _make_balanced_xgb_pipeline(xgb_best)),
            ("rf", rf_best),
        ]

    configs = {
        "ensemble_auc": dict(estimators=full_estimators(), voting="soft", weights=list(w_auc)),
        "ensemble_equal": dict(estimators=full_estimators(), voting="soft", weights=None),
        "ensemble_f1": dict(estimators=full_estimators(), voting="soft", weights=list(w_f1)),
        "ensemble_softmax": dict(estimators=full_estimators(), voting="soft", weights=list(w_softmax)),
        "ensemble_rank": dict(estimators=full_estimators(), voting="soft", weights=list(w_rank)),
        "ensemble_xgb_rf": dict(estimators=xgb_rf_estimators(), voting="soft", weights=None),
        "ensemble_hard": dict(estimators=full_estimators(), voting="hard", weights=None),
    }

    # ---- CV-score, fit, and save each ----
    print("\n" + "-" * 78)
    print("CV-scoring seven ensembles (f1_macro, StratifiedKFold shuffle rs=42)")
    ens_results = {}
    for name, cfg in configs.items():
        scorer_clf = VotingClassifier(n_jobs=-1, **cfg)
        scores = cross_val_score(scorer_clf, X_train, y_train, scoring="f1_macro", cv=skf)

        # refit a fresh instance on full training set and save
        fit_clf = VotingClassifier(n_jobs=-1, **{**cfg, "estimators": _fresh_estimators(cfg, xgb_best, rf_best, svm_best)})
        fit_clf.fit(X_train, y_train)
        joblib.dump(fit_clf, MODELS_DIR / f"{name}.pkl")

        ens_results[name] = (float(scores.mean()), float(scores.std()))
        print(f"  {name:<18} mean={scores.mean():.4f}  std={scores.std():.4f}")

    # ---- Ranked table: 7 ensembles + 3 base learners ----
    with open(ARTIFACTS_DIR / "base_model_summary.json") as fh:
        base_summary = json.load(fh)

    rows = []
    for name, (mean, std) in ens_results.items():
        rows.append({"model": name, "mean_f1": mean, "std": std,
                     "delta_vs_best_base": mean - BEST_BASE_F1, "source": "ensemble"})
    for bname in ["xgboost", "random_forest", "svm"]:
        mean = base_summary[bname]["best_cv_macro_f1"]
        rows.append({"model": bname, "mean_f1": mean, "std": None,
                     "delta_vs_best_base": mean - BEST_BASE_F1, "source": "base"})

    rows.sort(key=lambda r: r["mean_f1"], reverse=True)

    print("\n" + "=" * 78)
    print("Ranked table (all seven ensembles + three base learners)")
    print("=" * 78)
    print(f"  {'rank':<5}{'model':<18}{'mean_f1':>10}{'std':>9}{'delta_vs_best_base':>21}  source")
    print("  " + "-" * 70)
    for i, r in enumerate(rows, 1):
        std_str = f"{r['std']:.4f}" if r["std"] is not None else "  —"
        print(f"  {i:<5}{r['model']:<18}{r['mean_f1']:>10.4f}{std_str:>9}"
              f"{r['delta_vs_best_base']:>+21.4f}  {r['source']}")

    # ---- Save table ----
    df = pd.DataFrame(rows)
    df.to_csv(ARTIFACTS_DIR / "ensemble_ablation.csv", index=False)
    with open(ARTIFACTS_DIR / "ensemble_ablation.json", "w") as fh:
        json.dump({
            "oof_macro_auc_ovr": {n: float(a) for n, a in zip(names, oof_auc)},
            "oof_macro_f1": {n: float(f) for n, f in zip(names, oof_f1)},
            "weight_schemes": {
                "auc": [float(x) for x in w_auc],
                "f1": [float(x) for x in w_f1],
                "softmax": [float(x) for x in w_softmax],
                "rank": [float(x) for x in w_rank],
            },
            "ranked_table": rows,
            "best_base_f1_reference": BEST_BASE_F1,
        }, fh, indent=2)

    best = rows[0]
    print("\n" + "=" * 78)
    print("Verdict")
    print("=" * 78)
    if best["source"] == "base":
        print(f"No ensemble beat the best base learner ({best['model']} @ {best['mean_f1']:.4f}).")
    else:
        print(f"Top model: {best['model']} @ {best['mean_f1']:.4f} "
              f"(delta vs best base {best['delta_vs_best_base']:+.4f}).")
    print("Saved 7 ensemble .pkl files, artifacts/ensemble_ablation.csv and .json")


def _fresh_estimators(cfg, xgb_best, rf_best, svm_best):
    """Rebuild the estimator list so fit uses fresh (unfitted) XGB pipelines."""
    n = len(cfg["estimators"])
    if n == 2:
        return [("xgb", _make_balanced_xgb_pipeline(xgb_best)), ("rf", rf_best)]
    return [
        ("xgb", _make_balanced_xgb_pipeline(xgb_best)),
        ("rf", rf_best),
        ("svm", svm_best),
    ]


if __name__ == "__main__":
    main()
