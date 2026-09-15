"""M2: Base learner training with nested-safe hyperparameter search.

Trains three sklearn Pipelines (XGBoost, Random Forest, SVM) with
RandomizedSearchCV over a shared StratifiedKFold. Any scaling lives inside the
Pipeline so it only ever fits on training folds.

Leakage guarantee: this file loads ONLY the training split (via
data.load_train_split). It never imports or reads X_test.csv / y_test.csv.
"""

import json
import time
import warnings
from pathlib import Path

# SVC(probability=True) is required by the M2 spec; silence its deprecation
# notice so it does not flood the search's console output (one per fold fit).
warnings.filterwarnings(
    "ignore",
    message="The `probability` parameter was deprecated",
    category=FutureWarning,
)

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from constants import RANDOM_STATE
from data import load_train_split

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"

N_ITER = 40
SCORING = "f1_macro"

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def build_searches():
    xgb_pipe = Pipeline(
        [
            (
                "clf",
                XGBClassifier(
                    objective="multi:softprob",
                    num_class=3,
                    eval_metric="mlogloss",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            )
        ]
    )
    xgb_space = {
        "clf__n_estimators": randint(100, 501),
        "clf__max_depth": randint(3, 11),
        "clf__learning_rate": loguniform(0.01, 0.3),
        "clf__subsample": uniform(0.7, 0.3),
        "clf__colsample_bytree": uniform(0.7, 0.3),
        "clf__min_child_weight": randint(1, 8),
    }

    rf_pipe = Pipeline(
        [
            (
                "clf",
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            )
        ]
    )
    rf_space = {
        "clf__n_estimators": randint(50, 301),
        "clf__max_depth": [None, 10, 15, 20],
        "clf__min_samples_split": randint(2, 11),
        "clf__min_samples_leaf": randint(1, 5),
        "clf__max_features": ["sqrt", "log2"],
    }

    svm_pipe = Pipeline(
        [
            ("scaler", MinMaxScaler()),
            (
                "clf",
                SVC(
                    kernel="rbf",
                    probability=True,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    svm_space = {
        "clf__C": loguniform(0.1, 100),
        "clf__gamma": loguniform(0.001, 0.1),
    }

    def make_search(pipe, space):
        return RandomizedSearchCV(
            estimator=pipe,
            param_distributions=space,
            n_iter=N_ITER,
            scoring=SCORING,
            cv=skf,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            refit=True,
            return_train_score=True,
        )

    return {
        "xgboost": (make_search(xgb_pipe, xgb_space), "xgboost.pkl"),
        "random_forest": (make_search(rf_pipe, rf_space), "random_forest.pkl"),
        "svm": (make_search(svm_pipe, svm_space), "svm.pkl"),
    }


def _serialize_params(params: dict) -> dict:
    out = {}
    for k, v in params.items():
        if isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.floating,)):
            out[k] = float(v)
        else:
            out[k] = v
    return out


def main():
    import joblib

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train = load_train_split()
    print("=" * 72)
    print("M2: Base learners with randomized hyperparameter search")
    print("=" * 72)
    print(f"Loaded training split ONLY: X_train={X_train.shape}, y_train={y_train.shape}")
    print("Test files (X_test.csv / y_test.csv) are NOT imported or read here.\n")

    # XGBoost handles imbalance via per-fold-sliced sample_weight.
    sample_weight = compute_sample_weight("balanced", y_train)

    searches = build_searches()
    summary = {}
    xgb_route = None

    for name, (search, pkl_name) in searches.items():
        print("-" * 72)
        print(f"Model: {name}")

        start = time.time()
        if name == "xgboost":
            try:
                search.fit(X_train, y_train, **{"clf__sample_weight": sample_weight})
                xgb_route = (
                    "sample_weight passed via RandomizedSearchCV.fit("
                    "clf__sample_weight=w); sklearn slices the weight array to each "
                    "training fold, so weights are refit per-fold (no leakage)."
                )
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    "XGBoost sample_weight route failed; would need custom-scorer "
                    f"fallback. Original error: {exc}"
                ) from exc
        else:
            search.fit(X_train, y_train)
        elapsed = time.time() - start

        best_idx = search.best_index_
        best_cv = float(search.best_score_)
        mean_train = float(search.cv_results_["mean_train_score"][best_idx])
        best_params = _serialize_params(search.best_params_)

        joblib.dump(search.best_estimator_, MODELS_DIR / pkl_name)
        pd.DataFrame(search.cv_results_).to_csv(
            ARTIFACTS_DIR / f"cv_results_{name}.csv", index=False
        )

        summary[name] = {
            "best_params": best_params,
            "best_cv_macro_f1": best_cv,
            "mean_train_score_at_best": mean_train,
            "fit_time_seconds": elapsed,
        }

        print(f"  best params        : {best_params}")
        print(f"  best CV macro-F1   : {best_cv:.4f}")
        print(f"  mean train macro-F1: {mean_train:.4f}")
        print(f"  search wall-clock  : {elapsed:.2f}s")

    with open(ARTIFACTS_DIR / "base_model_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    print("\n" + "=" * 72)
    print("Leakage sanity block")
    print("=" * 72)
    print("Confirmed: X_test.csv and y_test.csv were never loaded in this file.")
    print("           Only data.load_train_split() (train CSVs) was used.")
    print(f"XGBoost imbalance route: {xgb_route}")
    print("\nOverfitting gap (mean_train_macro_f1 - best_cv_macro_f1):")
    for name, info in summary.items():
        gap = info["mean_train_score_at_best"] - info["best_cv_macro_f1"]
        print(
            f"  {name:<14} train={info['mean_train_score_at_best']:.4f}  "
            f"cv={info['best_cv_macro_f1']:.4f}  gap={gap:+.4f}"
        )


if __name__ == "__main__":
    main()
