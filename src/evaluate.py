"""M4: Held-out test evaluation.

This is the ONLY file permitted to read X_test.csv and y_test.csv. Every saved
model in models/ (three base learners + seven ensembles) is loaded and used
exactly as saved -- nothing is fitted, nothing is tuned.

Per-model test metrics, bootstrap percentile CIs (1,000 resamples, rs=42) for
macro-F1 and Pathological recall, and McNemar exact tests of each ensemble
against the XGBoost baseline. Artifacts and plots are written to artifacts/.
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
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)
from statsmodels.stats.contingency_tables import mcnemar

from constants import CLASS_NAMES, FEATURES, RANDOM_STATE, TARGET

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"
PROCESSED_DIR = ROOT / "data" / "processed"
INDEX_COL = "orig_index"

# The three base learners + the seven M3b ensemble variants = ten models.
# (models/ensemble.pkl is the M3 weighted ensemble, identical to ensemble_auc,
#  so it is intentionally not double-counted here.)
BASE_MODELS = ["xgboost", "random_forest", "svm"]
ENSEMBLE_MODELS = [
    "ensemble_auc",
    "ensemble_equal",
    "ensemble_f1",
    "ensemble_softmax",
    "ensemble_rank",
    "ensemble_xgb_rf",
    "ensemble_hard",
]
ALL_MODELS = BASE_MODELS + ENSEMBLE_MODELS
BASELINE = "xgboost"
PATHO = CLASS_NAMES.index("Pathological")  # class index 2

N_BOOT = 1000
CM_PLOT_MODELS = ["xgboost", "ensemble_softmax", "ensemble_xgb_rf"]


def load_test_split():
    """Load ONLY the held-out test split. Sole reader of the test CSVs."""
    X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv").set_index(INDEX_COL)
    X_test.index.name = None
    X_test = X_test[FEATURES]

    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv").set_index(INDEX_COL)
    y_test.index.name = None
    y_series = y_test[TARGET].astype(int)
    y_series.name = TARGET
    return X_test, y_series


def _predict_proba_or_none(model, X):
    """Return predict_proba output, or None for hard-voting (no proba)."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)
        except (AttributeError, NotImplementedError):
            return None
    return None


def _bootstrap_cis(y_true, y_pred, boot_idx):
    """95% percentile CIs for macro-F1 and Pathological recall over resamples."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    f1s, recalls = [], []
    for idx in boot_idx:
        yt, yp = y_true[idx], y_pred[idx]
        f1s.append(f1_score(yt, yp, average="macro", zero_division=0))
        recalls.append(
            recall_score(yt, yp, labels=[PATHO], average="macro", zero_division=0)
        )
    f1_lo, f1_hi = np.percentile(f1s, [2.5, 97.5])
    r_lo, r_hi = np.percentile(recalls, [2.5, 97.5])
    return (float(f1_lo), float(f1_hi)), (float(r_lo), float(r_hi))


def _mcnemar_vs_baseline(base_correct, other_correct):
    """Exact McNemar test on paired correct/incorrect vectors."""
    both_correct = int(np.sum(base_correct & other_correct))
    base_only = int(np.sum(base_correct & ~other_correct))   # base right, other wrong
    other_only = int(np.sum(~base_correct & other_correct))  # base wrong, other right
    both_wrong = int(np.sum(~base_correct & ~other_correct))
    table = [[both_correct, base_only], [other_only, both_wrong]]
    res = mcnemar(table, exact=True)
    return table, float(res.pvalue), (base_only, other_only)


def _plot_confusion(cm, model_name):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion matrix — {model_name}")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"), ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out = ARTIFACTS_DIR / f"confusion_matrix_{model_name}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _plot_comparison(rows):
    names = [r["model"] for r in rows]
    means = np.array([r["macro_f1"] for r in rows])
    lo = np.array([r["macro_f1_ci_low"] for r in rows])
    hi = np.array([r["macro_f1_ci_high"] for r in rows])
    yerr = np.vstack([means - lo, hi - means])
    colors = ["#c44e52" if r["source"] == "base" else "#4c72b0" for r in rows]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(names))
    ax.bar(x, means, yerr=yerr, capsize=4, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=40, ha="right")
    ax.set_ylabel("Test macro-F1")
    ax.set_title("Test macro-F1 with 95% bootstrap CIs (10 models)")
    ax.set_ylim(min(lo) - 0.02, 1.0)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color="#c44e52"),
        plt.Rectangle((0, 0), 1, 1, color="#4c72b0"),
    ]
    ax.legend(handles, ["base learner", "ensemble"], loc="lower right")
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    X_test, y_test = load_test_split()
    y_true = np.asarray(y_test)
    print("=" * 92)
    print("M4: Held-out test evaluation")
    print("=" * 92)
    print(f"Loaded held-out TEST split: X_test={X_test.shape}, y_test={y_test.shape}")
    print("This is the only file that reads the test CSVs. No model is refit or tuned.\n")

    # Fixed bootstrap resample indices (rs=42), shared across all models so CIs
    # are directly comparable.
    rng = np.random.RandomState(RANDOM_STATE)
    n = len(y_true)
    boot_idx = [rng.randint(0, n, n) for _ in range(N_BOOT)]

    # ---- Evaluate every model ----
    metrics = {}
    predictions = {}
    for name in ALL_MODELS:
        model = joblib.load(MODELS_DIR / f"{name}.pkl")
        y_pred = np.asarray(model.predict(X_test))
        predictions[name] = y_pred
        proba = _predict_proba_or_none(model, X_test)

        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        acc = accuracy_score(y_true, y_pred)
        mcc = matthews_corrcoef(y_true, y_pred)
        patho_recall = recall_score(
            y_true, y_pred, labels=[PATHO], average="macro", zero_division=0
        )
        auc = (
            float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro"))
            if proba is not None
            else None
        )
        cm = confusion_matrix(y_true, y_pred)
        (f1_lo, f1_hi), (r_lo, r_hi) = _bootstrap_cis(y_true, y_pred, boot_idx)

        metrics[name] = {
            "model": name,
            "source": "base" if name in BASE_MODELS else "ensemble",
            "accuracy": float(acc),
            "macro_f1": float(macro_f1),
            "macro_recall": float(macro_recall),
            "weighted_f1": float(weighted_f1),
            "macro_roc_auc_ovr": auc,
            "mcc": float(mcc),
            "pathological_recall": float(patho_recall),
            "macro_f1_ci_low": f1_lo,
            "macro_f1_ci_high": f1_hi,
            "pathological_recall_ci_low": r_lo,
            "pathological_recall_ci_high": r_hi,
            "confusion_matrix": cm.tolist(),
        }

    # ---- McNemar: each ensemble vs XGBoost baseline ----
    base_correct = predictions[BASELINE] == y_true
    mcnemar_results = {}
    print("-" * 92)
    print(f"McNemar exact test vs {BASELINE} baseline (paired correct/incorrect on 426 test rows)")
    print(f"  discordant cells: b = {BASELINE}-correct/other-wrong,  c = {BASELINE}-wrong/other-correct")
    print(f"  {'ensemble':<18}{'b':>6}{'c':>6}{'p-value':>12}   reject H0 @ .05?")
    print("  " + "-" * 60)
    for name in ENSEMBLE_MODELS:
        other_correct = predictions[name] == y_true
        table, pval, (b, c) = _mcnemar_vs_baseline(base_correct, other_correct)
        reject = pval < 0.05
        mcnemar_results[name] = {
            "contingency_table": table,
            "b_baseline_correct_other_wrong": b,
            "c_baseline_wrong_other_correct": c,
            "p_value": pval,
            "reject_null_equal_error_rates": bool(reject),
        }
        metrics[name]["mcnemar_p_vs_xgboost"] = pval
        print(f"  {name:<18}{b:>6}{c:>6}{pval:>12.4f}   {'YES' if reject else 'no'}")
    metrics[BASELINE]["mcnemar_p_vs_xgboost"] = None
    for name in ["random_forest", "svm"]:
        metrics[name]["mcnemar_p_vs_xgboost"] = None

    # ---- Ranked table by test macro-F1 ----
    ranked = sorted(metrics.values(), key=lambda m: m["macro_f1"], reverse=True)
    print("\n" + "=" * 92)
    print("Ranked by TEST macro-F1 (all ten models)")
    print("=" * 92)
    hdr = (f"  {'rank':<5}{'model':<18}{'acc':>7}{'macroF1 [95% CI]':>24}"
           f"{'Patho-recall [95% CI]':>28}{'MCC':>7}{'McNemar p':>11}")
    print(hdr)
    print("  " + "-" * (len(hdr) + 4))
    for i, m in enumerate(ranked, 1):
        f1c = f"{m['macro_f1']:.4f} [{m['macro_f1_ci_low']:.4f},{m['macro_f1_ci_high']:.4f}]"
        rc = (f"{m['pathological_recall']:.4f} "
              f"[{m['pathological_recall_ci_low']:.4f},{m['pathological_recall_ci_high']:.4f}]")
        p = m.get("mcnemar_p_vs_xgboost")
        pstr = f"{p:.4f}" if p is not None else "—"
        print(f"  {i:<5}{m['model']:<18}{m['accuracy']:>7.4f}{f1c:>24}{rc:>28}{m['mcc']:>7.4f}{pstr:>11}")

    # ---- Full classification reports for the three focus models ----
    print("\n" + "=" * 92)
    print("Full classification reports")
    print("=" * 92)
    for name in CM_PLOT_MODELS:
        print(f"\n--- {name} ---")
        print(classification_report(
            y_true, predictions[name], target_names=CLASS_NAMES, digits=4, zero_division=0
        ))

    # ---- Plots ----
    for name in CM_PLOT_MODELS:
        _plot_confusion(np.array(metrics[name]["confusion_matrix"]), name)
    _plot_comparison(ranked)

    # ---- Persist artifacts ----
    scalar_cols = [
        "model", "source", "accuracy", "macro_f1", "macro_recall", "weighted_f1",
        "macro_roc_auc_ovr", "mcc", "pathological_recall",
        "macro_f1_ci_low", "macro_f1_ci_high",
        "pathological_recall_ci_low", "pathological_recall_ci_high",
        "mcnemar_p_vs_xgboost",
    ]
    df = pd.DataFrame([{c: metrics[m].get(c) for c in scalar_cols} for m in
                       [r["model"] for r in ranked]])
    df.to_csv(ARTIFACTS_DIR / "test_results.csv", index=False)

    with open(ARTIFACTS_DIR / "metrics.json", "w") as fh:
        json.dump({
            "n_test": int(n),
            "baseline": BASELINE,
            "n_bootstrap": N_BOOT,
            "bootstrap_random_state": RANDOM_STATE,
            "per_model": metrics,
            "mcnemar_vs_xgboost": mcnemar_results,
        }, fh, indent=2)

    # ---- CV vs test consistency note ----
    print("\n" + "=" * 92)
    print("CV-vs-test consistency")
    print("=" * 92)
    top = ranked[0]
    print(f"Top model on TEST macro-F1: {top['model']} @ {top['macro_f1']:.4f} "
          f"[{top['macro_f1_ci_low']:.4f}, {top['macro_f1_ci_high']:.4f}]")
    print("In M3b CV, ensemble_xgb_rf (0.9249) narrowly led with XGBoost/softmax tied ~0.9247;")
    print("compare against the test ranking above. Overlapping CIs => differences are not")
    print("statistically distinguishable. No model was modified to improve any score.")
    print("\nSaved: artifacts/test_results.csv, artifacts/metrics.json,")
    print("       artifacts/confusion_matrix_{xgboost,ensemble_softmax,ensemble_xgb_rf}.png,")
    print("       artifacts/model_comparison.png")


if __name__ == "__main__":
    main()
