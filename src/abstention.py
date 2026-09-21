"""FC3: Abstention ("refer to specialist") threshold analysis.

Uses the calibrated model chosen by FC2 (read from artifacts/calibration.json)
and defines the prediction margin as

    margin = top probability - second-highest probability

A case is ABSTAINED when its margin < tau, i.e. the model is not decisive enough
between its two leading classes, and is referred for specialist review. Cases
with margin >= tau are COVERED (auto-classified).

Sweeps tau over [0.0, 0.6] in steps of 0.02 and reports, at each tau: coverage,
accuracy and macro-F1 on the covered cases, and how many abstained cases were
ones the model would have got wrong -- the property that makes abstention
clinically worthwhile rather than merely cautious.

Nothing is fitted here. The test split is read only to score frozen models.
"""

import json
import sys
import warnings
from pathlib import Path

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
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from constants import CLASS_NAMES  # noqa: E402
from ensemble import BalancedXGBClassifier  # noqa: E402,F401  (unpickle support)
from evaluate_calibration import load_test_split  # noqa: E402

# FC6: swept to 0.90 (was 0.60). At 0.60 the recommended threshold sat exactly on
# the upper bound with the accuracy curve still climbing, which makes the search
# look truncated rather than converged. The chosen tau must be interior.
TAU_MIN, TAU_MAX, TAU_STEP = 0.0, 0.90, 0.02
TARGET_ACCURACY = 0.97
MIN_COVERAGE = 0.80
LABELS = list(range(len(CLASS_NAMES)))


def margins(proba):
    """top probability - second-highest probability, per row."""
    part = np.sort(proba, axis=1)
    return part[:, -1] - part[:, -2]


def sweep(margin, y_true, y_pred, taus):
    """Per-tau coverage / covered accuracy / covered macro-F1 / abstention stats."""
    n = len(y_true)
    wrong = y_pred != y_true
    total_errors = int(wrong.sum())
    rows = []

    for tau in taus:
        covered = margin >= tau
        n_cov = int(covered.sum())
        n_abs = n - n_cov
        abstained = ~covered
        abs_errors = int((abstained & wrong).sum())

        if n_cov:
            cov_acc = float(accuracy_score(y_true[covered], y_pred[covered]))
            cov_f1 = float(
                f1_score(y_true[covered], y_pred[covered],
                         average="macro", labels=LABELS, zero_division=0)
            )
            cov_errors = int((covered & wrong).sum())
        else:
            cov_acc = float("nan")
            cov_f1 = float("nan")
            cov_errors = 0

        rows.append({
            "tau": round(float(tau), 4),
            "coverage": n_cov / n,
            "n_covered": n_cov,
            "n_abstained": n_abs,
            "covered_accuracy": cov_acc,
            "covered_macro_f1": cov_f1,
            "covered_errors": cov_errors,
            "abstained_errors": abs_errors,
            # Of the cases we refer, what fraction would the model have got wrong?
            "abstention_precision": (abs_errors / n_abs) if n_abs else float("nan"),
            # Of all the model's errors, what fraction do we catch by referring?
            "error_recall": (abs_errors / total_errors) if total_errors else float("nan"),
        })
    return pd.DataFrame(rows), total_errors


def knee_point(coverage, accuracy):
    """Index of maximum perpendicular distance from the chord joining endpoints.

    Operates on the accuracy-vs-coverage curve restricted to points where both
    are defined.
    """
    x = np.asarray(coverage, dtype=float)
    y = np.asarray(accuracy, dtype=float)
    ok = ~np.isnan(x) & ~np.isnan(y)
    idx = np.flatnonzero(ok)
    if len(idx) < 3:
        return int(idx[0]) if len(idx) else 0
    x1, y1 = x[idx[0]], y[idx[0]]
    x2, y2 = x[idx[-1]], y[idx[-1]]
    denom = np.hypot(x2 - x1, y2 - y1)
    if denom == 0:
        return int(idx[0])
    d = np.abs((y2 - y1) * x[idx] - (x2 - x1) * y[idx] + x2 * y1 - y2 * x1) / denom
    return int(idx[int(np.argmax(d))])


def risk_coverage_plot(df, chosen, out_path, model_label):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    # --- left: risk vs coverage ---
    ax = axes[0]
    risk = 1.0 - df["covered_accuracy"]
    ax.plot(df["coverage"], risk, "-o", color="#4c72b0", ms=3.5, lw=1.7,
            label="selective risk", zorder=3)
    ax.axhline(1.0 - TARGET_ACCURACY, ls="--", lw=1.1, color="#c44e52",
               label=f"target risk ({1 - TARGET_ACCURACY:.2f})", zorder=2)
    ax.axvline(MIN_COVERAGE, ls=":", lw=1.1, color="#888888",
               label=f"min coverage ({MIN_COVERAGE:.2f})", zorder=2)
    ax.plot([chosen["coverage"]], [1.0 - chosen["covered_accuracy"]], "*",
            ms=16, color="#dd8452", mec="#333333", mew=0.6,
            label=f"chosen tau={chosen['tau']:.2f}", zorder=5)
    ax.set_xlabel("Coverage (fraction auto-classified)")
    ax.set_ylabel("Risk on covered cases (1 - accuracy)")
    ax.set_title("Risk-coverage curve", fontsize=10)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=8, frameon=False)

    # --- right: accuracy and coverage vs tau ---
    ax = axes[1]
    ax.plot(df["tau"], df["covered_accuracy"], "-o", ms=3.5, lw=1.7,
            color="#4c72b0", label="covered accuracy")
    ax.plot(df["tau"], df["coverage"], "-s", ms=3.5, lw=1.7,
            color="#55a868", label="coverage")
    ax.axhline(TARGET_ACCURACY, ls="--", lw=1.1, color="#c44e52",
               label=f"target accuracy ({TARGET_ACCURACY:.2f})")
    ax.axhline(MIN_COVERAGE, ls=":", lw=1.1, color="#888888",
               label=f"min coverage ({MIN_COVERAGE:.2f})")
    ax.axvline(chosen["tau"], ls="-", lw=1.0, color="#dd8452",
               label=f"chosen tau={chosen['tau']:.2f}")
    ax.set_xlabel("Margin threshold tau")
    ax.set_ylabel("Fraction")
    ax.set_title("Accuracy and coverage vs tau", fontsize=10)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=8, frameon=False, loc="lower left")

    fig.suptitle(
        f"Abstention by prediction margin -- {model_label}, held-out test set "
        f"(n={int(chosen['n_covered']) + int(chosen['n_abstained'])})",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 96)
    print("FC3: Abstention threshold analysis (refer-to-specialist)")
    print("=" * 96)

    # Which model did FC2 choose?
    with open(ARTIFACTS_DIR / "calibration.json") as fh:
        cal = json.load(fh)
    chosen_variant = cal["chosen_variant"]
    model_file = cal["chosen_model_file"]
    print(f"FC2 chose: {chosen_variant}  ({model_file})")
    print(f"  selection criterion: {cal['selection_criterion']}")

    X_test, y_test = load_test_split()
    y_true = np.asarray(y_test)

    model = joblib.load(ROOT / model_file)
    proba = np.asarray(model.predict_proba(X_test), dtype=float)
    y_pred = proba.argmax(axis=1)
    margin = margins(proba)

    n = len(y_true)
    base_acc = float(accuracy_score(y_true, y_pred))
    base_f1 = float(f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0))
    print(f"\nTest rows: {n}   baseline (no abstention) accuracy {base_acc:.4f}, "
          f"macro-F1 {base_f1:.4f}")
    print(f"Margin distribution: min {margin.min():.4f}, median {np.median(margin):.4f}, "
          f"max {margin.max():.4f}, unique values {len(np.unique(margin))}")

    taus = np.arange(TAU_MIN, TAU_MAX + TAU_STEP / 2, TAU_STEP)
    df, total_errors = sweep(margin, y_true, y_pred, taus)
    print(f"Model errors at tau=0: {total_errors} of {n}\n")

    # ---- selection ----
    eligible = df[(df["covered_accuracy"] >= TARGET_ACCURACY) &
                  (df["coverage"] >= MIN_COVERAGE)]
    if len(eligible):
        # Among qualifying thresholds, keep the most coverage (smallest tau).
        chosen_row = eligible.loc[eligible["coverage"].idxmax()]
        rule = (f"lowest tau meeting covered accuracy >= {TARGET_ACCURACY:.2f} "
                f"and coverage >= {MIN_COVERAGE:.2f}")
        used_knee = False
    else:
        k = knee_point(df["coverage"].to_numpy(), df["covered_accuracy"].to_numpy())
        chosen_row = df.iloc[k]
        rule = ("knee of the accuracy-vs-coverage curve (max perpendicular distance "
                "from the chord joining its endpoints) -- NO tau met both targets")
        used_knee = True

    chosen = chosen_row.to_dict()

    # FC6 guard: a threshold sitting on the sweep boundary means the range, not the
    # data, picked it. Report loudly rather than passing it off as converged.
    boundary = abs(chosen["tau"] - TAU_MAX) < 1e-9 or abs(chosen["tau"] - TAU_MIN) < 1e-9

    # ---- sweep table ----
    print("-" * 96)
    print("Abstention sweep")
    print("-" * 96)
    hdr = (f"  {'tau':>5}{'coverage':>10}{'n_cov':>7}{'n_abs':>7}{'cov_acc':>9}"
           f"{'cov_F1':>9}{'abs_err':>9}{'abs_prec':>10}{'err_recall':>12}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for _, r in df.iterrows():
        star = "  <--" if abs(r["tau"] - chosen["tau"]) < 1e-9 else ""
        print(f"  {r['tau']:>5.2f}{r['coverage']:>10.4f}{int(r['n_covered']):>7}"
              f"{int(r['n_abstained']):>7}{r['covered_accuracy']:>9.4f}"
              f"{r['covered_macro_f1']:>9.4f}{int(r['abstained_errors']):>9}"
              f"{r['abstention_precision']:>10.4f}{r['error_recall']:>12.4f}{star}")

    # ---- the clinical sentence ----
    cov_pct = 100.0 * chosen["coverage"]
    acc_pct = 100.0 * chosen["covered_accuracy"]
    ref_pct = 100.0 * (1.0 - chosen["coverage"])
    w_pct = 100.0 * chosen["abstention_precision"] if chosen["n_abstained"] else float("nan")

    print()
    print("=" * 96)
    print(f"RECOMMENDED tau = {chosen['tau']:.2f}")
    print(f"  selection rule: {rule}")
    if used_knee:
        print("  NOTE: no threshold satisfied both targets; this is the knee point.")
    if boundary:
        print(f"  WARNING: tau sits ON the sweep boundary [{TAU_MIN:.2f}, {TAU_MAX:.2f}] --")
        print("           the range, not the data, selected it. Widen TAU_MAX and re-run.")
    else:
        print(f"  tau is interior to the swept range ({TAU_MIN:.2f}, {TAU_MAX:.2f}).")
    print("=" * 96)
    print()
    print(f"  At tau = {chosen['tau']:.2f}, {cov_pct:.1f}% of cases are auto-classified "
          f"at {acc_pct:.1f}% accuracy,")
    print(f"  and the remaining {ref_pct:.1f}% are referred for specialist review, "
          f"of which {w_pct:.1f}% would have been model errors.")
    print()
    print(f"  (baseline without abstention: {base_acc * 100:.1f}% accuracy on all {n} cases;")
    print(f"   abstention catches {int(chosen['abstained_errors'])} of the "
          f"{total_errors} model errors -- "
          f"{100.0 * chosen['error_recall']:.1f}% error recall;")
    print(f"   {int(chosen['covered_errors'])} errors remain inside the covered set.)")

    # ---- outputs ----
    csv_path = ARTIFACTS_DIR / "abstention_sweep.csv"
    df.to_csv(csv_path, index=False)

    png_path = ARTIFACTS_DIR / "abstention_curve.png"
    risk_coverage_plot(df, chosen, png_path, f"{chosen_variant} probabilities")

    payload = {
        "model_variant": chosen_variant,
        "model_file": model_file,
        "margin_definition": "top probability - second-highest probability",
        "n_test": n,
        "baseline_no_abstention": {"accuracy": base_acc, "macro_f1": base_f1,
                                   "n_errors": total_errors},
        "sweep": {"tau_min": TAU_MIN, "tau_max": TAU_MAX, "tau_step": TAU_STEP},
        "targets": {"covered_accuracy": TARGET_ACCURACY, "min_coverage": MIN_COVERAGE},
        "selection_rule": rule,
        "used_knee_fallback": bool(used_knee),
        "tau_on_sweep_boundary": bool(boundary),
        "chosen": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                   for k, v in chosen.items()},
        "clinical_summary": (
            f"At tau={chosen['tau']:.2f}, {cov_pct:.1f}% of cases are auto-classified at "
            f"{acc_pct:.1f}% accuracy, and the remaining {ref_pct:.1f}% are referred for "
            f"specialist review, of which {w_pct:.1f}% would have been model errors."
        ),
        "margin_distribution": {
            "min": float(margin.min()), "median": float(np.median(margin)),
            "max": float(margin.max()), "n_unique": int(len(np.unique(margin))),
        },
    }
    json_path = ARTIFACTS_DIR / "abstention.json"
    with open(json_path, "w") as fh:
        json.dump(payload, fh, indent=2)

    print()
    print("Saved:")
    for p in (csv_path, json_path, png_path):
        print(f"  {p.relative_to(ROOT)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
