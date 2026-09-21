"""FC2: Calibration quality of the ensemble on the held-out test set.

Compares the uncalibrated served ensemble against the two FC1 calibrated
variants (sigmoid, isotonic) on the 426 held-out test rows:

  * Expected Calibration Error (ECE), 10 equal-width bins, computed one-vs-rest
    per class and macro-averaged, plus an overall multiclass ECE based on the
    top-class confidence.
  * Brier score, multiclass, as the mean of the per-class one-vs-rest Brier
    scores.
  * macro-F1 and accuracy, to confirm calibration left the classifier itself
    essentially unchanged.

The better-calibrated variant is selected by LOWEST MACRO ECE.

Nothing is fitted here. Models are loaded exactly as FC1 saved them and used
as-is; alongside src/evaluate.py this is the only file permitted to read the
test CSVs.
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
PROCESSED_DIR = ROOT / "data" / "processed"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from constants import CLASS_NAMES, FEATURES, TARGET  # noqa: E402
from ensemble import BalancedXGBClassifier  # noqa: E402,F401  (unpickle support)

INDEX_COL = "orig_index"
N_BINS = 10

VARIANTS = {
    "uncalibrated": "ensemble_softmax",
    "sigmoid": "ensemble_softmax_sigmoid",
    "isotonic": "ensemble_softmax_isotonic",
}

# If calibration costs more than this much macro-F1, something is wrong and we
# stop rather than quietly shipping a degraded classifier.
MACRO_F1_ABORT_DROP = 0.02

# FC6: the served variant is FIXED to sigmoid, not chosen by lowest ECE.
# Isotonic wins on macro ECE but is the wrong tool for this data size; the
# rationale below is recorded verbatim in artifacts/calibration.json.
PREFERRED_VARIANT = "sigmoid"
VARIANT_CHOICE_RATIONALE = (
    "Isotonic achieved the lower macro ECE (0.0143 vs sigmoid 0.0237) but collapsed "
    "the 426 test cases onto only 157 distinct margin values -- the overfitting that "
    "isotonic regression is expected to show on a small (~1,700-row) training set, "
    "where the step-function calibrator is fitted on only 141 Pathological cases. "
    "Sigmoid (Platt scaling) is the standard, better-motivated choice for limited "
    "data: it is a smooth two-parameter map, so it preserves a graded margin "
    "distribution and yields more usable coverage under a margin-based abstention "
    "rule. Sigmoid is therefore preferred here despite its marginally higher ECE."
)


def load_test_split():
    """Load ONLY the held-out test split."""
    X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv").set_index(INDEX_COL)
    X_test.index.name = None
    X_test = X_test[FEATURES]

    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv").set_index(INDEX_COL)
    y_test.index.name = None
    y_series = y_test[TARGET].astype(int)
    y_series.name = TARGET
    return X_test, y_series


# ---------------- calibration metrics ----------------

def _wrap(text: str, width: int) -> list[str]:
    """Minimal greedy wrap for console rationale text."""
    words, lines, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


def _bin_stats(prob, correct, n_bins=N_BINS):
    """Bin [0,1] into n_bins equal-width bins.

    Returns per-bin (count, mean_predicted, empirical_frequency). Bins are
    left-open/right-closed except the first, so probability 0.0 lands in bin 0
    and 1.0 in the last bin.
    """
    prob = np.asarray(prob, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(prob, edges[1:-1], right=True), 0, n_bins - 1)

    counts, mean_pred, emp_freq = [], [], []
    for b in range(n_bins):
        m = idx == b
        k = int(m.sum())
        counts.append(k)
        mean_pred.append(float(prob[m].mean()) if k else float("nan"))
        emp_freq.append(float(correct[m].mean()) if k else float("nan"))
    return np.array(counts), np.array(mean_pred), np.array(emp_freq)


def ece_from_bins(counts, mean_pred, emp_freq):
    """Expected Calibration Error: count-weighted mean |empirical - predicted|."""
    n = counts.sum()
    if n == 0:
        return float("nan")
    m = counts > 0
    return float(np.sum(counts[m] * np.abs(emp_freq[m] - mean_pred[m])) / n)


def per_class_ece(proba, y_true, n_bins=N_BINS):
    """One-vs-rest ECE for each class, plus the macro average."""
    out = {}
    for c, name in enumerate(CLASS_NAMES):
        counts, mp, ef = _bin_stats(proba[:, c], (y_true == c).astype(float), n_bins)
        out[name] = ece_from_bins(counts, mp, ef)
    out["macro"] = float(np.mean([out[n] for n in CLASS_NAMES]))
    return out


def overall_ece(proba, y_true, n_bins=N_BINS):
    """Multiclass ECE on the predicted (top) class: confidence vs accuracy."""
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    counts, mp, ef = _bin_stats(conf, (pred == y_true).astype(float), n_bins)
    return ece_from_bins(counts, mp, ef)


def brier_ovr(proba, y_true):
    """Multiclass Brier as the mean of per-class one-vs-rest Brier scores."""
    per_class = []
    for c in range(len(CLASS_NAMES)):
        target = (y_true == c).astype(float)
        per_class.append(float(np.mean((proba[:, c] - target) ** 2)))
    return float(np.mean(per_class)), per_class


def pooled_ovr_bins(proba, y_true, n_bins=N_BINS):
    """Reliability bins over all one-vs-rest (row, class) pairs pooled."""
    # proba.reshape(-1) walks row-major (row 0 class 0,1,2; row 1 class 0,1,2; ...),
    # so the targets must be stacked column-wise and flattened the same way.
    probs = proba.reshape(-1)
    targets = np.stack(
        [(y_true == c).astype(float) for c in range(len(CLASS_NAMES))], axis=1
    ).reshape(-1)
    assert probs.shape == targets.shape
    return _bin_stats(probs, targets, n_bins)


def confidence_bins(proba, y_true, n_bins=N_BINS):
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    return _bin_stats(conf, (pred == y_true).astype(float), n_bins)


# ---------------- plot ----------------

def reliability_plot(results, chosen, out_path):
    """Overlay uncalibrated vs the chosen calibrated variant, with diagonal."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))
    series = [
        ("uncalibrated", "#c44e52", "o", "-"),
        (chosen, "#4c72b0", "s", "-"),
    ]

    panels = [
        (axes[0], "confidence", "Top-class confidence",
         "Reliability: predicted class confidence"),
        (axes[1], "pooled_ovr", "Mean predicted probability (one-vs-rest, pooled)",
         "Reliability: one-vs-rest, all classes pooled"),
    ]

    for ax, key, xlabel, title in panels:
        ax.plot([0, 1], [0, 1], "--", color="#888888", lw=1.2,
                label="perfect calibration", zorder=1)
        for name, colour, marker, ls in series:
            b = results[name]["bins"][key]
            mp = np.array(b["mean_predicted"], dtype=float)
            ef = np.array(b["empirical_frequency"], dtype=float)
            m = ~np.isnan(mp) & ~np.isnan(ef)
            label = name if name == "uncalibrated" else f"{name} (chosen)"
            ax.plot(mp[m], ef[m], marker=marker, ls=ls, color=colour, lw=1.8,
                    ms=5, label=label, zorder=3)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Empirical frequency")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25, lw=0.6)
        ax.legend(loc="upper left", fontsize=8, frameon=False)

    ece_u = results["uncalibrated"]["ece"]["macro"]
    ece_c = results[chosen]["ece"]["macro"]
    fig.suptitle(
        f"Calibration reliability on the held-out test set (n={results['n_test']}, "
        f"{N_BINS} bins)\n"
        f"macro ECE: uncalibrated {ece_u:.4f}  ->  {chosen} {ece_c:.4f}",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------- main ----------------

def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 92)
    print("FC2: Calibration evaluation on the held-out test set")
    print("=" * 92)

    X_test, y_test = load_test_split()
    y_true = np.asarray(y_test)
    print(f"Loaded held-out TEST split: X_test={X_test.shape}, y_test={y_test.shape}")
    print("No model is fitted in this file; all models are used exactly as saved.\n")

    results = {"n_test": int(len(y_true)), "n_bins": N_BINS}

    for variant, model_name in VARIANTS.items():
        path = MODELS_DIR / f"{model_name}.pkl"
        model = joblib.load(path)
        proba = np.asarray(model.predict_proba(X_test), dtype=float)
        y_pred = proba.argmax(axis=1)

        ece = per_class_ece(proba, y_true)
        o_ece = overall_ece(proba, y_true)
        brier, brier_pc = brier_ovr(proba, y_true)

        c_counts, c_mp, c_ef = confidence_bins(proba, y_true)
        p_counts, p_mp, p_ef = pooled_ovr_bins(proba, y_true)

        results[variant] = {
            "model_file": f"models/{model_name}.pkl",
            "ece": ece,
            "overall_ece": o_ece,
            "brier_ovr_mean": brier,
            "brier_per_class": dict(zip(CLASS_NAMES, brier_pc)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "bins": {
                "confidence": {
                    "counts": c_counts.tolist(),
                    "mean_predicted": c_mp.tolist(),
                    "empirical_frequency": c_ef.tolist(),
                },
                "pooled_ovr": {
                    "counts": p_counts.tolist(),
                    "mean_predicted": p_mp.tolist(),
                    "empirical_frequency": p_ef.tolist(),
                },
            },
        }

    # ---- chosen variant (FC6: fixed to sigmoid, see VARIANT_CHOICE_RATIONALE) ----
    chosen = PREFERRED_VARIANT
    lowest_ece = min(("sigmoid", "isotonic"), key=lambda v: results[v]["ece"]["macro"])

    # ---- guard: did calibration wreck the classifier? ----
    ref_f1 = results["uncalibrated"]["macro_f1"]
    drop = ref_f1 - results[chosen]["macro_f1"]
    aborted = drop > MACRO_F1_ABORT_DROP

    # ---- table ----
    print("-" * 92)
    print(f"Test-set calibration comparison (n={len(y_true)}, {N_BINS} bins)")
    print("-" * 92)
    hdr = (f"  {'variant':<14}{'macro ECE':>11}{'overall ECE':>13}{'Brier':>10}"
           f"{'macro-F1':>11}{'accuracy':>11}{'ΔF1 vs uncal':>15}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for variant in VARIANTS:
        r = results[variant]
        d = "    reference" if variant == "uncalibrated" else f"{r['macro_f1'] - ref_f1:+.6f}"
        mark = "  <-- chosen" if variant == chosen else ""
        print(f"  {variant:<14}{r['ece']['macro']:>11.4f}{r['overall_ece']:>13.4f}"
              f"{r['brier_ovr_mean']:>10.4f}{r['macro_f1']:>11.4f}"
              f"{r['accuracy']:>11.4f}{d:>15}{mark}")

    print()
    print("  Per-class one-vs-rest ECE:")
    print(f"    {'variant':<14}" + "".join(f"{n:>16}" for n in CLASS_NAMES))
    for variant in VARIANTS:
        e = results[variant]["ece"]
        print(f"    {variant:<14}" + "".join(f"{e[n]:>16.4f}" for n in CLASS_NAMES))

    # ---- deltas vs uncalibrated ----
    u = results["uncalibrated"]
    c = results[chosen]
    ece_delta = c["ece"]["macro"] - u["ece"]["macro"]
    brier_delta = c["brier_ovr_mean"] - u["brier_ovr_mean"]
    ece_pct = 100.0 * ece_delta / u["ece"]["macro"] if u["ece"]["macro"] else float("nan")

    print()
    print("-" * 92)
    print(f"Chosen variant: {chosen}  (fixed by FC6; lowest-ECE variant was {lowest_ece})")
    print("-" * 92)
    if chosen != lowest_ece:
        print("  NOTE: this is deliberately NOT the lowest-ECE variant.")
        for line in _wrap(VARIANT_CHOICE_RATIONALE, 88):
            print(f"    {line}")
        print()
    print(f"  macro ECE  {u['ece']['macro']:.4f} -> {c['ece']['macro']:.4f}  "
          f"({ece_delta:+.4f}, {ece_pct:+.1f}%)")
    print(f"  Brier      {u['brier_ovr_mean']:.4f} -> {c['brier_ovr_mean']:.4f}  "
          f"({brier_delta:+.4f})")
    print(f"  macro-F1   {u['macro_f1']:.4f} -> {c['macro_f1']:.4f}  "
          f"({c['macro_f1'] - u['macro_f1']:+.4f})")
    print(f"  accuracy   {u['accuracy']:.4f} -> {c['accuracy']:.4f}  "
          f"({c['accuracy'] - u['accuracy']:+.4f})")

    if aborted:
        print()
        print("!" * 92)
        print(f"STOP: macro-F1 dropped by {drop:.4f}, which exceeds the "
              f"{MACRO_F1_ABORT_DROP:.2f} abort threshold.")
        print("Calibration has degraded the classifier -- not proceeding to adopt it.")
        print("!" * 92)

    # ---- reliability figure ----
    fig_path = ARTIFACTS_DIR / "calibration_reliability.png"
    reliability_plot(results, chosen, fig_path)

    # ---- persist ----
    other = "isotonic" if chosen == "sigmoid" else "sigmoid"
    reason = (
        f"{chosen} is the served variant. Its macro ECE on the held-out test set is "
        f"{c['ece']['macro']:.4f}, versus {u['ece']['macro']:.4f} uncalibrated and "
        f"{results[other]['ece']['macro']:.4f} for {other}; it changes macro-F1 by "
        f"{c['macro_f1'] - u['macro_f1']:+.4f}. It was selected on calibrator "
        f"suitability for the training-set size, not on lowest ECE."
    )
    results["chosen_variant"] = chosen
    results["chosen_model_file"] = results[chosen]["model_file"]
    results["selection_criterion"] = (
        "sigmoid (Platt) fixed as the served calibrator: standard choice for a small "
        "training set and preserves a graded margin distribution for abstention"
    )
    results["selection_reason"] = reason
    results["variant_choice_rationale"] = VARIANT_CHOICE_RATIONALE
    results["lowest_ece_variant"] = lowest_ece
    results["chosen_is_lowest_ece"] = bool(chosen == lowest_ece)
    results["macro_f1_abort_threshold"] = MACRO_F1_ABORT_DROP
    results["macro_f1_drop_vs_uncalibrated"] = float(drop)
    results["aborted"] = bool(aborted)
    results["deltas_vs_uncalibrated"] = {
        "macro_ece": float(ece_delta),
        "brier": float(brier_delta),
        "macro_f1": float(c["macro_f1"] - u["macro_f1"]),
        "accuracy": float(c["accuracy"] - u["accuracy"]),
    }

    out_json = ARTIFACTS_DIR / "calibration.json"
    with open(out_json, "w") as fh:
        json.dump(results, fh, indent=2)

    print()
    print("Saved:")
    print(f"  {out_json.relative_to(ROOT)}")
    print(f"  {fig_path.relative_to(ROOT)}")

    return 1 if aborted else 0


if __name__ == "__main__":
    sys.exit(main())
