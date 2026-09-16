"""M5: SHAP global and local explainability.

Explains the frozen ensemble_softmax model (the M4 top test model) with a
KernelExplainer, cross-checks feature importance against a fast TreeExplainer on
the saved XGBoost model, and provides a cached single-prediction API
(`explain_one`) for the Streamlit demo.

This analyses frozen models only -- nothing is refit or tuned. Reading the test
set here is for explanation, not model selection.
"""

import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings(
    "ignore",
    message="The `probability` parameter was deprecated",
    category=FutureWarning,
)
# KernelExplainer feeds numpy coalitions into the RF/SVM pipelines (fitted with
# feature names), which triggers a benign UserWarning on every model call.
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
)

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from constants import CLASS_NAMES, FEATURES, RANDOM_STATE
from data import load_train_split
from evaluate import load_test_split

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"

N_BACKGROUND = 25
N_GLOBAL = 100
STRATA = {0: 78, 1: 14, 2: 8}  # Normal / Suspect / Pathological -> 100 samples
NSAMPLES_GLOBAL = 100
GLOBAL_ABORT_SECONDS = 15 * 60
ONE_LATENCY_CAP = 20.0
ONE_LATENCY_TARGET = 15.0

# Module-level explainer cache for explain_one (built lazily / by main()).
_ONE_EXPLAINER = None
_ONE_NSAMPLES = 100


def _stratified_test_sample(X_test, y_test, strata, seed=RANDOM_STATE):
    """Pick a class-stratified subset of the test set (roughly 78/14/8)."""
    rng = np.random.RandomState(seed)
    idx = []
    for cls, k in strata.items():
        pool = np.where(y_test.to_numpy() == cls)[0]
        take = min(k, len(pool))
        idx.extend(rng.choice(pool, size=take, replace=False).tolist())
    idx = sorted(idx)
    return X_test.iloc[idx], y_test.iloc[idx]


def _per_class_2d(shap_arr):
    """Convert a (n, features, classes) array to a list of (n, features)."""
    return [shap_arr[:, :, c] for c in range(shap_arr.shape[2])]


def _mean_abs_ranking(shap_arr):
    """mean|SHAP| per class + overall. Returns a tidy DataFrame."""
    per_class = {}
    for c, name in enumerate(CLASS_NAMES):
        per_class[name] = np.abs(shap_arr[:, :, c]).mean(axis=0)
    overall = np.mean([per_class[n] for n in CLASS_NAMES], axis=0)
    df = pd.DataFrame({"feature": FEATURES, "overall_mean_abs_shap": overall})
    for name in CLASS_NAMES:
        df[f"mean_abs_shap_{name}"] = per_class[name]
    return df.sort_values("overall_mean_abs_shap", ascending=False).reset_index(drop=True)


def _build_kernel_explainer(model, background):
    return shap.KernelExplainer(model.predict_proba, background)


def _global_explanations(model, background, X_sample):
    """Compute global SHAP values, honouring the 15-minute abort clause."""
    explainer = _build_kernel_explainer(model, background)
    nsamples = NSAMPLES_GLOBAL
    used_sample = X_sample

    t0 = time.time()
    shap_arr = np.array(explainer.shap_values(X_sample, nsamples=nsamples))
    elapsed = time.time() - t0
    print(f"[timing] Global KernelExplainer ({len(X_sample)} samples, "
          f"nsamples={nsamples}): {elapsed:.2f}s")

    if elapsed > GLOBAL_ABORT_SECONDS:
        print(f"[abort] Global SHAP exceeded {GLOBAL_ABORT_SECONDS/60:.0f} min "
              f"({elapsed:.1f}s). Dropping to 50 samples and nsamples=50.")
        used_sample = X_sample.iloc[:50]
        nsamples = 50
        t0 = time.time()
        shap_arr = np.array(explainer.shap_values(used_sample, nsamples=nsamples))
        elapsed = time.time() - t0
        print(f"[timing] Global KernelExplainer (retry, 50 samples, "
              f"nsamples=50): {elapsed:.2f}s")

    return explainer, shap_arr, used_sample, nsamples, elapsed


def _tree_ranking(X_test):
    """Fast TreeExplainer ranking on the saved XGBoost model over full test set."""
    xgb = joblib.load(MODELS_DIR / "xgboost.pkl")
    clf = xgb.named_steps["clf"]  # xgb pipeline is a single-step ['clf']
    t0 = time.time()
    explainer = shap.TreeExplainer(clf)
    sv = np.array(explainer.shap_values(X_test))
    elapsed = time.time() - t0
    print(f"[timing] TreeExplainer (XGBoost, {len(X_test)} test rows): {elapsed:.2f}s")

    # xgboost multiclass shap: shape (n, features, classes)
    if sv.ndim == 3 and sv.shape[-1] == len(CLASS_NAMES):
        arr = sv
    elif sv.ndim == 3 and sv.shape[0] == len(CLASS_NAMES):
        arr = np.transpose(sv, (1, 2, 0))
    else:
        raise ValueError(f"Unexpected TreeExplainer shape {sv.shape}")
    return _mean_abs_ranking(arr)


def explain_one(x_row, nsamples=None):
    """Return SHAP values for one sample across all three classes.

    Shape (n_features, n_classes). Uses the cached module explainer built in
    main(); rebuilds one if called standalone.
    """
    global _ONE_EXPLAINER
    if _ONE_EXPLAINER is None:
        X_train, _ = load_train_split()
        model = joblib.load(MODELS_DIR / "ensemble_softmax.pkl")
        _ONE_EXPLAINER = _build_kernel_explainer(model, shap.kmeans(X_train, N_BACKGROUND))
    ns = nsamples if nsamples is not None else _ONE_NSAMPLES
    x = x_row.to_frame().T if isinstance(x_row, pd.Series) else pd.DataFrame([x_row], columns=FEATURES)
    arr = np.array(_ONE_EXPLAINER.shap_values(x, nsamples=ns, silent=True))
    return arr[0]  # (n_features, n_classes)


def _calibrate_one_latency(sample_row):
    """Ensure explain_one stays under the latency cap, reducing nsamples if needed."""
    global _ONE_NSAMPLES
    for ns in (100, 75, 50, 30, 20):
        t0 = time.time()
        explain_one(sample_row, nsamples=ns)
        dt = time.time() - t0
        print(f"[timing] explain_one latency at nsamples={ns}: {dt:.3f}s")
        if dt < ONE_LATENCY_TARGET:
            _ONE_NSAMPLES = ns
            if ns != 100:
                print(f"[note] explain_one nsamples reduced to {ns} to stay under "
                      f"{ONE_LATENCY_TARGET:.0f}s.")
            return ns, dt
    _ONE_NSAMPLES = 20
    return 20, dt


def _plot_bar_global(shap_arr, X_sample):
    plt.figure()
    shap.summary_plot(_per_class_2d(shap_arr), X_sample, plot_type="bar",
                      class_names=CLASS_NAMES, show=False)
    plt.title("Global mean |SHAP| across all classes (ensemble_softmax)")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "shap_bar_global.png", dpi=150)
    plt.close()


def _plot_beeswarm(shap_arr, X_sample, cls_idx, fname):
    plt.figure()
    shap.summary_plot(shap_arr[:, :, cls_idx], X_sample, show=False)
    plt.title(f"SHAP beeswarm — {CLASS_NAMES[cls_idx]} class (ensemble_softmax)")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / fname, dpi=150)
    plt.close()


def _plot_waterfall(values, base_value, data_row, cls_idx, fname):
    expl = shap.Explanation(
        values=values, base_values=base_value,
        data=data_row.to_numpy(), feature_names=FEATURES,
    )
    plt.figure()
    shap.plots.waterfall(expl, show=False)
    plt.title(f"Waterfall — predicted {CLASS_NAMES[cls_idx]}")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    global _ONE_EXPLAINER
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 92)
    print("M5: SHAP global and local explainability")
    print("=" * 92)

    X_train, _ = load_train_split()
    X_test, y_test = load_test_split()
    model = joblib.load(MODELS_DIR / "ensemble_softmax.pkl")
    print(f"Primary model: ensemble_softmax  |  X_train={X_train.shape}  X_test={X_test.shape}")

    t0 = time.time()
    background = shap.kmeans(X_train, N_BACKGROUND)
    print(f"[timing] shap.kmeans background (k={N_BACKGROUND}): {time.time()-t0:.2f}s")

    # ---- Part 1: global explanations ----
    print("\n" + "-" * 92)
    print("Part 1: global KernelExplainer")
    X_glob, y_glob = _stratified_test_sample(X_test, y_test, STRATA)
    counts = {CLASS_NAMES[c]: int((y_glob.to_numpy() == c).sum()) for c in STRATA}
    print(f"Stratified test sample: {len(X_glob)} rows  {counts}")

    explainer, shap_arr, X_glob, ns_glob, glob_elapsed = _global_explanations(
        model, background, X_glob
    )
    _ONE_EXPLAINER = explainer  # reuse the same background explainer for explain_one

    joblib.dump(
        {"shap_values": shap_arr, "expected_value": np.array(explainer.expected_value),
         "X": X_glob, "y_true": y_glob, "feature_names": FEATURES,
         "class_names": CLASS_NAMES, "nsamples": ns_glob},
        ARTIFACTS_DIR / "shap_global.pkl",
    )

    ranking = _mean_abs_ranking(shap_arr)
    ranking.to_csv(ARTIFACTS_DIR / "shap_feature_ranking.csv", index=False)

    _plot_bar_global(shap_arr, X_glob)
    _plot_beeswarm(shap_arr, X_glob, CLASS_NAMES.index("Pathological"),
                   "shap_beeswarm_pathological.png")
    _plot_beeswarm(shap_arr, X_glob, CLASS_NAMES.index("Suspect"),
                   "shap_beeswarm_suspect.png")

    print("\nTop-15 global features by overall mean |SHAP|:")
    print(f"  {'rank':<5}{'feature':<52}{'mean|SHAP|':>12}")
    for i, r in enumerate(ranking.head(15).itertuples(index=False), 1):
        print(f"  {i:<5}{r.feature:<52}{r.overall_mean_abs_shap:>12.5f}")

    # ---- Part 2: TreeExplainer cross-check ----
    print("\n" + "-" * 92)
    print("Part 2: TreeExplainer cross-check (XGBoost, full test set)")
    tree_ranking = _tree_ranking(X_test)
    tree_ranking.to_csv(ARTIFACTS_DIR / "shap_treeexplainer_ranking.csv", index=False)

    kern_order = ranking["feature"].tolist()
    tree_order = tree_ranking["feature"].tolist()
    print(f"\n  {'rank':<5}{'KernelExplainer (softmax)':<40}{'TreeExplainer (xgboost)':<40}")
    for i in range(10):
        print(f"  {i+1:<5}{kern_order[i]:<40}{tree_order[i]:<40}")

    # Spearman on the two FULL rankings (align importance by feature).
    kern_imp = ranking.set_index("feature")["overall_mean_abs_shap"].reindex(FEATURES)
    tree_imp = tree_ranking.set_index("feature")["overall_mean_abs_shap"].reindex(FEATURES)
    rho, pval = spearmanr(kern_imp.to_numpy(), tree_imp.to_numpy())
    print(f"\n  Spearman rank correlation (Kernel vs Tree, all {len(FEATURES)} features): "
          f"rho={rho:.4f}  (p={pval:.2e})")

    # ---- Part 3: single-prediction API ----
    print("\n" + "-" * 92)
    print("Part 3: explain_one single-prediction API")
    ns_one, lat_one = _calibrate_one_latency(X_test.iloc[0])
    print(f"[result] explain_one uses nsamples={ns_one}, latency ~{lat_one:.3f}s per call.")

    # Cache three representative correctly-predicted cases (Normal/Suspect/Pathological).
    preds = model.predict(X_test)
    probas = model.predict_proba(X_test)
    y_arr = y_test.to_numpy()
    example_cases = {}
    for cls, name in enumerate(CLASS_NAMES):
        candidates = np.where((y_arr == cls) & (preds == cls))[0]
        if len(candidates) == 0:
            print(f"[warn] no correctly-predicted {name} case found; skipping.")
            continue
        i = int(candidates[0])
        row = X_test.iloc[i]
        sv_row = explain_one(row)  # (features, classes)
        example_cases[name] = {
            "row_index": int(X_test.index[i]),
            "feature_values": row.to_dict(),
            "true_label": name,
            "predicted_label": CLASS_NAMES[int(preds[i])],
            "probabilities": {CLASS_NAMES[c]: float(probas[i, c]) for c in range(len(CLASS_NAMES))},
            "shap_values": sv_row,  # (n_features, n_classes)
            "expected_value": np.array(explainer.expected_value),
            "feature_names": FEATURES,
        }
        _plot_waterfall(
            sv_row[:, cls], float(np.array(explainer.expected_value)[cls]),
            row, cls, f"waterfall_{name}.png",
        )
        print(f"  cached example: {name}  (test idx {X_test.index[i]}, "
              f"p={example_cases[name]['probabilities'][name]:.4f})")

    joblib.dump(example_cases, ARTIFACTS_DIR / "example_cases.pkl")

    # ---- Summary ----
    print("\n" + "=" * 92)
    print("Summary of timings")
    print("=" * 92)
    print(f"  Global KernelExplainer : {glob_elapsed:.2f}s  ({len(X_glob)} samples, nsamples={ns_glob})")
    print(f"  explain_one            : {lat_one:.3f}s per call  (nsamples={ns_one})")
    print("\nSaved: artifacts/shap_global.pkl, shap_feature_ranking.csv,")
    print("       shap_treeexplainer_ranking.csv, example_cases.pkl,")
    print("       shap_bar_global.png, shap_beeswarm_{pathological,suspect}.png,")
    print("       waterfall_{Normal,Suspect,Pathological}.png")


if __name__ == "__main__":
    main()
