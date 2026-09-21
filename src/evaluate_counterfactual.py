"""FA5: Aggregate quality report for counterfactual explanations.

Demos prove a feature runs; this file proves it works. For a stratified sample
of held-out test cases it generates counterfactuals and reports:

  validity    fraction of cases for which at least one constraint-valid
              counterfactual reaching the target class was found
  sparsity    mean number of features changed (lower is more interpretable)
  proximity   mean total normalised distance from the original reading
  plausibility  fraction of returned counterfactuals that satisfy every FA1
              constraint. This must be 1.00 BY CONSTRUCTION -- the guard in
              counterfactual.py re-validates before returning. If it is not
              1.00, that guard is broken and the number is the bug report.

This file is permitted to read the test split. Nothing is fitted here.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
ARTIFACTS_DIR = ROOT / "artifacts"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from constants import CLASS_NAMES, FEATURES  # noqa: E402
from counterfactual import FLOAT_TOL, MAX_CHANGES, CounterfactualEngine  # noqa: E402
from evaluate_calibration import load_test_split  # noqa: E402

SEED = 42
PER_CLASS = 20  # stratified sample size per true class


def independent_plausibility_check(eng, x0, cf_dict) -> list[str]:
    """Re-check a returned counterfactual WITHOUT reusing the engine's guard.

    Deliberately independent: if this and the guard ever disagree, the guard is
    the thing at fault, and that is exactly what this report exists to catch.
    """
    problems = []
    for ch in cf_dict["changes"]:
        feat = ch["feature"]
        c = eng.constraints[feat]
        v = float(ch["to_value"])
        if not c["mutable"]:
            problems.append(f"immutable feature moved: {feat}")
        if v < c["p1"] - FLOAT_TOL or v > c["p99"] + FLOAT_TOL:
            problems.append(f"{feat} outside [p1,p99]")
        if c["dtype"] == "integer" and abs(v - round(v)) > FLOAT_TOL:
            problems.append(f"{feat} non-integer")
        if feat not in FEATURES:
            problems.append(f"unknown feature {feat}")
    if cf_dict["n_features_changed"] > MAX_CHANGES:
        problems.append("exceeds MAX_CHANGES")
    if not cf_dict["target_reached"]:
        problems.append("target not reached")
    if cf_dict["margin"] < eng.tau - FLOAT_TOL:
        problems.append("margin below tau")
    return problems


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 100)
    print("FA5: Counterfactual validity report")
    print("=" * 100)

    eng = CounterfactualEngine()
    X, y = load_test_split()
    y = np.asarray(y)
    print(f"Model : {eng.model_file} (variant={eng.variant}, tau={eng.tau:.2f})")
    print(f"Test  : {X.shape[0]} rows\n")

    # ---- stratified sample ----
    rng = np.random.default_rng(SEED)
    idx = []
    for c in range(len(CLASS_NAMES)):
        pool = np.flatnonzero(y == c)
        take = min(PER_CLASS, len(pool))
        idx.extend(rng.choice(pool, take, replace=False).tolist())
    idx = sorted(idx)
    print(f"Stratified sample: {len(idx)} cases "
          f"({', '.join(f'{CLASS_NAMES[c]}={int((y[idx] == c).sum())}' for c in range(3))})")
    print(f"Target rule: next-less-severe class; Normal cases have no less-severe "
          f"target and are reported separately.\n")

    per_case, latencies = [], []
    plausibility_problems = []

    t_start = time.perf_counter()
    for n, i in enumerate(idx, 1):
        row = {f: float(X.iloc[i][f]) for f in FEATURES}
        x0 = np.array([row[f] for f in FEATURES], dtype=float)
        p0 = eng._proba(x0.reshape(1, -1))[0]
        orig = int(np.argmax(p0))

        t0 = time.perf_counter()
        cfs, msg = eng.generate_counterfactual(row, k=3)
        el = (time.perf_counter() - t0) * 1000.0
        latencies.append(el)

        applicable = orig > 0  # Normal has no less-severe target
        dicts = [c.to_dict() for c in cfs]
        for d in dicts:
            probs = independent_plausibility_check(eng, x0, d)
            if probs:
                plausibility_problems.append({"case": int(i), "problems": probs})

        best = dicts[0] if dicts else None
        per_case.append({
            "test_index": int(i),
            "true_class": int(y[i]),
            "true_label": CLASS_NAMES[int(y[i])],
            "predicted_class": orig,
            "predicted_label": CLASS_NAMES[orig],
            "target_applicable": applicable,
            "n_counterfactuals": len(dicts),
            "found": bool(dicts),
            "best_n_changed": best["n_features_changed"] if best else None,
            "best_total_normalised_change": best["total_normalised_change"] if best else None,
            "message": msg,
            "latency_ms": round(el, 1),
        })
        if n % 10 == 0:
            print(f"  ...{n}/{len(idx)} cases  ({(time.perf_counter() - t_start):.0f}s elapsed)")

    total_s = time.perf_counter() - t_start

    # ---- aggregate ----
    applicable = [r for r in per_case if r["target_applicable"]]
    found = [r for r in applicable if r["found"]]
    all_cfs = sum(r["n_counterfactuals"] for r in per_case)

    validity = len(found) / len(applicable) if applicable else float("nan")
    sparsity = float(np.mean([r["best_n_changed"] for r in found])) if found else float("nan")
    proximity = (float(np.mean([r["best_total_normalised_change"] for r in found]))
                 if found else float("nan"))
    plausibility = 1.0 if not plausibility_problems else (
        1.0 - len(plausibility_problems) / max(all_cfs, 1)
    )

    def by_class(c):
        rows = [r for r in applicable if r["predicted_class"] == c]
        hit = [r for r in rows if r["found"]]
        return (len(rows), len(hit),
                len(hit) / len(rows) if rows else float("nan"),
                float(np.mean([r["best_n_changed"] for r in hit])) if hit else float("nan"))

    print()
    print("-" * 100)
    print("Counterfactual quality")
    print("-" * 100)
    print(f"  {'metric':<44}{'value':>12}   note")
    print("  " + "-" * 96)
    print(f"  {'Validity rate':<44}{validity:>11.1%}   at least one valid CF reaching the target")
    print(f"  {'Sparsity (mean features changed)':<44}{sparsity:>12.2f}   lower is more interpretable")
    print(f"  {'Proximity (mean normalised distance)':<44}{proximity:>12.4f}   summed |delta|/p1-p99 span")
    print(f"  {'Plausibility':<44}{plausibility:>11.1%}   must be 100% by construction")
    print(f"  {'Mean latency per case':<44}{np.mean(latencies):>10.0f} ms   {len(idx)} cases in {total_s:.0f}s")

    print()
    print(f"  {'predicted class':<20}{'n':>5}{'found':>8}{'validity':>11}{'sparsity':>11}")
    print("  " + "-" * 55)
    for c in range(len(CLASS_NAMES)):
        n_rows, n_hit, v, sp = by_class(c)
        if n_rows == 0:
            continue
        sp_s = f"{sp:.2f}" if not np.isnan(sp) else "—"
        print(f"  {CLASS_NAMES[c]:<20}{n_rows:>5}{n_hit:>8}{v:>11.1%}{sp_s:>11}")
    n_normal = len([r for r in per_case if not r["target_applicable"]])
    print(f"  {'Normal (no target)':<20}{n_normal:>5}{'—':>8}{'n/a':>11}{'—':>11}")

    if plausibility_problems:
        print()
        print("  !! PLAUSIBILITY VIOLATIONS (the FA2 validity guard is broken):")
        for p in plausibility_problems[:10]:
            print(f"     case {p['case']}: {p['problems']}")
    else:
        print()
        print(f"  No plausibility violations across all {all_cfs} returned counterfactuals:")
        print("  every value inside its 1st-99th percentile range, integer features integer,")
        print("  immutable features untouched, target reached above the abstention margin.")

    headline = (
        f"Valid counterfactuals were found for {validity:.0%} of cases, "
        f"changing a mean of {sparsity:.2f} features."
    )
    print()
    print("=" * 100)
    print(f"  {headline}")
    print("=" * 100)

    payload = {
        "model_file": eng.model_file,
        "variant": eng.variant,
        "tau": eng.tau,
        "sample": {
            "per_class": PER_CLASS,
            "n_sampled": len(idx),
            "seed": SEED,
            "n_applicable": len(applicable),
            "n_normal_no_target": n_normal,
        },
        "metrics": {
            "validity_rate": float(validity),
            "sparsity_mean_features_changed": float(sparsity),
            "proximity_mean_normalised_distance": float(proximity),
            "plausibility_rate": float(plausibility),
            "mean_latency_ms": float(np.mean(latencies)),
            "total_counterfactuals_returned": int(all_cfs),
        },
        "per_predicted_class": {
            CLASS_NAMES[c]: {
                "n": by_class(c)[0], "found": by_class(c)[1],
                "validity": by_class(c)[2], "sparsity": by_class(c)[3],
            }
            for c in range(len(CLASS_NAMES)) if by_class(c)[0] > 0
        },
        "plausibility_violations": plausibility_problems,
        "headline": headline,
        "constraints_source": "artifacts/cf_constraints.json (training split only)",
        "per_case": per_case,
    }
    out = ARTIFACTS_DIR / "cf_evaluation.json"
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nSaved: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
