"""FA1: Per-feature constraint metadata for counterfactual search.

Every bound here is read from the TRAINING split only. The counterfactual
search in src/counterfactual.py may not propose a value that violates this
table: that is what keeps generated counterfactuals physiologically plausible
rather than merely adversarial.

Per feature:
  min / max          raw training range (recorded for reference)
  p1 / p99           1st / 99th percentile -- the ACTIONABLE range. Percentiles
                     are preferred over raw min/max so one outlier cannot define
                     a bound the search is then free to walk to.
  dtype              "integer" if the feature is integer-valued throughout the
                     training data, else "continuous". Integer features may only
                     take integer values in a counterfactual.
  mutable            False for features the search must never move.
  step               search granularity: 1 for integer counts, a small fraction
                     of the actionable range for continuous features.

Leakage guarantee: enforced by _TestSplitGuard, reused from calibrate.py.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
ARTIFACTS_DIR = ROOT / "artifacts"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from calibrate import _TestSplitGuard  # noqa: E402  (reuse the leakage guard)
from constants import FEATURES  # noqa: E402
from data import load_train_split  # noqa: E402

# severe_decelerations is non-zero in only 7 of 2126 rows: a structural zero.
# Letting the search move it produces counterfactuals that hinge on a value the
# model has essentially never seen, which is meaningless clinical advice.
IMMUTABLE = {"severe_decelerations"}

# Continuous features get their step from the actionable span; this divisor
# gives ~100 candidate values per feature, fine enough to be useful and coarse
# enough to keep the search fast and the numbers readable.
CONTINUOUS_STEP_DIVISOR = 100


def _is_integer_valued(col: pd.Series) -> bool:
    """True when every training value is a whole number."""
    vals = col.dropna().to_numpy()
    return bool(np.all(np.isclose(vals, np.round(vals))))


def _round_step(step: float) -> float:
    """Round a step to one significant figure so the numbers stay legible."""
    if step <= 0:
        return 1.0
    mag = 10 ** np.floor(np.log10(step))
    return float(max(mag, np.round(step / mag) * mag))


def build_constraints(X: pd.DataFrame) -> dict:
    table = {}
    for feat in FEATURES:
        col = X[feat]
        is_int = _is_integer_valued(col)
        p1 = float(np.percentile(col, 1))
        p99 = float(np.percentile(col, 99))

        if is_int:
            # Keep the actionable range on integer boundaries.
            p1, p99 = float(np.floor(p1)), float(np.ceil(p99))
            step = 1.0
        else:
            span = p99 - p1
            step = _round_step(span / CONTINUOUS_STEP_DIVISOR) if span > 0 else 0.0

        table[feat] = {
            "min": float(col.min()),
            "max": float(col.max()),
            "p1": p1,
            "p99": p99,
            "dtype": "integer" if is_int else "continuous",
            "mutable": feat not in IMMUTABLE,
            "step": step,
            "n_unique_train": int(col.nunique()),
            "median": float(col.median()),
        }
    return table


def load_constraints() -> dict:
    """Read the saved constraint table (used by the search engine and the API)."""
    with open(ARTIFACTS_DIR / "cf_constraints.json") as fh:
        return json.load(fh)["constraints"]


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 108)
    print("FA1: Counterfactual feature constraints")
    print("=" * 108)

    with _TestSplitGuard():
        X, _ = load_train_split()
        print(f"Loaded training split ONLY: X_train={X.shape}")
        print("Test files are NOT read in this file (enforced by _TestSplitGuard).\n")
        table = build_constraints(X)

    hdr = (f"  {'feature':<56}{'dtype':>11}{'mutable':>9}{'p1':>10}{'p99':>10}"
           f"{'step':>9}{'uniq':>7}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for feat, c in table.items():
        print(f"  {feat:<56}{c['dtype']:>11}{str(c['mutable']):>9}"
              f"{c['p1']:>10.4g}{c['p99']:>10.4g}{c['step']:>9.4g}{c['n_unique_train']:>7}")

    n_int = sum(1 for c in table.values() if c["dtype"] == "integer")
    n_imm = sum(1 for c in table.values() if not c["mutable"])
    print()
    print(f"  integer-valued features : {n_int} of {len(table)}")
    print(f"  immutable (frozen)      : {n_imm} -> {sorted(f for f, c in table.items() if not c['mutable'])}")

    payload = {
        "source": "training split only (data/processed/X_train.csv)",
        "n_train": int(len(X)),
        "actionable_range": "1st to 99th percentile of the training distribution",
        "immutable_features": sorted(IMMUTABLE),
        "immutable_rationale": (
            "severe_decelerations is non-zero in only 7 of 2126 source rows; it is a "
            "structural zero, so moving it would produce a counterfactual resting on a "
            "value the model has effectively never observed."
        ),
        "n_integer_features": n_int,
        "constraints": table,
    }
    out = ARTIFACTS_DIR / "cf_constraints.json"
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nSaved: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
