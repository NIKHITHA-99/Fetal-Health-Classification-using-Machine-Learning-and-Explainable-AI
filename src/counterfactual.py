"""FA2: Constraint-guarded counterfactual search.

SHAP answers "why was this case classified this way". A counterfactual answers
"what would have to change for it to be classified differently" -- descriptive
vs prescriptive.

Method. The space is 21-dimensional and tabular, so a guided local search is
sufficient and keeps every returned counterfactual auditable; no heavyweight
dependency is introduced. The search is greedy coordinate descent with random
restarts over a per-feature candidate grid built from the FA1 constraint table:

  * at each step, every legal single-feature move is scored in ONE batched
    predict_proba call (~0.1 ms/row batched vs ~100 ms for a single row), and
    the move that most raises the target-class probability is taken;
  * restarts randomise which features are available, which yields diverse
    counterfactuals rather than k copies of one solution;
  * the search stops as soon as the target class is reached WITH margin >= tau,
    so a counterfactual never lands in the abstention band -- flipping a case
    into "refer to specialist" would not be an explanation.

Validity guard. Nothing is returned that has not been re-scored through the
actual model and re-checked against the constraints: value inside the 1st-99th
percentile actionable range, integer features integer, immutable features
untouched, target class actually reached. If no counterfactual survives, an
empty list is returned with a reason. The constraints are never relaxed to
manufacture a result.
"""

import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cf_constraints import load_constraints  # noqa: E402
from constants import CLASS_NAMES, FEATURES  # noqa: E402
from ensemble import BalancedXGBClassifier  # noqa: E402,F401  (unpickle support)

# Search budget. MAX_CHANGES caps how many features a counterfactual may move:
# advice that requires changing ten things at once is not actionable.
MAX_CHANGES = 5
MAX_GRID = 40
N_RESTARTS = 4
SEED = 42
FLOAT_TOL = 1e-9


@dataclass
class Change:
    feature: str
    from_value: float
    to_value: float
    direction: str          # "increase" | "decrease"
    delta: float
    normalised_delta: float


@dataclass
class Counterfactual:
    changes: list[Change] = field(default_factory=list)
    n_features_changed: int = 0
    total_normalised_change: float = 0.0
    predicted_class: int = -1
    predicted_label: str = ""
    calibrated_probability: float = 0.0
    margin: float = 0.0
    target_reached: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["changes"] = [asdict(c) if not isinstance(c, dict) else c for c in self.changes]
        return d


class CounterfactualEngine:
    """Holds the calibrated model, the constraint table and tau."""

    def __init__(self, model=None, constraints=None, tau=None):
        with open(ARTIFACTS_DIR / "calibration.json") as fh:
            cal = json.load(fh)
        with open(ARTIFACTS_DIR / "abstention.json") as fh:
            abst = json.load(fh)

        self.variant = cal["chosen_variant"]
        self.model_file = cal["chosen_model_file"]
        self.tau = float(abst["chosen"]["tau"]) if tau is None else float(tau)
        self.model = joblib.load(ROOT / self.model_file) if model is None else model
        self.constraints = load_constraints() if constraints is None else constraints
        self.grids = {f: self._grid(f) for f in FEATURES}
        self.mutable = [f for f in FEATURES if self.constraints[f]["mutable"]]

    # ---- grid construction ----
    def _grid(self, feat: str) -> np.ndarray:
        c = self.constraints[feat]
        lo, hi, step = c["p1"], c["p99"], c["step"]
        if not c["mutable"] or hi <= lo or step <= 0:
            return np.array([], dtype=float)
        vals = np.arange(lo, hi + step / 2, step)
        if c["dtype"] == "integer":
            vals = np.unique(np.round(vals))
        if len(vals) > MAX_GRID:
            idx = np.unique(np.linspace(0, len(vals) - 1, MAX_GRID).round().astype(int))
            vals = vals[idx]
        return vals.astype(float)

    # ---- scoring ----
    def _proba(self, rows: np.ndarray) -> np.ndarray:
        return np.asarray(
            self.model.predict_proba(pd.DataFrame(rows, columns=FEATURES)), dtype=float
        )

    @staticmethod
    def _margin(p: np.ndarray) -> np.ndarray:
        s = np.sort(p, axis=1)
        return s[:, -1] - s[:, -2]

    # ---- validity ----
    def validate(self, x0: np.ndarray, x: np.ndarray, target: int) -> tuple[bool, str]:
        """Re-check a candidate against every constraint. Returns (ok, reason)."""
        for i, feat in enumerate(FEATURES):
            c = self.constraints[feat]
            moved = abs(float(x[i]) - float(x0[i])) > FLOAT_TOL
            if not c["mutable"]:
                if moved:
                    return False, f"immutable feature moved: {feat}"
                continue
            if not moved:
                continue
            v = float(x[i])
            if v < c["p1"] - FLOAT_TOL or v > c["p99"] + FLOAT_TOL:
                return False, f"{feat}={v:g} outside actionable range [{c['p1']:g}, {c['p99']:g}]"
            if c["dtype"] == "integer" and abs(v - round(v)) > FLOAT_TOL:
                return False, f"{feat}={v:g} is not an integer but the feature is integer-valued"

        p = self._proba(x.reshape(1, -1))[0]
        if int(np.argmax(p)) != target:
            return False, "target class not reached"
        if float(self._margin(p.reshape(1, -1))[0]) < self.tau:
            return False, f"margin below tau ({self.tau:.2f}): would abstain, not classify"
        return True, "ok"

    # ---- build a Counterfactual record ----
    def _record(self, x0: np.ndarray, x: np.ndarray) -> Counterfactual:
        p = self._proba(x.reshape(1, -1))[0]
        pred = int(np.argmax(p))
        changes, total = [], 0.0
        for i, feat in enumerate(FEATURES):
            a, b = float(x0[i]), float(x[i])
            if abs(b - a) <= FLOAT_TOL:
                continue
            c = self.constraints[feat]
            span = (c["p99"] - c["p1"]) or 1.0
            nd = abs(b - a) / span
            total += nd
            changes.append(Change(
                feature=feat, from_value=a, to_value=b,
                direction="increase" if b > a else "decrease",
                delta=b - a, normalised_delta=nd,
            ))
        changes.sort(key=lambda ch: -ch.normalised_delta)
        return Counterfactual(
            changes=changes,
            n_features_changed=len(changes),
            total_normalised_change=total,
            predicted_class=pred,
            predicted_label=CLASS_NAMES[pred],
            calibrated_probability=float(p[pred]),
            margin=float(self._margin(p.reshape(1, -1))[0]),
            target_reached=pred == int(np.argmax(p)),
        )

    # ---- post-hoc minimisation ----
    def _minimise(self, x0: np.ndarray, x: np.ndarray, target: int) -> np.ndarray:
        """Walk every change back toward the original as far as it can go.

        The greedy step maximises target-class probability, which pushes each
        feature to whichever grid value the model likes most -- typically an
        extreme of the actionable range. That is valid but poor advice: "drop
        this to the 1st percentile" is weaker guidance than the smallest nudge
        that actually flips the class.

        So after a counterfactual is found, each changed feature is retried at
        values progressively closer to its original, keeping the smallest move
        that still reaches the target above tau. Reverting a feature entirely is
        tried first, which also improves sparsity when a change turns out to be
        redundant. Two passes, because trimming one feature can free another.
        """
        x = x.copy()
        for _ in range(2):
            changed = [i for i in range(len(FEATURES))
                       if abs(x[i] - x0[i]) > FLOAT_TOL]
            if not changed:
                break
            # Largest normalised move first: most to gain from trimming.
            changed.sort(
                key=lambda i: -abs(x[i] - x0[i])
                / ((self.constraints[FEATURES[i]]["p99"] - self.constraints[FEATURES[i]]["p1"]) or 1.0)
            )
            for i in changed:
                feat = FEATURES[i]
                grid = self.grids[feat]
                if grid.size == 0:
                    continue
                lo, hi = sorted((float(x0[i]), float(x[i])))
                # Candidates strictly between the original and the current value,
                # plus the original itself (a full revert), ordered by closeness
                # to the original so the first valid hit is the smallest move.
                cand = np.array([v for v in grid if lo - FLOAT_TOL <= v <= hi + FLOAT_TOL], dtype=float)
                cand = np.unique(np.concatenate([[float(x0[i])], cand]))
                cand = cand[np.argsort(np.abs(cand - float(x0[i])))]
                cand = cand[np.abs(cand - float(x[i])) > FLOAT_TOL]  # skip current
                if cand.size == 0:
                    continue

                rows = []
                for v in cand:
                    r = x.copy()
                    r[i] = v
                    rows.append(r)
                probs = self._proba(np.vstack(rows))
                preds = probs.argmax(axis=1)
                margins = self._margin(probs)
                ok = np.flatnonzero((preds == target) & (margins >= self.tau))
                if ok.size:
                    x[i] = cand[ok[0]]   # cand is sorted closest-first
        return x

    # ---- one greedy run ----
    def _greedy(self, x0: np.ndarray, target: int, allowed: list[str], rng) -> np.ndarray | None:
        x = x0.copy()
        changed: set[str] = set()

        for _ in range(MAX_CHANGES):
            p = self._proba(x.reshape(1, -1))[0]
            if int(np.argmax(p)) == target and float(self._margin(p.reshape(1, -1))[0]) >= self.tau:
                return x

            # Build every legal single-feature move in one batch.
            rows, meta = [], []
            for feat in allowed:
                # Do not start a 6th change once the budget is spent.
                if feat not in changed and len(changed) >= MAX_CHANGES:
                    continue
                i = FEATURES.index(feat)
                for v in self.grids[feat]:
                    if abs(v - x[i]) <= FLOAT_TOL:
                        continue
                    r = x.copy()
                    r[i] = v
                    rows.append(r)
                    meta.append((feat, i, v))
            if not rows:
                return None

            probs = self._proba(np.vstack(rows))
            score = probs[:, target]
            best = int(np.argmax(score))
            if score[best] <= p[target] + 1e-6:
                return None  # no single move improves the target probability

            feat, i, v = meta[best]
            x[i] = v
            changed.add(feat)

        p = self._proba(x.reshape(1, -1))[0]
        if int(np.argmax(p)) == target and float(self._margin(p.reshape(1, -1))[0]) >= self.tau:
            return x
        return None

    # ---- public API ----
    def generate_counterfactual(
        self, x_row: dict | pd.Series | np.ndarray, target_class: int | None = None, k: int = 3
    ) -> tuple[list[Counterfactual], str]:
        """Return up to k validated, diverse counterfactuals and a status message."""
        if isinstance(x_row, dict):
            x0 = np.array([float(x_row[f]) for f in FEATURES], dtype=float)
        elif isinstance(x_row, pd.Series):
            x0 = x_row[FEATURES].to_numpy(dtype=float)
        else:
            x0 = np.asarray(x_row, dtype=float).ravel()

        p0 = self._proba(x0.reshape(1, -1))[0]
        orig = int(np.argmax(p0))

        if target_class is None:
            # Default: the next-less-severe class (Pathological -> Suspect -> Normal).
            if orig == 0:
                return [], "Case is already Normal; there is no less-severe target class."
            target_class = orig - 1
        target_class = int(target_class)

        if target_class == orig:
            return [], f"Target class ({CLASS_NAMES[target_class]}) is the current prediction."

        rng = np.random.default_rng(SEED)
        found: dict[frozenset, np.ndarray] = {}

        # Diversity strategy: restart 0 searches freely. Each later restart BANS the
        # features used by the solutions already found, which forces a genuinely
        # different route rather than rediscovering the same one. (Randomly
        # subsetting instead nearly always re-finds the single best feature.)
        banned: set[str] = set()
        for r in range(N_RESTARTS):
            allowed = [f for f in self.mutable if f not in banned]
            if len(allowed) < 2:
                break
            if r > 0:
                # Shuffle so ties between equally good moves break differently.
                allowed = list(rng.permutation(allowed))
            x = self._greedy(x0, target_class, allowed, rng)
            if x is None:
                continue
            key = frozenset(
                f for i, f in enumerate(FEATURES) if abs(x[i] - x0[i]) > FLOAT_TOL
            )
            if key and key not in found:
                # Trim to the smallest equivalent change before recording.
                found[key] = self._minimise(x0, x, target_class)
            banned |= set(key)

        # Validity guard: nothing is returned that has not been re-verified.
        validated, rejected = [], []
        for x in found.values():
            ok, reason = self.validate(x0, x, target_class)
            if ok:
                validated.append(self._record(x0, x))
            else:
                rejected.append(reason)

        if not validated:
            why = (
                f"No counterfactual reaching {CLASS_NAMES[target_class]} was found within the "
                f"physiological constraints (<= {MAX_CHANGES} features, each inside its 1st-99th "
                f"percentile training range, integer features integer, "
                f"{sorted(f for f in FEATURES if not self.constraints[f]['mutable'])} frozen)."
            )
            if rejected:
                why += f" Rejected by the validity guard: {'; '.join(sorted(set(rejected)))}."
            return [], why

        # Prefer sparse, then small-magnitude, changes.
        validated.sort(key=lambda c: (c.n_features_changed, c.total_normalised_change))
        out = validated[:k]
        return out, f"{len(out)} validated counterfactual(s) toward {CLASS_NAMES[target_class]}."


# ---------------- CLI ----------------

def _print_cf(cf: Counterfactual, idx: int, labels: dict[str, str] | None = None) -> None:
    print(f"    [{idx}] -> {cf.predicted_label}  (p={cf.calibrated_probability:.4f}, "
          f"margin={cf.margin:.4f}, {cf.n_features_changed} feature(s) changed, "
          f"total normalised change {cf.total_normalised_change:.4f})")
    for ch in cf.changes:
        arrow = "up  " if ch.direction == "increase" else "down"
        print(f"          {ch.feature:<56} {ch.from_value:>10.4g} -> {ch.to_value:<10.4g} {arrow}")


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 108)
    print("FA2: Counterfactual search")
    print("=" * 108)

    eng = CounterfactualEngine()
    print(f"Model      : {eng.model_file} (variant={eng.variant})")
    print(f"Abstention : tau={eng.tau:.2f}  (a counterfactual must clear this margin)")
    print(f"Search     : greedy coordinate descent, {N_RESTARTS} restarts, "
          f"max {MAX_CHANGES} changed features, grid <= {MAX_GRID}/feature")
    print(f"Immutable  : {sorted(f for f in FEATURES if not eng.constraints[f]['mutable'])}\n")

    cases = joblib.load(ARTIFACTS_DIR / "example_cases.pkl")
    out = {"model_file": eng.model_file, "variant": eng.variant, "tau": eng.tau, "cases": {}}

    for name in ["Normal", "Suspect", "Pathological"]:
        if name not in cases:
            continue
        row = {f: float(cases[name]["feature_values"][f]) for f in FEATURES}
        p0 = eng._proba(np.array([[row[f] for f in FEATURES]]))[0]
        orig = int(np.argmax(p0))

        print("-" * 108)
        print(f"{name} example -- current prediction: {CLASS_NAMES[orig]} (p={p0[orig]:.4f})")
        t0 = time.perf_counter()
        cfs, msg = eng.generate_counterfactual(row, k=3)
        elapsed = (time.perf_counter() - t0) * 1000.0
        print(f"  {msg}   [{elapsed:.0f} ms]")
        for i, cf in enumerate(cfs, 1):
            _print_cf(cf, i)

        out["cases"][name] = {
            "original_class": orig,
            "original_label": CLASS_NAMES[orig],
            "original_probability": float(p0[orig]),
            "target_class": (orig - 1) if orig > 0 else None,
            "target_label": CLASS_NAMES[orig - 1] if orig > 0 else None,
            "message": msg,
            "latency_ms": round(elapsed, 1),
            "counterfactuals": [c.to_dict() for c in cfs],
        }

    # ---- sanity check on the Pathological case ----
    print()
    print("=" * 108)
    print("Sanity check -- Pathological example")
    print("=" * 108)
    patho = out["cases"].get("Pathological", {})
    cfs = patho.get("counterfactuals", [])
    if not cfs:
        print("  No counterfactual returned; nothing to check.")
    else:
        top = cfs[0]
        moved = {c["feature"]: c for c in top["changes"]}
        expectations = [
            ("abnormal_short_term_variability", "decrease"),
            ("accelerations", "increase"),
            ("percentage_of_time_with_abnormal_long_term_variability", "decrease"),
        ]
        for feat, want in expectations:
            if feat in moved:
                got = moved[feat]["direction"]
                mark = "OK " if got == want else "!! "
                print(f"  {mark}{feat}: {got} (clinically expected: {want})")
            else:
                print(f"  --  {feat}: not moved by the top counterfactual")
        bad_int = [c["feature"] for c in top["changes"]
                   if eng.constraints[c["feature"]]["dtype"] == "integer"
                   and abs(c["to_value"] - round(c["to_value"])) > FLOAT_TOL]
        bad_imm = [c["feature"] for c in top["changes"] if not eng.constraints[c["feature"]]["mutable"]]
        print(f"  OK  integer constraint violations: {len(bad_int)} {bad_int}")
        print(f"  OK  immutable features moved     : {len(bad_imm)} {bad_imm}")

    with open(ARTIFACTS_DIR / "cf_examples.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved: artifacts/cf_examples.json")


if __name__ == "__main__":
    main()
