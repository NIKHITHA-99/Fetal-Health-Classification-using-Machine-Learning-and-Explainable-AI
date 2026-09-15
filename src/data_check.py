"""Dataset sanity check for the Fetal Health Classification (UCI CTG) dataset.

Loads data/raw/fetal_health.csv and prints, in order:
  1. df.shape
  2. full column list with dtypes
  3. null count per column (with a clear "NO NULLS" line if there are none)
  4. df.duplicated().sum()
  5. value_counts() of fetal_health (raw counts and percentages)
  6. df.describe().T for all feature columns
  7. min and max of every feature, flagging any degenerate range
"""

from pathlib import Path
import sys

import pandas as pd

TARGET_COL = "fetal_health"
CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "fetal_health.csv"

EXPECTED_SHAPE = (2126, 22)
EXPECTED_CLASS_COUNTS = {1.0: 1655, 2.0: 295, 3.0: 176}


def section(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main() -> None:
    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:.6f}")

    if not CSV_PATH.exists():
        print(f"ERROR: dataset not found at {CSV_PATH}")
        sys.exit(1)

    df = pd.read_csv(CSV_PATH)

    section("1. df.shape")
    print(df.shape)
    if df.shape != EXPECTED_SHAPE:
        print(f"*** MISMATCH: expected shape {EXPECTED_SHAPE}, got {df.shape} ***")

    section("2. Columns with dtypes")
    for name, dtype in df.dtypes.items():
        print(f"{name:<45} {dtype}")

    section("3. Null count per column")
    nulls = df.isnull().sum()
    print(nulls)
    total_nulls = int(nulls.sum())
    if total_nulls == 0:
        print("\nNO NULLS")
    else:
        print(f"\n*** {total_nulls} NULL VALUES FOUND ***")

    section("4. df.duplicated().sum()")
    dupes = int(df.duplicated().sum())
    print(dupes)

    section("5. value_counts() of fetal_health")
    if TARGET_COL not in df.columns:
        print(f"*** MISMATCH: target column '{TARGET_COL}' not found ***")
    else:
        counts = df[TARGET_COL].value_counts().sort_index()
        pct = df[TARGET_COL].value_counts(normalize=True).sort_index() * 100
        print("Raw counts:")
        print(counts)
        print("\nPercentages:")
        for label in counts.index:
            print(f"{label}: {pct[label]:.4f}%")

        print("\nExpected vs actual class counts:")
        for label, expected in EXPECTED_CLASS_COUNTS.items():
            actual = int(counts.get(label, 0))
            flag = "" if actual == expected else "  *** MISMATCH ***"
            print(f"  {label} -> expected {expected}, actual {actual}{flag}")

    section("6. df.describe().T (feature columns)")
    feature_cols = [c for c in df.columns if c != TARGET_COL]
    print(df[feature_cols].describe().T)

    section("7. Min and max of every feature (degenerate range flags)")
    for col in feature_cols:
        col_min = df[col].min()
        col_max = df[col].max()
        flags = []
        if col_min == col_max:
            flags.append("CONSTANT")
        if (df[col] == 0).all():
            flags.append("ALL ZEROS")
        flag_str = ("  <-- DEGENERATE: " + ", ".join(flags)) if flags else ""
        print(f"{col:<45} min={col_min:<15} max={col_max:<15}{flag_str}")


if __name__ == "__main__":
    main()
