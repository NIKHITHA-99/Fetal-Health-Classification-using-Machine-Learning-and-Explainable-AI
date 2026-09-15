"""M1: Train/test split and preprocessing contract.

Loads the raw CTG data, maps the target to integer classes, performs a stratified
train/test split, persists the four splits to data/processed/, and provides a
leakage assertion suite.

Critical constraint: NO scaler, NO resampling, NO class weighting anywhere in this
file. All of that belongs inside model Pipelines in M2 so it only ever fits on
training folds.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from constants import CLASS_NAMES, FEATURES, RANDOM_STATE, TARGET

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "fetal_health.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

# fetal_health 1.0/2.0/3.0 -> 0/1/2 (Normal/Suspect/Pathological)
LABEL_MAP = {1.0: 0, 2.0: 1, 3.0: 2}

TEST_SIZE = 0.2
INDEX_COL = "orig_index"


def load_data():
    """Read the raw CSV, map the target to integers, and return (X, y).

    Duplicate rows are retained deliberately (all 2126 rows kept).
    """
    df = pd.read_csv(RAW_CSV)

    n_dupes = int(df.duplicated().sum())
    print(
        f"NOTE: {n_dupes} duplicate rows retained as a documented choice "
        f"(keeping all {len(df)} rows; no de-duplication)."
    )

    y = df[TARGET].map(LABEL_MAP).astype(int)
    y.name = TARGET

    X = df.drop(columns=[TARGET])
    X = X[FEATURES]

    return X, y


def get_split():
    """Stratified 80/20 split; persist the four splits to data/processed/.

    Preserves the original dataframe index as an `orig_index` column in each file.
    Returns (X_train, X_test, y_train, y_test).
    """
    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    _save_with_index(X_train, PROCESSED_DIR / "X_train.csv")
    _save_with_index(X_test, PROCESSED_DIR / "X_test.csv")
    _save_with_index(y_train.to_frame(), PROCESSED_DIR / "y_train.csv")
    _save_with_index(y_test.to_frame(), PROCESSED_DIR / "y_test.csv")

    return X_train, X_test, y_train, y_test


def load_train_split():
    """Load ONLY the training split from data/processed/ (no test files touched).

    Returns (X_train, y_train) with the orig_index column dropped and the
    original dataframe index restored.
    """
    X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv")
    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv")

    X_train = X_train.set_index(INDEX_COL)
    X_train.index.name = None
    X_train = X_train[FEATURES]

    y_train = y_train.set_index(INDEX_COL)
    y_train.index.name = None
    y_series = y_train[TARGET].astype(int)
    y_series.name = TARGET

    return X_train, y_series


def _save_with_index(frame: pd.DataFrame, path: Path) -> None:
    out = frame.copy()
    out.insert(0, INDEX_COL, out.index)
    out.to_csv(path, index=False)


def _class_proportions(labels: pd.Series) -> pd.Series:
    return labels.value_counts(normalize=True).sort_index() * 100


def assert_no_leakage():
    """Load the four saved CSVs and assert integrity of the split.

    Raises AssertionError with a descriptive message on any failure.
    Returns a list of (description, passed_bool) for reporting.
    """
    X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv")
    X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv")
    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv")
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv")

    results = []

    # 1. Exact split sizes
    desc = f"len(X_train) == 1700 and len(X_test) == 426 (got {len(X_train)}, {len(X_test)})"
    ok = len(X_train) == 1700 and len(X_test) == 426
    results.append((desc, ok))
    assert ok, f"Split size mismatch: {desc}"

    # 2. No overlap of orig_index between train and test
    train_idx = set(X_train[INDEX_COL])
    test_idx = set(X_test[INDEX_COL])
    overlap = train_idx & test_idx
    desc = f"orig_index intersection between train and test is empty (got {len(overlap)} overlapping)"
    ok = len(overlap) == 0
    results.append((desc, ok))
    assert ok, f"Leakage: {len(overlap)} orig_index values appear in both train and test"

    # 2b. y files share the same orig_index as their X counterparts
    desc = "y_train/y_test orig_index align with X_train/X_test"
    ok = (
        list(y_train[INDEX_COL]) == list(X_train[INDEX_COL])
        and list(y_test[INDEX_COL]) == list(X_test[INDEX_COL])
    )
    results.append((desc, ok))
    assert ok, "orig_index of y files does not align with X files"

    # 3. Class proportions match full-dataset proportions within 1.5 pp
    _, y_full = load_data()
    full_prop = _class_proportions(y_full)
    train_prop = _class_proportions(y_train[TARGET])
    test_prop = _class_proportions(y_test[TARGET])

    train_dev = (train_prop - full_prop).abs().max()
    test_dev = (test_prop - full_prop).abs().max()
    desc = (
        f"train class proportions within 1.5pp of full (max dev {train_dev:.4f}pp)"
    )
    ok = train_dev <= 1.5
    results.append((desc, ok))
    assert ok, f"Train class proportions deviate by {train_dev:.4f}pp (> 1.5pp)"

    desc = f"test class proportions within 1.5pp of full (max dev {test_dev:.4f}pp)"
    ok = test_dev <= 1.5
    results.append((desc, ok))
    assert ok, f"Test class proportions deviate by {test_dev:.4f}pp (> 1.5pp)"

    # 4. No nulls in any saved file
    null_counts = {
        "X_train.csv": int(X_train.isnull().sum().sum()),
        "X_test.csv": int(X_test.isnull().sum().sum()),
        "y_train.csv": int(y_train.isnull().sum().sum()),
        "y_test.csv": int(y_test.isnull().sum().sum()),
    }
    total_nulls = sum(null_counts.values())
    desc = f"no nulls in any saved file (total nulls {total_nulls})"
    ok = total_nulls == 0
    results.append((desc, ok))
    assert ok, f"Nulls found in saved files: {null_counts}"

    return results


def _proportions_table(y_full, y_train, y_test) -> str:
    header = f"{'class':<14}{'full_n':>8}{'full_%':>10}{'train_n':>9}{'train_%':>10}{'test_n':>8}{'test_%':>10}"
    lines = [header, "-" * len(header)]
    for cls, name in enumerate(CLASS_NAMES):
        fn = int((y_full == cls).sum())
        tn = int((y_train == cls).sum())
        en = int((y_test == cls).sum())
        fp = fn / len(y_full) * 100
        tp = tn / len(y_train) * 100
        ep = en / len(y_test) * 100
        lines.append(
            f"{name:<14}{fn:>8}{fp:>9.4f}%{tn:>8}{tp:>9.4f}%{en:>7}{ep:>9.4f}%"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print("=" * 70)
    print("M1: Stratified split with leakage assertions")
    print("=" * 70)

    X_train, X_test, y_train, y_test = get_split()

    print("\n--- Shapes ---")
    print(f"X_train: {X_train.shape}   y_train: {y_train.shape}")
    print(f"X_test:  {X_test.shape}   y_test:  {y_test.shape}")

    X_full, y_full = load_data()
    print("\n--- Class counts and percentages: full / train / test ---")
    print(_proportions_table(y_full, y_train, y_test))

    print("\n--- Leakage assertions ---")
    results = assert_no_leakage()
    for desc, ok in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {desc}")

    print("\nAll assertions passed.")
