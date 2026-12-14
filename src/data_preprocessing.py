"""
Data loading, validation, and preprocessing for credit-card fraud detection.

Leakage discipline (structural, not by convention):
- `Time` (a dataset-order marker) is dropped before modeling — it encodes
  collection order, not a property of the transaction a deployed model could
  score reliably.
- The target `class` is never part of the feature frame.
- All fitted statistics (scaler mean/std) live inside a single sklearn
  `Pipeline` / `ColumnTransformer` that is fit on TRAIN data only; SMOTE is
  an inner pipeline step so it also only ever sees training folds
  (`src/imbalance_handler.py`). The test split always reflects the ORIGINAL
  imbalanced distribution.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config.settings import DROP_COLS, TARGET


# ---------------------------------------------------------------------------
# Inspection helpers (pure functions — no state, no leakage)
# ---------------------------------------------------------------------------

def load_raw(path=None) -> pd.DataFrame:
    from config.settings import RAW_CSV
    return pd.read_csv(path or RAW_CSV)


# Alias used by the notebook export step
PROCESSED_CSV_PATH = None


def processed_csv_path():
    from config.settings import PROCESSED_CSV
    return PROCESSED_CSV


def validate_transactions(df: pd.DataFrame) -> dict:
    """Structural validation of the transaction table."""
    expected_cols = {TARGET} | {f'v{i}' for i in range(1, 29)} | {'amount', 'time'}
    missing = sorted(c for c in expected_cols if c not in df.columns)
    return {
        'n_rows': int(len(df)),
        'n_cols': int(df.shape[1]),
        'n_duplicate_rows': int(df.duplicated().sum()),
        'n_null_cells': int(df.isna().sum().sum()),
        'missing_expected_cols': missing,
        'n_nonfinite_numeric': int(
            (~np.isfinite(df.select_dtypes('number').to_numpy())).sum()),
        'class_values': sorted(df[TARGET].unique().tolist()),
        'ok': bool(not missing and df[TARGET].isin([0, 1]).all()
                   and df.isna().sum().sum() == 0),
    }


def class_proportions(df: pd.DataFrame) -> pd.DataFrame:
    """Fraud vs legitimate counts/rates — the imbalance analysis (§2)."""
    counts = df[TARGET].value_counts().sort_index()
    rates = df[TARGET].value_counts(normalize=True).sort_index()
    out = pd.DataFrame({
        'class': counts.index,
        'label': ['legitimate (0)' if c == 0 else 'fraud (1)' for c in counts.index],
        'n': counts.values,
        'pct': (rates.values * 100).round(4),
    })
    out['imbalance_ratio'] = (counts.max() / counts.min()).round(1)
    return out


def feature_columns(df: pd.DataFrame) -> list:
    """Feature columns after dropping identifiers — target excluded."""
    return [c for c in df.columns if c not in DROP_COLS and c != TARGET]


def make_feature_frame(df: pd.DataFrame) -> tuple:
    """(X_raw, y): raw feature frame + target. Drops identifiers + target."""
    from config.settings import DROP_COLS as DC
    X = df.drop(columns=[c for c in DC if c in df.columns] + [TARGET])
    y = df[TARGET].astype(int)
    return X, y


def amount_stats(df: pd.DataFrame) -> dict:
    """Transaction-amount distribution stats (§3), split by class."""
    legit = df.loc[df[TARGET] == 0, 'amount']
    fraud = df.loc[df[TARGET] == 1, 'amount']
    return {
        'legit': {'mean': float(legit.mean()), 'median': float(legit.median()),
                  'max': float(legit.max()), 'std': float(legit.std())},
        'fraud': {'mean': float(fraud.mean()), 'median': float(fraud.median()),
                  'max': float(fraud.max()), 'std': float(fraud.std())},
    }


def hour_of_day(df: pd.DataFrame) -> pd.Series:
    """`Time` is seconds since the first transaction (~2 days of data).
    Convert to a 0-24 hour-of-day for the time-pattern analysis (§4)."""
    return ((df['time'] / 3600.0) % 24)


# ---------------------------------------------------------------------------
# Preprocessor (fit on train only) — scaling inside the pipeline
# ---------------------------------------------------------------------------

class FraudPreprocessor:
    """
    StandardScaler wrapper for the numeric feature frame.

    The dataset's V-features are already PCA outputs (unit-variance-ish);
    `amount` is not — scaling brings it onto the same footing for
    LogisticRegression and keeps RandomForest scale-insensitive.

    This object is ALWAYS used as the first step of an sklearn Pipeline that
    also contains the imbalance handler + classifier, so it is fit on train
    data only and the fitted scaler is embedded in the saved bundle.
    """

    def __init__(self):
        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler()

    def fit(self, X: pd.DataFrame, y=None) -> 'FraudPreprocessor':
        self.scaler.fit(X)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(X)

    def fit_transform(self, X: pd.DataFrame, y=None) -> np.ndarray:
        return self.fit(X, y).transform(X)
