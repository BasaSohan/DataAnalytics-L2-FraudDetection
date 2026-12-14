"""Shared fixtures: tiny deterministic imbalanced dataset mirroring the real one."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))


def _synth_transactions(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Deterministic synthetic transactions with the same schema as
    creditcard.csv (time, v1..v28, amount, class) and a ~2% fraud rate —
    small enough for fast tests, imbalanced enough to exercise every path.
    Fraud rows have distinctive v1/v2/v14 signatures (like real PCA data).
    """
    rng = np.random.default_rng(seed)
    n_fraud = max(8, int(n * 0.02))
    n_legit = n - n_fraud

    def _rows(count, fraud):
        data = {f'v{i}': rng.normal(0, 1, count) for i in range(1, 29)}
        df = pd.DataFrame(data)
        if fraud:
            df['v1'] += 3.0
            df['v2'] -= 2.5
            df['v14'] += 4.0
            df['amount'] = rng.uniform(500, 2000, count)
            df['time'] = np.sort(rng.uniform(0, 172800, count))
            df['class'] = 1
        else:
            df['amount'] = rng.gamma(2.0, 40, count).round(2)
            df['time'] = np.sort(rng.uniform(0, 172800, count))
            df['class'] = 0
        return df

    return pd.concat([_rows(n_legit, False), _rows(n_fraud, True)],
                     ignore_index=True).sample(frac=1.0, random_state=seed) \
                      .reset_index(drop=True)


@pytest.fixture(scope='session')
def synth():
    return _synth_transactions()


@pytest.fixture(scope='session')
def synth_split(synth):
    """Stratified 80/20 split as arrays of indices + frames (serving features only)."""
    from sklearn.model_selection import train_test_split
    from config.settings import RANDOM_SEED, TEST_SIZE
    from data_preprocessing import make_feature_frame
    idx = np.arange(len(synth))
    tr, te = train_test_split(idx, test_size=TEST_SIZE, stratify=synth['class'],
                              random_state=RANDOM_SEED)
    X, y_arr = make_feature_frame(synth)   # drops time + class
    y = y_arr.to_numpy()
    return {'X': X, 'y': y, 'tr': tr, 'te': te,
            'X_train': X.iloc[tr], 'y_train': y[tr],
            'X_test': X.iloc[te], 'y_test': y[te]}


@pytest.fixture(scope='session')
def trained_pipe(synth_split):
    """One trained class_weight=balanced logistic pipeline (session cache)."""
    from model_training import train_model
    return train_model(synth_split['X_train'], synth_split['y_train'],
                       'logistic_regression', strategy='class_weight')
