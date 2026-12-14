"""Tests for data_preprocessing: validation, proportions, feature frame."""
import numpy as np
import pandas as pd


def test_validate_transactions_ok(synth):
    from data_preprocessing import validate_transactions
    v = validate_transactions(synth)
    assert v['ok'] is True
    assert v['n_rows'] == len(synth)
    assert v['missing_expected_cols'] == []
    assert v['n_duplicate_rows'] == 0


def test_validate_catches_missing_column(synth):
    from data_preprocessing import validate_transactions
    broken = synth.drop(columns=['v14'])
    v = validate_transactions(broken)
    assert v['ok'] is False
    assert 'v14' in v['missing_expected_cols']


def test_class_proportions(synth):
    from data_preprocessing import class_proportions
    p = class_proportions(synth)
    fraud_row = p[p['class'] == 1].iloc[0]
    legit_row = p[p['class'] == 0].iloc[0]
    assert legit_row['n'] > fraud_row['n'] * 10   # strongly imbalanced
    assert 0 < fraud_row['pct'] < 10


def test_feature_frame_excludes_target_and_time(synth):
    from data_preprocessing import make_feature_frame
    X, y = make_feature_frame(synth)
    assert 'class' not in X.columns
    assert 'time' not in X.columns
    assert set(y.unique()) <= {0, 1}
    assert len(X) == len(y)


def test_amount_stats(synth):
    from data_preprocessing import amount_stats
    s = amount_stats(synth)
    assert s['fraud']['mean'] > s['legit']['mean']  # by construction
    assert s['fraud']['median'] > 0


def test_hour_of_day_bounded(synth):
    from data_preprocessing import hour_of_day
    h = hour_of_day(synth)
    assert ((h >= 0) & (h < 24)).all()
