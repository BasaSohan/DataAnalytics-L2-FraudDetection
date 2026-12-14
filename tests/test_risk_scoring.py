"""Tests for risk_scoring: scoring, tiers, actions."""
import numpy as np


def test_score_one_valid(trained_pipe):
    from risk_scoring import RiskScorer, FEATURE_ORDER
    scorer = RiskScorer(trained_pipe)
    features = {f'v{i}': 0.1 * (i % 3) for i in range(1, 29)}
    features['amount'] = 120.0
    r = scorer.score_one(features)
    assert 0 <= r['fraud_probability'] <= 1
    assert r['risk_tier'] in ['low', 'elevated', 'high', 'critical']
    assert r['n_features_used'] == len(FEATURE_ORDER)


def test_score_one_missing_feature_rejected(trained_pipe):
    from risk_scoring import RiskScorer
    scorer = RiskScorer(trained_pipe)
    bad = {'v1': 0.1, 'amount': 50.0}
    try:
        scorer.score_one(bad)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_risk_tiers_monotone(trained_pipe):
    """Higher-signal features → higher fraud probability → higher tier."""
    from risk_scoring import RiskScorer
    scorer = RiskScorer(trained_pipe)
    benign = {f'v{i}': 0.0 for i in range(1, 29)}; benign['amount'] = 50.0
    fraudy = {f'v{i}': 0.0 for i in range(1, 29)}
    fraudy['v1'], fraudy['v2'], fraudy['v14'] = 3.0, -2.5, 4.0
    fraudy['amount'] = 1500.0
    p_benign = scorer.score_one(benign)['fraud_probability']
    p_fraudy = scorer.score_one(fraudy)['fraud_probability']
    assert p_fraudy > p_benign


def test_score_frame_batch(trained_pipe, synth_split):
    from risk_scoring import RiskScorer
    scorer = RiskScorer(trained_pipe)
    scored = scorer.score_frame(synth_split['X_test'])
    assert len(scored) == len(synth_split['X_test'])
    assert set(scored['risk_tier']) <= {'low', 'elevated', 'high', 'critical'}
    assert set(scored['recommended_action']) <= {
        'approve', 'approve + monitor',
        'step-up authentication / hold for review',
        'decline + fraud analyst alert'}


def test_score_frame_respects_original_distribution(synth_split, trained_pipe):
    """Scoring must not alter the input rows (no resampling at inference)."""
    from risk_scoring import RiskScorer
    scorer = RiskScorer(trained_pipe)
    before = synth_split['X_test']['v14'].copy()
    scorer.score_frame(synth_split['X_test'])
    assert synth_split['X_test']['v14'].equals(before)
