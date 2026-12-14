"""Tests for evaluation: metrics on ORIGINAL distribution, threshold, cost."""
import numpy as np


def test_accuracy_is_misleading_demo(synth_split):
    from evaluation import accuracy_is_misleading
    demo = accuracy_is_misleading(synth_split['y_test'])
    assert demo['trivial_all_legit_accuracy'] > 0.95   # trivially high
    assert demo['trivial_recall'] == 0.0               # catches nothing


def test_classification_metrics_values(synth_split, trained_pipe):
    from model_training import predict_labels, predict_proba
    from evaluation import classification_metrics
    y_test = synth_split['y_test']
    pred = predict_labels(trained_pipe, synth_split['X_test'])
    proba = predict_proba(trained_pipe, synth_split['X_test'])
    m = classification_metrics(y_test, pred, proba)
    assert 0 <= m['precision'] <= 1 and 0 <= m['recall'] <= 1
    assert 0 <= m['pr_auc'] <= 1 and 0 <= m['roc_auc'] <= 1
    assert 'accuracy' in m  # reported but NEVER the selection metric


def test_confusion_breakdown(synth_split, trained_pipe):
    from model_training import predict_labels
    from evaluation import confusion_breakdown
    pred = predict_labels(trained_pipe, synth_split['X_test'])
    b = confusion_breakdown(synth_split['y_test'], pred)
    total = sum(b[k] for k in ['true_negatives', 'false_positives',
                               'false_negatives', 'true_positives'])
    assert total == len(synth_split['y_test'])


def test_threshold_optimization_improves_f1(synth_split, trained_pipe):
    from model_training import predict_proba
    from evaluation import optimize_threshold, classification_metrics
    proba = predict_proba(trained_pipe, synth_split['X_test'])
    res = optimize_threshold(synth_split['y_test'], proba, objective='f1')
    m_default = classification_metrics(
        synth_split['y_test'], (proba >= 0.5).astype(int), proba)
    assert res['at_best']['f1'] >= m_default['f1'] - 1e-6
    assert 0 < res['best_threshold'] < 1


def test_cost_sensitive_penalizes_missed_fraud(synth_split, trained_pipe):
    from model_training import predict_labels
    from evaluation import cost_sensitive_eval
    pred = predict_labels(trained_pipe, synth_split['X_test'])
    amounts = synth_split['X_test']['amount'].to_numpy()
    c = cost_sensitive_eval(synth_split['y_test'], pred, amounts)
    assert c['fn_cost'] >= 0 and c['fp_cost'] >= 0
    assert abs(c['total_cost'] - (c['fn_cost'] + c['fp_cost'])) < 1e-6
    # synthetic fraud amounts are 500–2000 → one missed fraud dominates FPs
    assert c['fn_cost'] > c['fp_cost'] or c['fn_count'] == 0


def test_feature_importance_table(synth_split, trained_pipe):
    from evaluation import feature_importance_table
    from data_preprocessing import feature_columns
    imp = feature_importance_table(trained_pipe, feature_columns(synth_split['X']))
    assert len(imp) == len(synth_split['X'].columns)
    assert imp['importance'].iloc[0] >= imp['importance'].iloc[-1]
    # engineered signal features must rank high
    assert set(imp['feature'].head(5)) & {'v1', 'v2', 'v14'}


def test_calibration_report(synth_split, trained_pipe):
    from model_training import predict_proba
    from risk_scoring import calibration_report
    proba = predict_proba(trained_pipe, synth_split['X_test'])
    cal = calibration_report(synth_split['y_test'], proba, n_bins=4)
    assert 0 <= cal['brier_score'] <= 1
    assert len(cal['reliability']) >= 1
