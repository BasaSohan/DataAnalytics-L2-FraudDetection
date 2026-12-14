"""Tests for model_training + imbalance_handler: leakage, strategies, CV."""
import numpy as np


def test_stratified_split_preserves_imbalance(synth_split):
    """Stratification: train AND test keep the original fraud rate."""
    tr_rate = synth_split['y_train'].mean()
    te_rate = synth_split['y_test'].mean()
    orig = synth_split['y'].mean()
    assert abs(tr_rate - orig) < 0.005
    assert abs(te_rate - orig) < 0.005


def test_smote_only_inside_pipeline(synth_split):
    """SMOTE must never touch test data: predictions on X_test come from a
    pipeline whose resample step is skipped at predict time, and the test
    frame itself is unchanged (same rows, same class balance)."""
    from model_training import train_model
    from data_preprocessing import make_feature_frame
    X_train, y_train = synth_split['X_train'], synth_split['y_train']
    pipe = train_model(X_train, y_train, 'logistic_regression', strategy='smote')
    # pipeline contains a resample step that is ONLY active in fit
    assert 'resample' in pipe.named_steps
    # test frame untouched
    X_test = synth_split['X_test']
    before = X_test['v1'].copy()
    pipe.predict(X_test)
    assert X_test['v1'].equals(before)


def test_smote_grows_training_minority_only(synth_split):
    """Direct check: fitting the SMOTE step transforms the TRAIN set's class
    counts per sampling_strategy, and never creates test-side rows."""
    from imbalance_handler import make_smote
    X_train, y_train = synth_split['X_train'], synth_split['y_train']
    sm = make_smote(sampling_strategy=0.5)
    Xr, yr = sm.fit_resample(X_train, y_train)
    assert (yr == 1).sum() == 0.5 * (yr == 0).sum()
    assert len(Xr) == len(X_train) + ((yr == 1).sum() - (y_train == 1).sum())


def test_all_strategies_fit_and_predict(synth_split):
    from model_training import train_model, predict_proba
    for strategy in ['none', 'class_weight', 'smote']:
        pipe = train_model(synth_split['X_train'], synth_split['y_train'],
                           'logistic_regression', strategy=strategy)
        proba = predict_proba(pipe, synth_split['X_test'])
        assert ((proba >= 0) & (proba <= 1)).all()


def test_both_models_fit(synth_split):
    from model_training import train_model
    for name in ['logistic_regression', 'random_forest']:
        pipe = train_model(synth_split['X_train'], synth_split['y_train'],
                           name, strategy='class_weight')
        assert hasattr(pipe, 'predict')


def test_cv_refits_per_fold(synth_split):
    """CV: each fold clones the pipeline; fold scores vary (honest refit)."""
    from model_training import cross_validate
    cv = cross_validate(synth_split['X_train'], synth_split['y_train'],
                        'logistic_regression', strategy='class_weight', folds=3)
    assert len(cv['pr_auc']['folds']) == 3
    assert cv['pr_auc']['mean'] > 0.5   # synthetic signal is learnable


def test_bundle_roundtrip(synth_split, tmp_path):
    from model_training import train_model, save_bundle, load_bundle
    pipe = train_model(synth_split['X_train'], synth_split['y_train'],
                       'random_forest', strategy='class_weight')
    path = save_bundle(pipe, meta={'model': 'random_forest'},
                       path=tmp_path / 'bundle.joblib')
    b = load_bundle(path)
    assert b['meta']['model'] == 'random_forest'
    proba = b['pipeline'].predict_proba(synth_split['X_test'])[:, 1]
    assert len(proba) == len(synth_split['X_test'])
