"""
Model training for fraud detection — leakage-safe imblearn Pipelines.

Structure of every model:
    imblearn Pipeline([
        ('preprocess', FraudPreprocessor),   # scaler, fit on train folds only
        ('resample',   SMOTE | passthrough), # train-fold-only when present
        ('classifier', LogisticRegression | RandomForestClassifier),
    ])

- Stratified split preserves the ~0.17% fraud rate in train and test.
- SMOTE lives INSIDE the pipeline → applied only to whichever training data
  the pipeline is being fit on (per CV fold), never to test/eval data.
- Metric discipline: PR-AUC is the primary selection metric (task requires
  accuracy NOT be primary); ROC-AUC, F1, precision, recall accompany it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_score, r2_score,  # noqa: F401
                             recall_score, roc_auc_score)

from config.settings import CV_FOLDS, RANDOM_SEED
from data_preprocessing import FraudPreprocessor
from imbalance_handler import make_smote


MODEL_NAMES = ['logistic_regression', 'random_forest']


def _classifier(name: str, class_weight=None):
    if name == 'logistic_regression':
        return LogisticRegression(
            class_weight=class_weight, max_iter=2000,
            random_state=RANDOM_SEED)
    if name == 'random_forest':
        return RandomForestClassifier(
            n_estimators=200, class_weight=class_weight,
            random_state=RANDOM_SEED, n_jobs=4)
    raise ValueError(f'unknown model name: {name}')


def build_pipeline(model_name: str, strategy: str = 'class_weight',
                   smote_ratio: float = 0.5) -> ImbPipeline:
    """
    strategy:
      - 'class_weight' → classifier with class_weight='balanced', no SMOTE
      - 'smote'        → plain classifier + SMOTE inside the pipeline
      - 'none'         → plain classifier (imbalance-naive baseline)
    """
    if model_name not in MODEL_NAMES:
        raise ValueError(f'unknown model: {model_name}')

    if strategy == 'class_weight':
        clf = _classifier(model_name, class_weight='balanced')
        return ImbPipeline([('preprocess', FraudPreprocessor()),
                            ('classifier', clf)])
    if strategy == 'smote':
        clf = _classifier(model_name, class_weight=None)
        return ImbPipeline([('preprocess', FraudPreprocessor()),
                            ('resample', make_smote(sampling_strategy=smote_ratio)),
                            ('classifier', clf)])
    if strategy == 'none':
        clf = _classifier(model_name, class_weight=None)
        return ImbPipeline([('preprocess', FraudPreprocessor()),
                            ('classifier', clf)])
    raise ValueError(f'unknown strategy: {strategy}')


def train_model(X_raw: pd.DataFrame, y: np.ndarray, model_name: str,
                strategy: str = 'class_weight') -> ImbPipeline:
    """Fit the leakage-safe pipeline on the TRAIN split."""
    pipe = build_pipeline(model_name, strategy)
    pipe.fit(X_raw, y)
    return pipe


def predict_labels(pipe, X_raw: pd.DataFrame) -> np.ndarray:
    """Hard labels at the default 0.5 threshold (test data never resampled)."""
    return pipe.predict(X_raw)


def predict_proba(pipe, X_raw: pd.DataFrame) -> np.ndarray:
    """P(fraud) — used for threshold optimization and risk scoring."""
    return pipe.predict_proba(X_raw)[:, 1]


def cross_validate(X_raw: pd.DataFrame, y: np.ndarray, model_name: str,
                   strategy: str = 'class_weight',
                   folds: int = CV_FOLDS) -> dict:
    """
    Stratified CV on TRAIN only. Each fold clones the whole pipeline —
    scaler refit, SMOTE re-synthesized, classifier refit — so no fold's
    validation rows influence any statistic. Returns fold-level PR-AUC /
    ROC-AUC / F1 / recall / precision (aggregated + per fold).
    """
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_SEED)
    y = np.asarray(y)
    per_fold = {'pr_auc': [], 'roc_auc': [], 'f1': [], 'recall': [], 'precision': []}

    for tr_idx, va_idx in skf.split(X_raw, y):
        p = clone(build_pipeline(model_name, strategy))
        p.fit(X_raw.iloc[tr_idx], y[tr_idx])
        proba = p.predict_proba(X_raw.iloc[va_idx])[:, 1]
        pred = (proba >= 0.5).astype(int)
        yv = y[va_idx]
        per_fold['pr_auc'].append(average_precision_score(yv, proba))
        per_fold['roc_auc'].append(roc_auc_score(yv, proba))
        per_fold['f1'].append(f1_score(yv, pred, zero_division=0))
        per_fold['recall'].append(recall_score(yv, pred, zero_division=0))
        per_fold['precision'].append(precision_score(yv, pred, zero_division=0))

    return {k: {'mean': float(np.mean(v)), 'std': float(np.std(v)), 'folds': v}
            for k, v in per_fold.items()}


def save_bundle(pipe, meta: dict, path=None):
    """Persist the fitted pipeline + metadata as one joblib bundle."""
    import joblib
    from config.settings import MODEL_BUNDLE_PATH
    path = path or MODEL_BUNDLE_PATH
    joblib.dump({'pipeline': pipe, 'meta': meta}, path)
    return path


def write_comparison(rows: list, path=None) -> pd.DataFrame:
    """Model-comparison table -> data/processed/model_comparison.csv."""
    import joblib  # noqa: F401
    from config.settings import MODEL_COMPARISON_PATH
    path = path or MODEL_COMPARISON_PATH
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def load_bundle(path=None) -> dict:
    import joblib
    from config.settings import MODEL_BUNDLE_PATH
    path = path or MODEL_BUNDLE_PATH
    return joblib.load(path)
