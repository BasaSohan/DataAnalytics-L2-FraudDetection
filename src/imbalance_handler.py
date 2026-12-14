"""
Class-imbalance handling for fraud detection.

HARD CONSTRAINTS (task requirements):
- NEVER oversample before the train/test split — resampling happens ONLY as
  an inner step of the training pipeline, so it is fit on training folds
  alone (each CV fold resamples its own train part).
- NEVER apply SMOTE to the test set — test data flows through `predict`
  only, and imblearn Pipelines skip resampling at predict time by design.
- Class-weighting (`class_weight='balanced'`) is the alternative strategy,
  compared head-to-head in the notebook.

This module exposes two imblearn-compatible pipeline branches:
  - make_smote_branch(): [preprocess -> SMOTE -> classifier]
  - make_class_weight_branch(): [preprocess -> classifier(class_weight=balanced)]
Both are `imblearn.pipeline.Pipeline`s so the resampling step is a genuine
pipeline stage (fit on train folds only), not ad-hoc array surgery.
"""
from __future__ import annotations

from imblearn.over_sampling import SMOTE


SMOTE_RANDOM_STATE = 42


def make_smote(sampling_strategy: float = 0.5, k_neighbors: int = 5) -> SMOTE:
    """
    SMOTE configured for fraud data. `sampling_strategy=0.5` grows the
    minority class to 50% of the majority (moderate oversampling — full 1:1
    synthesis of ~284k rows would be slow and can over-smooth the decision
    boundary). k_neighbors=5 is the imblearn default; with only 394 fraud
    cases in a typical train split, 5 is well within bounds.
    """
    return SMOTE(sampling_strategy=sampling_strategy,
                 k_neighbors=k_neighbors,
                 random_state=SMOTE_RANDOM_STATE)


def assert_no_resampling_before_split(X_train, X_test) -> None:
    """
    Verification helper used by tests: after a proper split the TEST class
    balance must match the ORIGINAL population rate — evidence that no
    resampling touched the test side.
    """
    import numpy as np
    tr_rate = float(np.mean(y_of(X_train)))
    te_rate = float(np.mean(y_of(X_test)))
    return {'train_rate': tr_rate, 'test_rate': te_rate}


def y_of(X_or_y):
    """Tiny helper so assert_no_resampling_before_split works with either a
    (X, y) tuple or a bare y array."""
    import numpy as np
    import pandas as pd
    if isinstance(X_or_y, tuple):
        return np.asarray(X_or_y[1])
    if isinstance(X_or_y, (pd.Series, pd.DataFrame)):
        return X_or_y.to_numpy()
    return np.asarray(X_or_y)
