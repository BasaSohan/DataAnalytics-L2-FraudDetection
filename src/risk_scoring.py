"""
Transaction risk scoring — turns P(fraud) into deployable decisions.

- `RiskScorer` wraps the trained pipeline: validate → score → tier → advise.
- `calibration_report` assesses how well predicted probabilities match
  observed fraud frequencies (Brier score + binned reliability table).
- Tier thresholds come from config and are tunable per business appetite.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config.settings import RISK_TIER_BINS, RISK_TIER_LABELS


FEATURE_ORDER = [f'v{i}' for i in range(1, 29)] + ['amount']


class RiskScorer:
    """Score single transactions or batches; produce tiers + actions."""

    def __init__(self, pipe, tier_bins=None, tier_labels=None):
        self.pipe = pipe
        self.tier_bins = tier_bins or RISK_TIER_BINS
        self.tier_labels = tier_labels or RISK_TIER_LABELS

    def score_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        """X: raw feature frame (v1..v28, amount). Returns scored table."""
        proba = self.pipe.predict_proba(X)[:, 1]
        out = X.copy()
        out['fraud_probability'] = proba
        out['risk_tier'] = pd.cut(out['fraud_probability'],
                                  bins=self.tier_bins,
                                  labels=self.tier_labels,
                                  include_lowest=True).astype(str)
        out['recommended_action'] = out['risk_tier'].map(self._action)
        return out

    def score_one(self, features: dict) -> dict:
        """features: {v1..v28, amount}. Validates + scores + tiers."""
        missing = [c for c in FEATURE_ORDER if c not in features]
        if missing:
            raise ValueError(f'missing features: {missing[:5]}...')
        row = pd.DataFrame([features])[FEATURE_ORDER]
        proba = float(self.pipe.predict_proba(row)[0, 1])
        tier = str(pd.cut([proba], bins=self.tier_bins, labels=self.tier_labels,
                          include_lowest=True)[0])
        return {
            'fraud_probability': proba,
            'risk_tier': tier,
            'recommended_action': self._action(tier),
            'n_features_used': len(FEATURE_ORDER),
        }

    @staticmethod
    def _action(tier: str) -> str:
        return {
            'low': 'approve',
            'elevated': 'approve + monitor',
            'high': 'step-up authentication / hold for review',
            'critical': 'decline + fraud analyst alert',
        }[tier]


def calibration_report(y_true: np.ndarray, y_proba: np.ndarray,
                       n_bins: int = 8) -> dict:
    """
    Model-calibration assessment: do predicted P(fraud) match observed
    fraud rates? Brier score + per-bin reliability table.
    """
    from sklearn.metrics import brier_score_loss
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    bins = np.quantile(y_proba, np.linspace(0, 1, n_bins + 1))
    bins[0], bins[-1] = 0.0, 1.0 + 1e-9
    rows = []
    for i in range(n_bins):
        m = (y_proba >= bins[i]) & (y_proba < bins[i + 1])
        if m.sum() == 0:
            continue
        rows.append({
            'bin': f'{bins[i]:.4f}–{bins[i+1]:.4f}',
            'n': int(m.sum()),
            'predicted_prob': float(y_proba[m].mean()),
            'observed_fraud_rate': float(y_true[m].mean()),
        })
    return {
        'brier_score': float(brier_score_loss(y_true, y_proba)),
        'reliability': pd.DataFrame(rows),
        'note': ('Well-calibrated → observed_fraud_rate ≈ predicted_prob per '
                 'bin. In extreme imbalance, few bins contain fraud, so '
                 'high-risk bins may be empty in the tail.'),
    }
