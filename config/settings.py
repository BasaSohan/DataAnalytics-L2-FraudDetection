"""
Central configuration for the fraud-detection project.

All paths resolve from PROJECT_ROOT so notebooks, tests, scripts, and the
Streamlit app work regardless of the caller's working directory.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Data paths
# ---------------------------------------------------------------------------
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

RAW_CSV = RAW_DATA_DIR / 'creditcard.csv'
PROCESSED_CSV = PROCESSED_DATA_DIR / 'transactions_processed.csv'
MODEL_COMPARISON_PATH = PROCESSED_DATA_DIR / 'model_comparison.csv'

# ---------------------------------------------------------------------------
# Dataset metadata (documented source & target)
# ---------------------------------------------------------------------------
DATASET = {
    'name': 'Credit Card Fraud Detection (Kaggle / ULB Machine Learning Group)',
    'source': ('https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud — '
               'transactions made by European cardholders in September 2013; '
               'features V1..V28 are PCA components (confidentiality), plus '
               '`Time` (seconds since first transaction) and `Amount` (EUR).'),
    'license': 'Kaggle dataset terms; original data provided by the ULB '
               'Machine Learning Group (Worldline / ULB research collaboration)',
    'target': 'class — 1 = fraudulent transaction, 0 = legitimate',
    'n_rows': 284807,
    'n_cols': 31,
    'fraud_rate': 0.00173,  # 492 / 284807
}

TARGET = 'class'

# Identifier-like columns: `time` is a dataset-order marker, not a feature a
# deployed model could reliably use at scoring time (it encodes collection
# order, and time-of-day patterns were checked in the notebook). Dropped to
# prevent leakage from collection artifacts.
DROP_COLS = ['time']

RANDOM_SEED = 42
TEST_SIZE = 0.2          # stratified 80/20 split
CV_FOLDS = 5

# Class-weighting / SMOTE are mutually exclusive strategies compared in the
# notebook; SMOTE is applied ONLY inside the training pipeline (fit on train
# folds), never on test data.
USE_SMOTE_IN_CV = True

MODELS_DIR = PROJECT_ROOT / 'models'
MODELS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_BUNDLE_PATH = MODELS_DIR / 'fraud_detector.joblib'

# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
OUTPUTS_DIR = PROJECT_ROOT / 'outputs'
FIGURES_DIR = OUTPUTS_DIR / 'figures'
REPORTS_DIR = OUTPUTS_DIR / 'figures' / '..' / 'reports'
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
HTML_REPORT_PATH = REPORTS_DIR / 'fraud_detection_report.html'

# Cost-sensitive evaluation assumptions (documented, adjustable):
# - FN (missed fraud): the fraud amount is lost, plus chargeback/ops overhead.
# - FP (false alarm): manual review cost per flagged legitimate transaction.
COST_FN_MARGIN = 1.25      # total FN cost = fraud amount * this multiplier
COST_FP_REVIEW = 5.0       # EUR cost of reviewing one legitimate transaction

# Risk tiers for the dashboard / risk_scoring module (score = P(fraud), 0..1)
RISK_TIER_BINS = [0.0, 0.05, 0.20, 0.60, 1.0]
RISK_TIER_LABELS = ['low', 'elevated', 'high', 'critical']
