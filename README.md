# Task 7 — Advanced Financial Transaction Fraud Detection

Oasis Infobyte Data Analytics internship, Level 2, Task 7. Identifies
fraudulent transactions in a **highly imbalanced** dataset (0.173% fraud)
with a leakage-safe scikit-learn + imbalanced-learn pipeline.

## Dataset

| | |
|---|---|
| **Name** | Credit Card Fraud Detection (Kaggle / ULB Machine Learning Group) |
| **Rows × cols** | 284,807 × 31 |
| **Target** | `class` — 1 = fraud (**492 transactions, 0.173%**), 0 = legitimate (284,315) |
| **Coverage** | European cardholders, September 2013 (≈48 h of transactions) |
| **Source** | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud — public dataset by the ULB ML Group (Worldline / ULB research collaboration) |
| **License** | Kaggle dataset terms (public, educational use) |
| **Local copy** | `data/raw/creditcard.csv` (`data/raw/` is gitignored — re-download from the source above) |

Features `V1..V28` are PCA components (produced for confidentiality);
`Amount` is the transaction value in EUR; `Time` is seconds since the first
transaction.

## Imbalance & leakage discipline (hard constraints)

- **Never oversample before splitting**: the 80/20 split is stratified FIRST
  (`tests/test_training.py::test_stratified_split_preserves_imbalance` asserts
  train and test keep the original fraud rate).
- **SMOTE only inside the training pipeline**: every model is an
  `imblearn.pipeline.Pipeline` — `[StandardScaler → (SMOTE) → classifier]` —
  so resampling happens only on whatever data `fit()` receives (per CV fold).
  imblearn pipelines skip resampling at `predict()` time, and
  `test_smote_only_inside_pipeline` verifies the test frame is untouched.
- **Never SMOTE the test set**: all test metrics reflect the ORIGINAL
  imbalanced distribution.
- **No identifier leakage**: `Time` (collection-order marker) is dropped;
  the target never enters the feature frame.
- **Accuracy is never the primary metric**: PR-AUC selects the best model;
  a §5 demonstration shows the all-legitimate classifier scoring 99.83%
  accuracy while catching zero fraud.

## Results (computed, not estimated)

Produced by executing `notebooks/fraud_detection.ipynb` end-to-end; also in
`data/processed/model_comparison.csv` and
`outputs/reports/fraud_detection_report.html`. All metrics computed on the
original imbalanced test distribution (56,962 rows, 98 frauds).

| model | strategy | PR-AUC (primary) | ROC-AUC | recall | precision | F1 | accuracy* | cost (€) |
|---|---|---|---|---|---|---|---|---|
| **Random Forest** | class_weight | **0.862** | 0.966 | 0.796 | 0.918 | 0.852 | 0.99953 | 5,185 |
| LR | none (baseline) | 0.740 | 0.958 | 0.643 | 0.829 | 0.724 | 0.99916 | 7,738 |
| LR | SMOTE | 0.720 | 0.969 | 0.908 | 0.106 | 0.189 | 0.98661 | 4,598 |
| LR | class_weight | 0.718 | 0.971 | 0.918 | 0.059 | 0.110 | 0.97446 | 8,058 |

\* accuracy shown only to demonstrate it is uninformative here — the
all-legitimate classifier already scores 99.827% with zero recall. **Random
Forest selected by PR-AUC** (0.862 vs 0.740 next best).

**5-fold stratified CV** on train (LR + class_weight): PR-AUC 0.746 ± 0.053,
ROC-AUC 0.983 ± 0.010, recall 0.911 ± 0.024.

**Confusion matrix at threshold 0.5** (best model): 78/98 frauds caught
(79.6% recall), 20 missed, 7 false alarms out of 56,864 legitimate
transactions. **Brier score 0.0004** — probabilities are well calibrated.
Threshold scan selects 0.015 (F1-optimal for the SMOTE-style operating
regime), trading 9 FN for 753 FP; cost differences across thresholds are
small (€5,185 vs €5,250) because FN cost scales with the missed amount.


## Cost-sensitive evaluation (documented assumptions)

- **FN** (missed fraud): the fraud amount is lost, × **1.25** to cover
  chargeback fees + operations overhead.
- **FP** (false alarm): flat **€5** manual-review cost per flagged
  legitimate transaction.
- Both are configurable in `config/settings.py`
  (`COST_FN_MARGIN`, `COST_FP_REVIEW`).

The threshold scan (§15) shows the precision-recall trade-off explicitly and
selects the F1-optimal operating point; in production this is a business
decision (higher threshold → cheaper reviews, more missed fraud).

## Repository layout

```
DataAnalytics-L2-FraudDetection/
├── app.py                    # Streamlit risk dashboard (single + batch CSV)
├── README.md
├── requirements.txt
├── config/settings.py        # paths, dataset metadata, cost model, risk tiers
├── data/
│   ├── raw/                  # creditcard.csv (gitignored)
│   └── processed/            # transactions_processed.csv, model_comparison.csv
├── notebooks/
│   └── fraud_detection.ipynb # executed end-to-end
├── outputs/
│   ├── figures/              # class balance, amounts, time patterns, PR/ROC…
│   └── reports/fraud_detection_report.html  # self-contained HTML report
├── models/fraud_detector.joblib             # pipeline + meta bundle
├── scripts/build_notebook.py                # programmatic notebook builder
├── src/
│   ├── data_preprocessing.py # load, validate, proportions, feature frame
│   ├── imbalance_handler.py  # SMOTE factory (pipeline-internal only)
│   ├── model_training.py     # imblearn pipelines, stratified CV, bundles
│   ├── evaluation.py         # PR-AUC-first metrics, thresholds, cost, report
│   └── risk_scoring.py       # RiskScorer tiers, calibration assessment
└── tests/                    # 25 pytest tests
```

## How to run

```bash
cd DataAnalytics-L2-FraudDetection
uv venv .venv && . .venv/bin/activate && uv pip install -r requirements.txt
```

Tests (leakage, stratification, original-distribution metrics, risk tiers):

```bash
.venv/bin/python -m pytest tests/ -v
```

Notebook (rebuild + execute end-to-end):

```bash
.venv/bin/python scripts/build_notebook.py
.venv/bin/python -m ipykernel install --user --name oibsip-fraud
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/fraud_detection.ipynb --kernel oibsip-fraud
```

Interactive dashboard:

```bash
.venv/bin/streamlit run app.py
```

## Risk scoring

`src/risk_scoring.py::RiskScorer` turns P(fraud) into tiers and actions:
`low → approve`, `elevated → approve + monitor`,
`high → step-up authentication / hold for review`,
`critical → decline + fraud analyst alert`. Tier bins are configurable
(`RISK_TIER_BINS`). The Streamlit app scores single transactions (with a
"load a real fraud example" button) or a whole CSV batch, and shows the top
feature drivers per score. Calibration is assessed via Brier score +
reliability bins (§15 of the notebook).
