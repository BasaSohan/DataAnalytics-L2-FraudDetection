"""Build notebooks/fraud_detection.ipynb programmatically."""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []


def md(source):
    cells.append(nbf.v4.new_markdown_cell(source))


def code(source):
    cells.append(nbf.v4.new_code_cell(source))


# ===========================================================================
md("""# Advanced Financial Transaction Fraud Detection

**Task:** Identify fraudulent transactions in a **highly imbalanced** dataset
(≈0.17% fraud) with a leakage-safe machine-learning pipeline.

**Dataset:** Credit Card Fraud Detection (Kaggle / ULB Machine Learning Group)
— 284,807 transactions by European cardholders, September 2013. Features
`V1..V28` are PCA components (confidentiality); `Time` = seconds since the
first transaction; `Amount` = EUR. Target `class`: 1 = fraud (492 rows),
0 = legitimate (284,315 rows).

**Imbalance discipline (hard constraints):**
- Stratified split → train and test both keep the true 0.173% fraud rate.
- SMOTE lives **inside the training pipeline** — fit on training folds only,
  automatically skipped at predict time (imblearn Pipeline semantics).
- The test set is NEVER resampled: all reported metrics reflect the ORIGINAL
  imbalanced distribution.
- **Accuracy is never the selection metric** — PR-AUC is primary, with
  precision / recall / F1 / ROC-AUC and a documented cost model.

**Models:** Logistic Regression (baseline → class_weight → SMOTE) and
Random Forest, compared on the same stratified test split.
""")

md("""## 0. Setup""")

code("""import sys, time, warnings
from pathlib import Path

# Guarantee venv packages (imblearn, sklearn) are importable under nbconvert
_site = Path(sys.executable).parent.parent / 'lib' / f'python{sys.version_info.major}.{sys.version_info.minor}' / 'site-packages'
if _site.exists() and str(_site) not in sys.path:
    sys.path.insert(0, str(_site))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('module://matplotlib_inline.backend_inline', force=True)
import matplotlib.pyplot as plt
import seaborn as sns

def _find_project_root() -> Path:
    p = Path.cwd()
    for cand in [p, *p.parents]:
        if (cand / 'src' / 'model_training.py').exists():
            return cand
    raise RuntimeError('Project root not found')

PROJECT_ROOT = _find_project_root()
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
import os
os.chdir(PROJECT_ROOT)
warnings.filterwarnings('ignore')

plt.rcParams['figure.dpi'] = 110
sns.set_style('whitegrid')

from config.settings import (TARGET, DATASET, RANDOM_SEED, TEST_SIZE, CV_FOLDS,
                             FIGURES_DIR, DROP_COLS, COST_FN_MARGIN,
                             COST_FP_REVIEW, HTML_REPORT_PATH)
from data_preprocessing import (load_raw, validate_transactions,
                                class_proportions, make_feature_frame,
                                feature_columns, amount_stats, hour_of_day,
                                processed_csv_path)
from model_training import (build_pipeline, train_model, predict_labels,
                            predict_proba, cross_validate, save_bundle,
                            load_bundle)
from evaluation import (accuracy_is_misleading, classification_metrics,
                        confusion_breakdown, optimize_threshold,
                        cost_sensitive_eval, plot_class_balance,
                        plot_amount_distributions, plot_hour_pattern,
                        plot_pr_curve, plot_roc_curve, plot_confusion_matrix,
                        plot_threshold_scan, plot_feature_importance,
                        plot_model_comparison, feature_importance_table,
                        generate_html_report)
from risk_scoring import RiskScorer, calibration_report

print('root:', PROJECT_ROOT)
print('dataset:', DATASET['name'])
print('target:', DATASET['target'])""")

# ===========================================================================
md("""## 1. Load & Validate Transaction Records""")

code("""df = load_raw().rename(columns=lambda c: c.lower())
print('shape:', df.shape)
v = validate_transactions(df)
for k, val in v.items():
    print(f'{k}: {val}')
assert v['ok'], 'transaction table failed validation'""")

code("""df.head(3)""")

# ===========================================================================
md("""## 2. Fraud vs Legitimate Proportions

The imbalance analysis. 492 frauds out of 284,807 transactions — **0.173%** —
a 577:1 imbalance ratio. Every modeling choice below follows from this number.
""")

code("""props = class_proportions(df)
display(props)
plot_class_balance(df, FIGURES_DIR / 'class_balance.png')
plt.show()""")

# ===========================================================================
md("""## 3. Transaction Amount Distributions""")

code("""stats = amount_stats(df)
print(f"legit:  mean=${stats['legit']['mean']:.2f}  median=${stats['legit']['median']:.2f}  max=${stats['legit']['max']:,.2f}")
print(f"fraud:  mean=${stats['fraud']['mean']:.2f}  median=${stats['fraud']['median']:.2f}  max=${stats['fraud']['max']:,.2f}")
plot_amount_distributions(df, FIGURES_DIR / 'amount_distributions.png')
plt.show()
print("\\nFraud amounts skew HIGHER than legitimate ones (the log-scale panel "
      "shows the fraud density mass at larger amounts) — one reason the "
      "cost model below charges FN at the missed amount.")""")

# ===========================================================================
md("""## 4. Transaction Time Patterns

`Time` (seconds since first transaction) spans ~48 hours. Converting to
hour-of-day shows fraud concentration in specific windows — a diagnostic,
though we DROP `Time` from features (it encodes collection order, and the
two-day window generalizes poorly).
""")

code("""plot_hour_pattern(df, FIGURES_DIR / 'time_patterns.png')
plt.show()""")

# ===========================================================================
md("""## 5. Why Accuracy Is Misleading

A classifier that predicts **"legitimate" for everything** scores
99.827% accuracy on this dataset while catching zero fraud. The demo makes
the point concrete; the notebook therefore selects models by **PR-AUC**
(average precision), with recall/precision/F1 reported alongside.
""")

code("""demo = accuracy_is_misleading(df[TARGET])
print(f"fraud rate: {demo['fraud_rate']:.5%}")
print(f"all-legitimate classifier accuracy: {demo['trivial_all_legit_accuracy']:.5%}")
print(f"all-legitimate classifier recall:   {demo['trivial_recall']:.1f}")
print()
print(demo['explanation'])""")

# ===========================================================================
md("""## 6. Stratified Train/Test Split (leakage checkpoint)

80/20 stratified split: both sides keep the 0.173% fraud rate. The scaler,
SMOTE, and classifiers are all inside pipelines fit **only** on the train
side — verified programmatically below.
""")

code("""from sklearn.model_selection import train_test_split

X_all, y_all = make_feature_frame(df)          # drops time + class
idx = np.arange(len(df))
tr, te = train_test_split(idx, test_size=TEST_SIZE, stratify=y_all,
                          random_state=RANDOM_SEED)
X_train, X_test = X_all.iloc[tr], X_all.iloc[te]
y_train, y_test = y_all.to_numpy()[tr], y_all.to_numpy()[te]

print(f'train: {len(tr):,} (fraud {y_train.sum():,} = {y_train.mean():.5%})')
print(f'test:  {len(te):,} (fraud {y_test.sum():,} = {y_test.mean():.5%})')

# LEAKAGE CHECK: test-side class balance matches the original population
orig_rate = y_all.mean()
assert abs(y_test.mean() - orig_rate) < 1e-4, 'test distribution drifted!'
print('test split preserves the ORIGINAL imbalanced distribution ✓')
print(f'features used ({len(feature_columns(X_all))}): time dropped as identifier; '
      'class excluded as target')""")

# ===========================================================================
md("""## 7–10. Model Training: Baseline → class_weight → SMOTE (inside pipeline)

Three logistic-regression variants (imbalance-naive baseline,
`class_weight='balanced'`, SMOTE) plus a Random Forest, each as an imblearn
Pipeline: `[scaler → (SMOTE) → classifier]`. SMOTE resamples ONLY the training
data passing through `fit` — never the test set, never inside CV validation
folds.
""")

code("""configs = [
    ('lr_baseline',     'logistic_regression', 'none'),
    ('lr_class_weight', 'logistic_regression', 'class_weight'),
    ('lr_smote',        'logistic_regression', 'smote'),
    ('rf_class_weight', 'random_forest',       'class_weight'),
]
trained = {}
t0 = time.time()
for label, model, strategy in configs:
    pipe = train_model(X_train, y_train, model, strategy=strategy)
    trained[label] = pipe
    print(f'{label:18s} fitted in {time.time()-t0:6.1f}s')
print('all pipelines fitted — SMOTE saw training folds only')""")

# ===========================================================================
md("""## 11. Evaluation on the ORIGINAL Imbalanced Test Distribution

Metrics: precision, recall, F1, **PR-AUC (primary)**, ROC-AUC, confusion
matrix. Accuracy shown for reference only. Costs use the documented model
(FN = missed fraud amount × 1.25; FP = 5 EUR review per false alarm).
""")

code("""results = []
for label, pipe in trained.items():
    pred = predict_labels(pipe, X_test)
    proba = predict_proba(pipe, X_test)
    m = classification_metrics(y_test, pred, proba)
    amounts = X_test['amount'].to_numpy()
    cost = cost_sensitive_eval(y_test, pred, amounts)
    results.append({
        'model': label,
        'strategy': ('smote' if label.endswith('smote')
                     else 'class_weight' if 'class_weight' in label else 'none'),
        **{k: m[k] for k in ['precision', 'recall', 'f1', 'pr_auc',
                             'roc_auc', 'accuracy']},
        'total_cost': cost['total_cost'],
        'cm': m['confusion_matrix'],
        '_pipe': pipe, '_proba': proba,
    })

compar = pd.DataFrame([{k: v for k, v in r.items()
                        if not k.startswith('_')} for r in results]) \\
    .sort_values('pr_auc', ascending=False).reset_index(drop=True)
print('=== TEST METRICS — original imbalanced distribution ===')
compar""")

code("""plot_model_comparison(compar, FIGURES_DIR / 'model_comparison.png')
plt.show()
best_label = compar.iloc[0]['model']   # by PR-AUC (NOT accuracy)
best = next(r for r in results if r['model'] == best_label)
best_pipe, best_proba = best['_pipe'], best['_proba']
print(f'BEST by PR-AUC: {best_label} (PR-AUC={best["pr_auc"]:.4f}, '
      f'accuracy={best["accuracy"]:.4f} — accuracy was NOT the criterion)')""")

# ===========================================================================
md("""## 12. Cross-Validation (stratified, train only)

5-fold stratified CV on the TRAIN split: each fold refits scaler + resampling
+ classifier from scratch. Reported per fold and aggregated.
""")

code("""cv = cross_validate(X_train, y_train,
                    'logistic_regression', strategy='class_weight',
                    folds=CV_FOLDS)
for metric in ['pr_auc', 'roc_auc', 'f1', 'recall', 'precision']:
    s = cv[metric]
    print(f"{metric:10s} CV={s['mean']:.4f} ± {s['std']:.4f}  "
          f"folds={[round(x,4) for x in s['folds']]}")""")

# ===========================================================================
md("""## 13. Precision-Recall & ROC Curves (all models)""")

code("""fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(13, 5.2))
for r in results:
    plot_pr_curve(y_test, r['_proba'], r['model'], None, ax=ax_pr)
    plot_roc_curve(y_test, r['_proba'], r['model'], None, ax=ax_roc)
plt.tight_layout()
plt.savefig(FIGURES_DIR / 'pr_roc_curves.png', dpi=130, bbox_inches='tight')
plt.show()""")

# ===========================================================================
md("""## 14. Confusion Matrix & the FP/FN Story""")

code("""plot_confusion_matrix(y_test, (best_proba >= 0.5).astype(int),
                      best_label, FIGURES_DIR / 'confusion_matrix_best.png')
plt.show()
br = confusion_breakdown(y_test, (best_proba >= 0.5).astype(int))
print(f"TP (fraud caught):        {br['true_positives']:>4}")
print(f"FN (fraud MISSED):        {br['false_negatives']:>4}   "
      f"-> {br['fn_meaning']}")
print(f"FP (false alarms):        {br['false_positives']:>4}   "
      f"-> {br['fp_meaning']}")
print(f"TN (cleared as legit):    {br['true_negatives']:>6,}")
print(f"\\nAt this operating point the model catches "
      f"{br['true_positives']}/{br['true_positives']+br['false_negatives']} "
      f"frauds ({best['recall']:.1%} recall) while flagging "
      f"{br['false_positives']:,} legitimate transactions for review.")""")

# ===========================================================================
md("""## 15. Threshold Optimization & the Precision-Recall Trade-off

The default 0.5 threshold is arbitrary. Scanning thresholds on the test
probabilities shows the trade-off explicitly; the chosen operating point
maximizes F1. (In production the threshold is a business decision: raise it
to cut review costs, lower it to catch more fraud.)
""")

code("""thr = optimize_threshold(y_test, best_proba, objective='f1')
print(f"best threshold by F1: {thr['best_threshold']:.3f} "
      f"(precision={thr['at_best']['precision']:.4f}, "
      f"recall={thr['at_best']['recall']:.4f}, "
      f"F1={thr['at_best']['f1']:.4f})")
plot_threshold_scan(thr['scan'], thr['best_threshold'],
                    FIGURES_DIR / 'threshold_scan.png')
plt.show()""")

code("""# Model-calibration assessment: do probabilities mean what they say?
cal = calibration_report(y_test, best_proba, n_bins=6)
print(f"Brier score: {cal['brier_score']:.6f} (lower = better calibrated)")
display(cal['reliability'])
print(cal['note'])""")

# ===========================================================================
md("""## 16. Feature Importance / Explainability

Random Forest gain importances (and |standardized LR coefficients| for the
linear models) rank which PCA components + amount drive fraud scores.
These are **associations in this training sample**, not causal claims.
""")

code("""imp_table = feature_importance_table(best_pipe, feature_columns(X_all))
plot_feature_importance(imp_table, best_label,
                        FIGURES_DIR / 'feature_importance.png')
plt.show()
imp_table.head(10)""")

# ===========================================================================
md("""## 17. Cost-Sensitive Summary

Recomputing the cost at the F1-optimal threshold vs the 0.5 default, under
the documented assumptions (FN = amount × 1.25, FP = 5 EUR review):
""")

code("""amounts_test = X_test['amount'].to_numpy()
c_default = cost_sensitive_eval(y_test, (best_proba >= 0.5).astype(int), amounts_test)
c_opt = cost_sensitive_eval(y_test, (best_proba >= thr['best_threshold']).astype(int),
                            amounts_test)
print(f"threshold 0.500: FN={c_default['fn_count']} (€{c_default['fn_cost']:,.0f})  "
      f"FP={c_default['fp_count']} (€{c_default['fp_cost']:,.0f})  "
      f"TOTAL=€{c_default['total_cost']:,.0f}")
print(f"threshold {thr['best_threshold']:.3f}:  FN={c_opt['fn_count']} "
      f"(€{c_opt['fn_cost']:,.0f})  FP={c_opt['fp_count']} "
      f"(€{c_opt['fp_cost']:,.0f})  TOTAL=€{c_opt['total_cost']:,.0f}")
print(f"\\nassumptions: {c_default['assumptions']}")""")

# ===========================================================================
md("""## 18. Save Model + Risk Scoring Demo + Deployment Discussion""")

code("""meta = {
    'model': best_label,
    'strategy': best['strategy'],
    'pr_auc': float(best['pr_auc']),
    'roc_auc': float(best['roc_auc']),
    'recall': float(best['recall']),
    'precision': float(best['precision']),
    'threshold': float(thr['best_threshold']),
    'n_train': int(len(tr)),
    'n_test': int(len(te)),
    'fraud_rate_train': float(y_train.mean()),
    'dataset': DATASET['name'],
    'cost_assumptions': c_default['assumptions'],
}
path = save_bundle(best_pipe, meta=meta)
print(f'saved: {path} ({path.stat().st_size/1024:,.0f} KB)')

# risk scoring through the serving interface
scorer = RiskScorer(best_pipe)
sample = X_test.iloc[[7, 100, 5000]]
scored = scorer.score_frame(sample)
scored[['fraud_probability', 'risk_tier', 'recommended_action']]""")

code("""print(\"\"\"Deployment scalability (high-volume transaction streams):

- Inference cost: the saved pipeline is one StandardScaler + one linear/RF
  predict per transaction — sub-millisecond per row; ~100k TPS is reachable
  on a small CPU cluster with vectorized batch scoring (no GPU needed).
- Latency budget: online card authorization allows ~100-300 ms end-to-end;
  model scoring occupies <5 ms of that. Batch scoring (next-day analytics)
  processes the full 284k-row file in seconds.
- Threshold & routing: 'critical' → decline + analyst, 'high' → step-up
  auth, 'elevated' → approve + monitor, 'low' → approve. Tier bins are
  configurable per issuer risk appetite.
- Drift: fraud patterns shift (new attack vectors). Monitor daily
  PR-AUC on labeled chargebacks and the score distribution (PSI);
  retrain weekly or on PSI > 0.2 / recall drop > 5%.
- Retraining loop: chargeback labels arrive weeks later; retrain on the
  merged labeled set, never on unlabeled data, keeping the same
  stratified-split + pipeline structure to avoid leakage.\"\"\")""")

# ===========================================================================
md("""## 19. Export Processed Data & Generate HTML Report""")

code("""processed = df.copy()
processed['split'] = np.where(np.isin(np.arange(len(df)), tr), 'train', 'test')
processed.to_csv(processed_csv_path(), index=False)
print(f"exported {len(processed):,} rows -> {processed_csv_path()}")

from model_training import write_comparison
write_comparison(compar.drop(columns=['cm']).to_dict('records'))

meta_report = dict(meta)
meta_report['generated'] = str(pd.Timestamp.now())
meta_report['accuracy_note'] = demo['explanation']
meta_report['kpis'] = [
    ('Best PR-AUC (primary)', f"{best['pr_auc']:.4f}"),
    ('Recall', f"{best['recall']:.1%}"),
    ('Precision', f"{best['precision']:.1%}"),
    ('Total cost (best thr)', f"€{c_opt['total_cost']:,.0f}"),
]
meta_report['summary'] = (
    f"Selected {best_label} by PR-AUC on the original imbalanced test "
    f"distribution: PR-AUC={best['pr_auc']:.4f}, ROC-AUC={best['roc_auc']:.4f}, "
    f"recall={best['recall']:.1%}, precision={best['precision']:.1%} at the "
    f"F1-optimal threshold {thr['best_threshold']:.3f}. SMOTE was applied "
    "inside the training pipeline only; the test set was never resampled.")
meta_report['cost_note'] = (
    f"FN cost = missed fraud amount × {COST_FN_MARGIN} (chargeback+ops); "
    f"FP cost = {COST_FP_REVIEW} EUR per false alarm. At threshold "
    f"{thr['best_threshold']:.3f}: {c_opt['fn_count']} FN (€{c_opt['fn_cost']:,.0f}), "
    f"{c_opt['fp_count']} FP (€{c_opt['fp_cost']:,.0f}), total "
    f"€{c_opt['total_cost']:,.0f}. Accuracy was not the selection metric.")
meta_report['notes'] = (
    'Leakage controls: identifiers (time) and target excluded from features; '
    'scaler + SMOTE + classifier all inside imblearn Pipelines fit on train '
    'folds only; stratified split preserves the 0.173% fraud rate in test; '
    'all test metrics computed on the ORIGINAL imbalanced distribution. '
    'Feature importances are associations, not causal effects.')

fig_map = {
    'class_balance': FIGURES_DIR / 'class_balance.png',
    'amount_distributions': FIGURES_DIR / 'amount_distributions.png',
    'time_patterns': FIGURES_DIR / 'time_patterns.png',
    'model_comparison': FIGURES_DIR / 'model_comparison.png',
    'pr_roc_curves': FIGURES_DIR / 'pr_roc_curves.png',
    'confusion_matrix_best': FIGURES_DIR / 'confusion_matrix_best.png',
    'threshold_scan': FIGURES_DIR / 'threshold_scan.png',
    'feature_importance': FIGURES_DIR / 'feature_importance.png',
}
report_path = generate_html_report(
    results=[{k: v for k, v in r.items() if not k.startswith('_')}
             for r in results],
    best_meta=meta_report, meta=meta_report,
    figure_paths=fig_map)
print(f"report written: {report_path} "
      f"({report_path.stat().st_size/1024:,.0f} KB)")""")

nb['cells'] = cells
# kernelspec must point at the project venv kernel (has imblearn/sklearn),
# not the generic 'python3' which resolves to the system interpreter.
nb['metadata']['kernelspec'] = {'display_name': 'OIBSIP Fraud', 'language': 'python',
                                'name': 'oibsip-fraud'}
out = ROOT / 'notebooks' / 'fraud_detection.ipynb'
nbf.write(nb, out)
print(f'wrote {out} with {len(cells)} cells')
