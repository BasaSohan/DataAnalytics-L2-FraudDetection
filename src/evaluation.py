"""
Evaluation for imbalanced fraud detection.

Metric discipline (task requirement): ACCURACY IS NEVER the primary metric.
On a 0.17%-fraud dataset, a model that always predicts "legitimate" scores
99.83% accuracy while catching zero fraud — accuracy hides exactly the
number that matters. This module centers:
    precision, recall, F1, PR-AUC (primary selection metric), ROC-AUC,
    confusion matrix, precision-recall + ROC curves, threshold optimization,
    and cost-sensitive evaluation with documented assumptions.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib_inline.backend_inline  # noqa: F401  (allows inline override)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from config.settings import (COST_FN_MARGIN, COST_FP_REVIEW, FIGURES_DIR,
                             HTML_REPORT_PATH)

sns.set_style('whitegrid')


# ---------------------------------------------------------------------------
# Why accuracy misleads + core metrics
# ---------------------------------------------------------------------------

def accuracy_is_misleading(y_true: np.ndarray) -> dict:
    """
    The §5 demonstration: a trivial all-legitimate classifier's accuracy
    equals 1 - fraud_rate, while catching zero fraud.
    """
    y_true = np.asarray(y_true)
    fraud_rate = float(y_true.mean())
    trivial_accuracy = float((y_true == 0).mean())
    return {
        'fraud_rate': fraud_rate,
        'trivial_all_legit_accuracy': trivial_accuracy,
        'trivial_recall': 0.0,
        'explanation': (
            f"With a fraud rate of {fraud_rate:.4%}, labeling every transaction "
            f"'legitimate' scores {trivial_accuracy:.4%} accuracy while catching "
            "ZERO fraud — accuracy is structurally uninformative here. "
            "PR-AUC / recall / precision are used instead."),
    }


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                           y_proba: np.ndarray) -> dict:
    """Precision / recall / F1 / PR-AUC / ROC-AUC / accuracy / confusion."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_proba = np.asarray(y_proba)
    return {
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'pr_auc': float(average_precision_score(y_true, y_proba)),
        'roc_auc': float(roc_auc_score(y_true, y_proba)),
        'accuracy': float((y_true == y_pred).mean()),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
    }


def confusion_breakdown(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """FP/FN counts with business meaning (§15)."""
    cm = confusion_matrix(np.asarray(y_true), np.asarray(y_pred))
    return {
        'true_negatives': int(cm[0, 0]),
        'false_positives': int(cm[0, 1]),
        'false_negatives': int(cm[1, 0]),
        'true_positives': int(cm[1, 1]),
        'fp_meaning': ('legitimate transaction flagged → cardholder '
                       'inconvenienced + manual review cost'),
        'fn_meaning': ('fraud missed → direct monetary loss + chargeback '
                       'fees + customer trust damage'),
    }


# ---------------------------------------------------------------------------
# Threshold optimization + cost-sensitive evaluation
# ---------------------------------------------------------------------------

def optimize_threshold(y_true: np.ndarray, y_proba: np.ndarray,
                       objective: str = 'f1') -> dict:
    """
    Scan candidate thresholds, report metrics at each, and pick the best by
    the chosen objective ('f1', 'recall_at_precision', or 'cost').
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    thresholds = np.unique(np.quantile(y_proba, np.linspace(0.01, 0.99, 197)))
    rows = []
    for t in thresholds:
        pred = (y_proba >= t).astype(int)
        rows.append({
            'threshold': float(t),
            'precision': precision_score(y_true, pred, zero_division=0),
            'recall': recall_score(y_true, pred, zero_division=0),
            'f1': f1_score(y_true, pred, zero_division=0),
        })
    scan = pd.DataFrame(rows)

    if objective == 'f1':
        best = scan.loc[scan['f1'].idxmax()]
    elif objective == 'recall_at_precision':
        ok = scan[scan['precision'] >= 0.85]
        best = (ok.loc[ok['recall'].idxmax()] if len(ok)
                else scan.loc[scan['f1'].idxmax()])
    else:
        raise ValueError(objective)
    return {
        'best_threshold': float(best['threshold']),
        'at_best': {k: float(best[k]) for k in ['precision', 'recall', 'f1']},
        'scan': scan,
    }


def cost_sensitive_eval(y_true: np.ndarray, y_pred: np.ndarray,
                        amounts: np.ndarray,
                        fn_margin: float = COST_FN_MARGIN,
                        fp_review: float = COST_FP_REVIEW) -> dict:
    """
    Cost model (ASSUMPTIONS, documented — EUR):
      - FN: fraud amount lost × fn_margin (1.25 covers chargeback/ops overhead)
      - FP: flat fp_review (5 EUR) manual-review cost per false alarm
    The optimal operating point minimizes total cost, not accuracy.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    amounts = np.asarray(amounts, dtype=float)
    cm = confusion_matrix(y_true, y_pred)
    fn_amount = float(amounts[(y_true == 1) & (y_pred == 0)].sum())
    fp_count = int(cm[0, 1])
    fn_count = int(cm[1, 0])
    total = fn_amount * fn_margin + fp_count * fp_review
    return {
        'fn_count': fn_count,
        'fn_amount_total': fn_amount,
        'fn_cost': fn_amount * fn_margin,
        'fp_count': fp_count,
        'fp_cost': fp_count * fp_review,
        'total_cost': float(total),
        'assumptions': (f'FN cost = missed fraud amount × {fn_margin} '
                        f'(chargeback+ops overhead); FP cost = {fp_review} EUR '
                        'flat manual-review cost per false alarm.'),
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_class_balance(df: pd.DataFrame, path: Path) -> Path:
    from config.settings import TARGET
    counts = df[TARGET].value_counts().sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].bar(['legitimate', 'fraud'], counts.values,
                color=['#2ca02c', '#d62728'])
    for i, v in enumerate(counts.values):
        axes[0].text(i, v, f'{v:,}', ha='center', va='bottom')
    axes[0].set_title(f'Class counts (fraud rate {counts.get(1, 0)/counts.sum():.4%})')

    axes[1].pie(counts.values, labels=['legitimate', 'fraud'],
                colors=['#2ca02c', '#d62728'], autopct=lambda p: f'{p:.3f}%',
                explode=[0, 0.4])
    axes[1].set_title('Class proportions')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_amount_distributions(df: pd.DataFrame, path: Path) -> Path:
    from config.settings import TARGET
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, scale in zip(axes, ['linear', 'log']):
        for cls, color in [(0, '#2ca02c'), (1, '#d62728')]:
            amt = df.loc[df[TARGET] == cls, 'amount'] + 1e-3
            sns.kdeplot(amt, ax=ax, color=color, fill=True, alpha=0.25,
                        label='fraud' if cls else 'legitimate', clip=(1e-3, None))
        if scale == 'log':
            ax.set_xscale('log')
        ax.set_title(f'Amount distribution ({scale} scale)')
        ax.set_xlabel('Transaction amount (EUR)')
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_hour_pattern(df: pd.DataFrame, path: Path) -> Path:
    from data_preprocessing import hour_of_day
    from config.settings import TARGET
    df = df.assign(_hour=hour_of_day(df))
    legit_rate = df.groupby(pd.cut(df['_hour'], bins=24, right=False))['_hour'].count()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))

    counts = df.groupby([pd.cut(df['_hour'], bins=24, right=False), TARGET]).size()
    counts = counts.unstack(fill_value=0)
    idx = np.arange(len(counts))
    axes[0].bar(idx - 0.2, counts[0], width=0.4, color='#2ca02c', label='legitimate')
    axes[0].bar(idx + 0.2, counts[1], width=0.4, color='#d62728', label='fraud')
    axes[0].set_title('Transactions by hour of day')
    axes[0].set_xlabel('hour (from Time column)'); axes[0].legend()
    del legit_rate

    rate = (counts[1] / counts.sum(axis=1).replace(0, np.nan)).fillna(0)
    axes[1].bar(idx, rate * 100, color='#d62728')
    axes[1].set_title('Fraud rate by hour (%)')
    axes[1].set_xlabel('hour')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_pr_curve(y_true, y_proba, label, path: Path, ax=None, show=False):
    p, r, _ = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.plot(r, p, lw=1.8, label=f'{label} (PR-AUC={ap:.4f})')
    ax.axhline(np.mean(y_true), color='gray', ls=':', lw=1,
               label='chance (= fraud rate)')
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall curve (primary metric view)')
    ax.legend(loc='upper right')
    if show:
        plt.show()
    if created:
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
        return path
    return ax


def plot_roc_curve(y_true, y_proba, label, path: Path, ax=None, show=False):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(5.6, 5.4))
    ax.plot(fpr, tpr, lw=1.8, label=f'{label} (ROC-AUC={auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k:', lw=1, label='chance')
    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC curve')
    ax.legend(loc='lower right')
    if show:
        plt.show()
    if created:
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
        return path
    return ax


def plot_confusion_matrix(y_true, y_pred, label, path: Path) -> Path:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(cm, annot=[[f'{v:,}' for v in row] for row in cm], fmt='',
                cmap='Blues', cbar=False,
                xticklabels=['pred legit', 'pred fraud'],
                yticklabels=['actual legit', 'actual fraud'], ax=ax)
    ax.set_title(f'Confusion matrix — {label}')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_threshold_scan(scan: pd.DataFrame, best_t: float, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.plot(scan['threshold'], scan['precision'], label='precision', color='#1f77b4')
    ax.plot(scan['threshold'], scan['recall'], label='recall', color='#d62728')
    ax.plot(scan['threshold'], scan['f1'], label='F1', color='#2ca02c', lw=2)
    ax.axvline(best_t, color='k', ls='--', lw=1, label=f'chosen t={best_t:.3f}')
    ax.set_xlabel('classification threshold on P(fraud)')
    ax.set_title('Precision-recall trade-off across thresholds')
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_feature_importance(importance: pd.DataFrame, label: str, path: Path) -> Path:
    top = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top['feature'], top['importance'], color='#1f77b4')
    ax.set_title(f'Top features — {label}')
    ax.set_xlabel('importance')
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    return path


def plot_model_comparison(comparison: pd.DataFrame, path: Path) -> Path:
    metrics = ['precision', 'recall', 'f1', 'pr_auc', 'roc_auc']
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    x = np.arange(len(metrics))
    width = 0.8 / max(len(comparison), 1)
    for i, (_, row) in enumerate(comparison.iterrows()):
        ax.bar(x + i * width, [row[m] for m in metrics], width, label=row['model'])
    ax.set_xticks(x + width * (len(comparison) - 1) / 2)
    ax.set_xticklabels(metrics)
    ax.set_title('Model comparison on the ORIGINAL imbalanced test distribution')
    ax.legend(loc='upper right', fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Feature importance / explainability
# ---------------------------------------------------------------------------

def feature_importance_table(pipe, feature_names: list) -> pd.DataFrame:
    """RF importances or |LR coefficients| (standardized features), ranked."""
    clf = pipe.named_steps['classifier']
    if hasattr(clf, 'feature_importances_'):
        vals = np.ravel(clf.feature_importances_)
        kind = 'random_forest_gain'
    else:
        vals = np.ravel(np.abs(clf.coef_))
        kind = 'lr_abs_coef'
    if len(vals) != len(feature_names):
        raise ValueError(f'importance length {len(vals)} != '
                         f'feature count {len(feature_names)}')
    return (pd.DataFrame({'feature': list(feature_names),
                          'importance': vals})
            .sort_values('importance', ascending=False)
            .reset_index(drop=True)
            .assign(importance_kind=kind))


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------

def _img64(p: Path) -> str:
    import base64
    return base64.b64encode(Path(p).read_bytes()).decode()


def generate_html_report(results: list, best_meta: dict, meta: dict,
                         figure_paths: dict, out_path: Path = None) -> Path:
    """Self-contained HTML report; every number comes from the inputs."""
    out_path = out_path or HTML_REPORT_PATH
    rows = ''.join(
        f"<tr><td>{r['model']}</td><td>{r['strategy']}</td>"
        f"<td>{r['precision']:.4f}</td><td>{r['recall']:.4f}</td>"
        f"<td>{r['f1']:.4f}</td><td>{r['pr_auc']:.4f}</td>"
        f"<td>{r['roc_auc']:.4f}</td><td>{r['accuracy']:.4f}</td>"
        f"<td>{r['total_cost']:,.0f}</td></tr>"
        for r in results)

    kpis = ''.join(
        f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>'
        for l, v in best_meta.get('kpis', []))

    figs = ''
    for name, p in figure_paths.items():
        if p and Path(p).exists():
            figs += (f'<div class="fig"><h4>{name.replace("_", " ").title()}</h4>'
                     f'<img src="data:image/png;base64,{_img64(p)}"/></div>')

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Fraud Detection Report</title>
<style>
body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f5f6f8;color:#1a1a2e}}
.wrap{{max-width:1000px;margin:0 auto;padding:28px}}
h1{{margin:0 0 4px}} h2{{border-bottom:2px solid #d0d7de;padding-bottom:6px;margin-top:32px}}
.sub{{color:#57606a;margin-bottom:24px}}
.kpis{{display:flex;gap:14px;flex-wrap:wrap;margin:18px 0}}
.kpi{{background:#fff;border:1px solid #d8dee4;border-radius:10px;padding:14px 18px;min-width:150px}}
.kpi .v{{font-size:20px;font-weight:700}} .kpi .l{{color:#57606a;font-size:11px;text-transform:uppercase;letter-spacing:.04em}}
table{{border-collapse:collapse;width:100%;background:#fff;font-size:13px;margin:8px 0}}
th,td{{padding:7px 9px;border:1px solid #d8dee4;text-align:left}} th{{background:#eef1f4}}
.fig{{background:#fff;border:1px solid #d8dee4;border-radius:10px;padding:14px;margin:12px 0}}
.fig img{{max-width:100%;border-radius:6px}}
.note{{background:#fff;border-left:4px solid #d29922;margin:10px 0;padding:10px 16px;border-radius:0 8px 8px 0;color:#333}}
.good{{border-left-color:#1a7f37}}
</style></head><body><div class="wrap">
<h1>Credit Card Fraud Detection — Analysis Report</h1>
<div class="sub">{meta.get('dataset','')} &mdash; generated {meta.get('generated','')}</div>
<div class="kpis">{kpis}</div>

<h2>Why accuracy is misleading</h2>
<div class="note">{meta.get('accuracy_note','')}</div>

<h2>Model comparison — ORIGINAL imbalanced test distribution</h2>
<table><tr><th>Model</th><th>Strategy</th><th>Precision</th><th>Recall</th><th>F1</th>
<th>PR-AUC (primary)</th><th>ROC-AUC</th><th>Accuracy (ref only)</th><th>Total cost (EUR)</th></tr>{rows}</table>
<h2>Chosen model &amp; operating point</h2>
<div class="note good">{best_meta.get('summary','')}</div>

<h2>Cost-sensitive analysis (documented assumptions)</h2>
<div class="note">{best_meta.get('cost_note','')}</div>

<h2>Figures</h2>
{figs}
<h2>Methodology &amp; leakage notes</h2>
<div class="note">{meta.get('notes','')}</div>
</div></body></html>"""
    out_path.write_text(html)
    return out_path
