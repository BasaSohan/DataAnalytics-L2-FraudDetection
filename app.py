"""
Interactive transaction risk scoring dashboard (Streamlit).

Run with:
    .venv/bin/streamlit run app.py

Loads the saved leakage-safe pipeline (scaler + imbalance handler + classifier
frozen at training time), validates inputs, and returns a fraud probability,
risk tier, and recommended action. Batch CSV mode scores many transactions.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import streamlit as st

from config.settings import MODEL_BUNDLE_PATH
from model_training import load_bundle
from risk_scoring import RiskScorer, FEATURE_ORDER

st.set_page_config(page_title='Transaction Risk Scoring', layout='wide')
st.title('💳 Transaction Fraud Risk Dashboard')
st.caption('Scores transactions with the exact training-time pipeline '
           '(standardization + class-imbalance handling frozen at fit time). '
           'Probabilities are estimates, not verdicts — route to review accordingly.')

if not MODEL_BUNDLE_PATH.exists():
    st.error(f'Model not found at {MODEL_BUNDLE_PATH}. '
             'Run the notebook first to train & save the pipeline.')
    st.stop()

bundle = load_bundle()
scorer = RiskScorer(bundle['pipeline'])
meta = bundle.get('meta', {})

st.sidebar.header('Model')
st.sidebar.write(f"Best model: **{meta.get('model', 'n/a')}** "
                 f"({meta.get('strategy', 'n/a')})")
if 'pr_auc' in meta:
    st.sidebar.write(f"Test PR-AUC (primary): **{meta['pr_auc']:.4f}**")
if 'threshold' in meta:
    st.sidebar.write(f"Operating threshold: **{meta['threshold']:.3f}**")

tab_single, tab_batch = st.tabs(['Single transaction', 'Batch CSV'])

# --------------------------------------------------------------------------
with tab_single:
    st.subheader('Transaction features')
    st.caption('V1–V28 are PCA components from the dataset. Use "Load a real '
               'test example" to pull a genuine row from the trained split.')
    col_left, col_right = st.columns(2)
    defaults = {f'v{i}': 0.0 for i in range(1, 29)}
    defaults['amount'] = 100.0

    with col_left:
        inputs = {}
        for i in range(1, 15):
            inputs[f'v{i}'] = st.number_input(f'V{i}', value=defaults[f'v{i}'],
                                              step=0.1, format='%.4f',
                                              key=f's{i}')
        inputs['amount'] = st.number_input('Amount (EUR)', min_value=0.0,
                                           value=100.0, step=10.0)
    with col_right:
        for i in range(15, 29):
            inputs[f'v{i}'] = st.number_input(f'V{i}', value=defaults[f'v{i}'],
                                              step=0.1, format='%.4f',
                                              key=f's{i}')

    if st.button('Load a real test example'):
        from data_preprocessing import load_raw, make_feature_frame
        from config.settings import RANDOM_SEED
        raw = load_raw()
        X, y = make_feature_frame(raw)
        rng = np.random.default_rng(RANDOM_SEED)
        pick = int(rng.choice(np.where(y.to_numpy() == 1)[0]))
        st.session_state['example'] = X.iloc[pick].to_dict()
        st.info(f'Loaded a real FRAUD test example (row {pick}) — '
                'values filled below, press Score.')

    example = st.session_state.get('example')
    if example:
        st.download_button('Download this example as JSON',
                           data=pd.Series(example).to_json(),
                           file_name='example_transaction.json')

    if st.button('Score transaction', type='primary'):
        try:
            result = scorer.score_one(inputs)
            proba = result['fraud_probability']
            tier = result['risk_tier']
            tier_colors = {'low': 'green', 'elevated': 'orange',
                           'high': 'red', 'critical': 'red'}

            c1, c2, c3 = st.columns([2, 1.2, 1.4])
            with c1:
                st.metric('Fraud probability', f'{proba:.4f}')
                st.progress(min(1.0, proba),
                            text=f'{proba:.2%} — tier: {tier.upper()}')
            with c2:
                st.markdown(f'**Risk tier**')
                st.markdown(f':{tier_colors[tier]}[{tier.upper()}]')
            with c3:
                st.markdown('**Recommended action**')
                st.write(result['recommended_action'])

            with st.expander('Top drivers of this score'):
                pipe = bundle['pipeline']
                clf = pipe.named_steps['classifier']
                if hasattr(clf, 'feature_importances_'):
                    imp = clf.feature_importances_
                else:
                    imp = np.abs(clf.coef_[0])
                contrib = pd.Series(imp, index=FEATURE_ORDER) \
                    .sort_values(ascending=False).head(8)
                st.bar_chart(contrib)
        except ValueError as e:
            st.error(f'Input error: {e}')

# --------------------------------------------------------------------------
with tab_batch:
    st.subheader('Score a batch of transactions')
    upload = st.file_uploader('CSV with columns v1..v28 + amount', type='csv')
    if upload is not None:
        try:
            df = pd.read_csv(upload)
            missing = [c for c in FEATURE_ORDER if c not in df.columns]
            if missing:
                st.error(f'Missing columns: {missing[:6]}...')
            else:
                scored = scorer.score_frame(df[FEATURE_ORDER])
                st.success(f'Scored {len(scored):,} transactions '
                           f'({(scored["fraud_probability"] >= 0.5).sum():,} '
                           'flagged at 0.5).')
                tier_counts = scored['risk_tier'].value_counts()
                st.bar_chart(tier_counts)
                st.dataframe(scored.head(50))
                st.download_button('Download scored CSV',
                                   data=scored.to_csv(index=False),
                                   file_name='scored_transactions.csv')
        except Exception as e:
            st.error(f'Could not score file: {e}')
