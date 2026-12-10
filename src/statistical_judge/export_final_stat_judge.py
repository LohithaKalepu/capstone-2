#!/usr/bin/env python3
"""Freeze and export the validation-selected LightGBM forecast reliability judge.

Winner from late-2024 retrospective selection:
  score_lightgbm -> median imputation + StandardScaler ->
  LogisticRegression(C=0.5, max_iter=2000, random_state=42) ->
  IsotonicRegression(out_of_bounds='clip')

Training: valid BOTH LightGBM and XGBoost label rows, 2019-2023,
          require target_end_date < 2024-01-01.
Calibration: same common cohort, 2024-01-01 through 2024-06-30,
             require target_end_date < 2024-07-01.
Selection: 2024-07-01 through 2024-12-31 (previously selected winner).
Evaluation: 2025 LightGBM forecasts (both all eligible and common-label cohort).

This script DOES NOT retrain on selection/test observations, or refit the
calibrator after model selection. 2025 has been inspected previously, so
its metrics must be described as retrospective, not fresh confirmation.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

KEY = ['ticker', 'date']
SEED = 42


def scores(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-10, 1 - 1e-10)
    return {'n': int(len(y)), 'correctness_prevalence': float(y.mean()),
            'brier': float(brier_score_loss(y, p)),
            'log_loss': float(log_loss(y, p, labels=[0, 1])),
            'auc': float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None}


def load_data(lightgbm_path, xgb_path):
    lgb = pd.read_csv(lightgbm_path, low_memory=False)
    xgb = pd.read_csv(xgb_path, low_memory=False)
    for name, df, needed in [
        ('LightGBM', lgb, KEY + ['target_end_date', 'score_lightgbm', 'judge_correct']),
        ('XGBoost', xgb, KEY + ['target_end_date', 'judge_correct'])]:
        absent = sorted(set(needed) - set(df.columns))
        if absent:
            raise ValueError(f'{name}: missing columns: {absent}')
        df['date'] = pd.to_datetime(df['date'], errors='raise').dt.normalize()
        df['target_end_date'] = pd.to_datetime(df['target_end_date'], errors='raise').dt.normalize()
        df['ticker'] = df['ticker'].astype(str).str.strip()
        if df.duplicated(KEY).any():
            raise ValueError(f'{name} has duplicate ticker-date keys')

    lgb['score_lightgbm'] = pd.to_numeric(lgb['score_lightgbm'], errors='coerce')
    lgb['score_lightgbm'] = lgb['score_lightgbm'].replace([np.inf, -np.inf], np.nan)
    lgb['judge_correct'] = pd.to_numeric(lgb['judge_correct'], errors='coerce')
    xgb['judge_correct'] = pd.to_numeric(xgb['judge_correct'], errors='coerce')
    for name, df in [('LightGBM', lgb), ('XGBoost', xgb)]:
        if not df['judge_correct'].dropna().isin([0, 1]).all():
            raise ValueError(f'{name} contains invalid correctness labels')

    xgb = xgb[KEY + ['judge_correct', 'target_end_date']].rename(
        columns={'judge_correct': 'xgb_judge_correct', 'target_end_date': 'xgb_target_end_date'})
    lgb = lgb.merge(xgb, on=KEY, how='left', validate='one_to_one', indicator='_xgb_match')
    overlap = lgb['_xgb_match'].eq('both')
    if (lgb.loc[overlap, 'target_end_date'] != lgb.loc[overlap, 'xgb_target_end_date']).any():
        raise ValueError('Target-end-date disagreement on common stock-dates')
    lgb['common_eligible'] = (overlap & lgb['xgb_judge_correct'].isin([0, 1])
                               & lgb['judge_correct'].isin([0, 1]))
    return lgb


def describe(df):
    return {'rows': int(len(df)), 'dates': int(df['date'].nunique()),
            'first': df['date'].min().strftime('%Y-%m-%d') if len(df) else None,
            'last': df['date'].max().strftime('%Y-%m-%d') if len(df) else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lightgbm-joined', required=True, type=Path)
    parser.add_argument('--xgb-predictions', required=True, type=Path)
    parser.add_argument('--outdir', default='results/statistical_judge/final_statistical_judge', type=Path)
    parser.add_argument('--expected-selection-brier', type=float, default=0.24968604816066253,
                        help='Reproduction check against earlier 2024 selection CSV')
    args = parser.parse_args()

    d = load_data(args.lightgbm_joined, args.xgb_predictions)
    eligible = d[d['judge_correct'].isin([0, 1]) & d['score_lightgbm'].notna()].copy()
    common = eligible[eligible['common_eligible']].copy()
    train = common[(common.date >= '2019-01-01') & (common.date < '2024-01-01') &
                   (common.target_end_date < '2024-01-01')].copy()
    cal = common[(common.date >= '2024-01-01') & (common.date < '2024-07-01') &
                 (common.target_end_date < '2024-07-01')].copy()
    sel = common[(common.date >= '2024-07-01') & (common.date < '2025-01-01') &
                 (common.target_end_date < '2025-01-01')].copy()
    test_all = eligible[(eligible.date >= '2025-01-01') & (eligible.date < '2026-01-01')].copy()
    test_common = test_all[test_all.common_eligible].copy()

    for name, f in [('train', train), ('calibration', cal), ('selection', sel),
                    ('test_all', test_all), ('test_common', test_common)]:
        if not len(f) or f['judge_correct'].nunique() != 2:
            raise ValueError(f'Empty or single-class partition {name}: {len(f)} rows')
    if len(sel) != 2124:
        print(f'WARNING: selection has {len(sel)} rows, prior selection showed 2124. '
              'Verify these are the same input file versions before sharing.')
    print('DATA SPLITS:')
    for name, f in [('train', train), ('calibration', cal), ('selection', sel),
                    ('test_all', test_all), ('test_common', test_common)]:
        print(f'  {name:12} {describe(f)}')

    # Same sklearn preprocessing/estimator specification as the selection script.
    judge = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler()),
        ('est', LogisticRegression(C=0.5, max_iter=2000, random_state=SEED))
    ])
    judge.fit(train[['score_lightgbm']], train['judge_correct'].astype(int))
    cal_raw = judge.predict_proba(cal[['score_lightgbm']])[:, 1]
    calibrator = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
    calibrator.fit(cal_raw, cal['judge_correct'].astype(int))

    # Verify that the exported model reproduces the selection experiment.
    sel_p = calibrator.predict(judge.predict_proba(sel[['score_lightgbm']])[:, 1])
    sel_m = scores(sel['judge_correct'], sel_p)
    EXPECTED_SELECTION_BRIER = args.expected_selection_brier
    if abs(sel_m['brier'] - EXPECTED_SELECTION_BRIER) > 1e-8:
        raise ValueError(f'Selection Brier did not reproduce: got {sel_m["brier"]:.12f}, '
                         f'expected {EXPECTED_SELECTION_BRIER:.12f}. '
                         'Stop: likely different input versions or filtering.')

    def predict(frame):
        raw = judge.predict_proba(frame[['score_lightgbm']])[:, 1]
        calibrated = np.clip(calibrator.predict(raw), 0, 1)
        out = frame[['ticker', 'date', 'target_end_date', 'score_lightgbm',
                     'judge_correct', 'common_eligible']].copy()
        out['stat_judge_probability'] = calibrated
        out['stat_judge_probability_raw'] = raw
        out['split'] = 'test_2025_previously_inspected'
        return out.sort_values(['date', 'ticker']).reset_index(drop=True)

    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    all_preds = predict(test_all)
    common_preds = all_preds.loc[all_preds.common_eligible].copy()
    all_preds.to_csv(outdir / 'stat_judge_final_predictions.csv', index=False,
                     date_format='%Y-%m-%d')
    common_preds.to_csv(outdir / 'stat_judge_final_predictions_common.csv', index=False,
                        date_format='%Y-%m-%d')
    # Inference handoff: no correctness labels, forward returns, or target outcomes.
    all_preds.drop(columns=['judge_correct', 'stat_judge_probability_raw']).to_csv(
        outdir / 'stat_judge_llm_handoff_2025.csv', index=False, date_format='%Y-%m-%d')
    joblib.dump({'judge': judge, 'calibrator': calibrator,
                 'feature_columns': ['score_lightgbm'], 'training_cohort': 'both_labels_defined',
                 'seed': SEED}, outdir / 'stat_judge_model.joblib')
    manifest = {
        'primary_forecaster': 'LightGBM',
        'judge': 'LogisticRegression(C=0.5,max_iter=2000,random_state=42)',
        'preprocessing': 'SimpleImputer(median) + StandardScaler (train only)',
        'calibration': 'IsotonicRegression(out_of_bounds=clip), fit on early 2024 only',
        'model_selection': 'score-only calibrated logistic selected by lowest Brier on late 2024',
        'split_definitions': {name: describe(f) for name, f in [
            ('train', train), ('calibration', cal), ('selection', sel),
            ('test_all', test_all), ('test_common', test_common)]},
        'selection_reproduction': sel_m,
        'selection_expected_brier': EXPECTED_SELECTION_BRIER,
        '2025_metrics_all_lightgbm_eligible': scores(all_preds.judge_correct, all_preds.stat_judge_probability),
        '2025_metrics_common_eligible': scores(common_preds.judge_correct, common_preds.stat_judge_probability),
        'benchmark_note': '2025 was already inspected in model development; retrospective evaluation only',
        'scope_note': 'Judge fitted/calibrated on common eligible XGB/LGBM rows to match selected model; prediction exported for all eligible LGBM 2025 rows as well as matched common subset',
        'safety_note': 'stat_judge_llm_handoff_2025.csv excludes judge_correct; provide LLM only point-in-time features and do not expose reliability ground-truth labels',
        'source_lightgbm': str(args.lightgbm_joined), 'source_xgb': str(args.xgb_predictions),
    }
    (outdir / 'stat_judge_manifest.json').write_text(json.dumps(manifest, indent=2))
    print('\nREPRODUCED 2024 SELECTION:', json.dumps(sel_m, indent=2))
    print('\n2025 EVALUATION ALL:', json.dumps(manifest['2025_metrics_all_lightgbm_eligible'], indent=2))
    print('2025 EVALUATION COMMON:', json.dumps(manifest['2025_metrics_common_eligible'], indent=2))
    print('\nSaved to', outdir.resolve())
    print('  stat_judge_final_predictions.csv')
    print('  stat_judge_final_predictions_common.csv')
    print('  stat_judge_llm_handoff_2025.csv')
    print('  stat_judge_model.joblib')
    print('  stat_judge_manifest.json')


if __name__ == '__main__':
    main()
