#!/usr/bin/env python3
"""Freeze existing cross-sectional OOS forecasts; no model training or 2026 evaluation.

Example:
 python3 freeze_cross_sectional_forecasts.py --predictions cross_sectional_results/cross_sectional_dev_2015_2025.csv --features engineered_stock_long.csv
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = ['simple_return','return_lag_1','return_lag_2','return_lag_5','return_lag_10',
            'volume_lag_1','volume_lag_5','roc_10','roc_20','ewm_vol_10',
            'relative_return_1','relative_strength_5','relative_strength_20']
CORE = ['ticker','date','target_end_date','fold_id','train_end','future_5d','excess_true',
        'score_xgb','pred_above_median','actual_above_median','judge_correct']

def sha256(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def bool_col(s):
    a=s.astype('string').str.strip().str.lower()
    if not a.isin(['true','false']).all():
        raise ValueError('Unexpected boolean values: '+str(a[~a.isin(['true','false'])].unique()[:10]))
    return a.eq('true')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--predictions',default='results/forecasting/xgboost_original/cross_sectional_dev_2015_2025.csv')
    ap.add_argument('--features',default='data/processed/engineered_stock_long.csv')
    ap.add_argument('--outdir',default='results/forecasting/xgboost_original/frozen_v1')
    args=ap.parse_args()
    out=Path(args.outdir); out.mkdir(parents=True,exist_ok=True)
    src=Path(args.predictions); feature_file=Path(args.features)
    p=pd.read_csv(src,parse_dates=['date','target_end_date','train_end'])
    if missing:=sorted(set(CORE)-set(p.columns)):
        raise ValueError(f'Missing columns: {missing}')
    if p[CORE].isna().any().drop('judge_correct').any():
        raise ValueError('Missing required non-label values')
    if p.duplicated(['ticker','date']).any():
        raise ValueError('Duplicate ticker/date pairs')
    if not p.date.between('2015-01-01','2025-12-31').all():
        raise ValueError('Unexpected dates outside 2015-2025; 2026 is explicitly excluded')
    if (p.target_end_date>pd.Timestamp('2025-12-31')).any() or (p.target_end_date<=p.date).any():
        raise ValueError('Invalid or post-2025 maturity')
    if (p.train_end>=p.date).any():
        raise ValueError('Training endpoint not before prediction')
    p['pred_above_median']=bool_col(p['pred_above_median'])
    p['actual_above_median']=bool_col(p['actual_above_median'])
    for col in ['future_5d','excess_true','score_xgb','judge_correct']:
        p[col]=pd.to_numeric(p[col],errors='coerce')
    if p[['future_5d','excess_true','score_xgb']].isna().any().any():
        raise ValueError('Missing numeric predictions or targets')
    pred_median=p.groupby('date').score_xgb.transform('median')
    realized_median=p.groupby('date').future_5d.transform('median')
    pred_tie=p.score_xgb.eq(pred_median)
    actual_tie=p.future_5d.eq(realized_median)
    expected_label=(p.score_xgb.gt(pred_median)==p.future_5d.gt(realized_median)).astype(float)
    expected_label[pred_tie|actual_tie]=np.nan
    if not p.pred_above_median.eq(p.score_xgb.gt(pred_median)).all():
        raise ValueError('Predicted median-side label mismatch')
    if not p.actual_above_median.eq(p.future_5d.gt(realized_median)).all():
        raise ValueError('Actual median-side label mismatch')
    if not np.isclose(p.judge_correct.to_numpy(float),expected_label.to_numpy(float),equal_nan=True).all():
        raise ValueError('Correctness label mismatch')
    # Verify date-t excess target construction against stored realized 5d returns.
    expected_excess=p.future_5d-p.groupby('date').future_5d.transform('mean')
    if (p.excess_true-expected_excess).abs().max()>1e-8:
        raise ValueError('Excess target differs from daily cross-sectional mean')
    p['forecast_excess_5d']=p.score_xgb
    p['actual_excess_5d']=p.excess_true
    p['forecast_correct']=p.judge_correct
    p['pred_median_tie']=pred_tie
    p['actual_median_tie']=actual_tie
    p['judge_eligible']=p.forecast_correct.notna()
    p['year']=p.date.dt.year
    if feature_file.exists():
        f=pd.read_csv(feature_file,parse_dates=['date'])
        absent=sorted(set(FEATURES+['ticker','date'])-set(f.columns))
        if absent: raise ValueError('Feature file missing: '+str(absent))
        if f.duplicated(['ticker','date']).any(): raise ValueError('Duplicate feature keys')
        p=p.merge(f[['ticker','date']+FEATURES],on=['ticker','date'],how='left',validate='one_to_one')
        if p[FEATURES].isna().any().any():
            print('WARNING: features contain missing values; judge preprocessing must be train-only')
        feature_status='joined_unverified_as_of_t'
    else:
        feature_status='not_joined_missing_feature_file'
        print('WARNING: no feature file; exporting forecast-only files')
    # Training labels must mature before the start of the next split.
    # Unusable boundary observations remain in full archive, not the judge splits.
    train=p.date.lt('2023-01-01') & p.target_end_date.lt('2023-01-01')
    val=p.date.between('2023-01-01','2023-12-31') & p.target_end_date.lt('2024-01-01')
    test=p.date.between('2024-01-01','2025-12-31') & p.target_end_date.le('2025-12-31')
    p['judge_split']=np.select([train,val,test],['train','validation','test'],default='boundary_excluded')
    p=p.sort_values(['date','ticker']).reset_index(drop=True)
    eligible=p[p.judge_eligible & p.judge_split.ne('boundary_excluded')].copy()
    years=p.groupby('year').agg(observations=('ticker','size'),eligible=('judge_eligible','sum'),
                                predicted_median_ties=('pred_median_tie','sum'),
                                realized_median_ties=('actual_median_tie','sum'),
                                mean_correctness=('forecast_correct','mean'))
    years['coverage']=years.eligible/years.observations
    split=eligible.groupby('judge_split').agg(rows=('ticker','size'),dates=('date','nunique'),
                                            accuracy=('forecast_correct','mean'))
    # CSV (portable) + parquet (preserves dtypes). No files overwritten without explicit output path choice.
    p.to_csv(out/'forecasts_full_2015_2025.csv',index=False)
    eligible.to_csv(out/'judge_eligible_2015_2025.csv',index=False)
    years.to_csv(out/'annual_coverage.csv')
    split.to_csv(out/'judge_split_summary.csv')
    try:
        p.to_parquet(out/'forecasts_full_2015_2025.parquet',index=False)
        eligible.to_parquet(out/'judge_eligible_2015_2025.parquet',index=False)
    except ImportError:
        print('Parquet skipped (install pyarrow if desired); CSV files were saved')
    manifest={
        'status':'PROVISIONAL_FREEZE_PENDING_MANUAL_DATA_AUDIT',
        'source_predictions':str(src),'source_sha256':sha256(src),
        'feature_source':str(feature_file) if feature_file.exists() else None,
        'feature_source_sha256':sha256(feature_file) if feature_file.exists() else None,
        'features_status':feature_status,
        'all_rows':int(len(p)),'eligible_rows_before_split':int(p.judge_eligible.sum()),
        'eligible_rows_after_boundary_exclusion':int(len(eligible)),
        'predicted_median_ties':int(pred_tie.sum()),'realized_median_ties':int(actual_tie.sum()),
        'either_tie':int((pred_tie|actual_tie).sum()),
        'coverage':float(p.judge_eligible.mean()),
        'accuracy_conditional_on_eligibility':float(p.forecast_correct.mean()),
        'judge_target':'Above/below within-date median of 5-day absolute forward returns; exact median ties excluded',
        'split_policy':'train 2015-2022, validation 2023, test 2024-2025; labels matured before next block',
        'holdout_2026':'UNTOUCHED',
        'remaining_manual_checks':['Adjusted-price convention and corporate actions',
                                   'All feature timestamps available at date-t prediction time',
                                   'Walk-forward model training/validation purge and fit chronology',
                                   'Historical universe/survivorship-bias documentation'],
        'note':'Development-era judge splits are exploratory, not fresh independent holdout'
    }
    (out/'freeze_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('\nFREEZE MANIFEST\n'+json.dumps(manifest,indent=2))
    print('\nANNUAL COVERAGE\n'+years.round(4).to_string())
    print('\nJUDGE SPLIT\n'+split.round(4).to_string())
    print('\nSaved to:',out.resolve())

if __name__=='__main__':main()
