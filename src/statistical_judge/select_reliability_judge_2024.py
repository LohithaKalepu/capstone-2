#!/usr/bin/env python3
"""Select a statistical reliability judge without using the repeatedly inspected 2025 test set.

Uses audited LightGBM joined predictions, optionally restricts to common valid
XGBoost/LightGBM stock-date cohort to match controlled comparison.
Train: 2019-2023 with target_end_date before 2024-01-01.
Calibration: 2024-01-01 to 2024-06-30 with target_end_date < 2024-07-01.
Selection: 2024-07-01 to 2024-12-31 with target_end_date before 2025-01-01.

IMPORTANT: 2024 was previously inspected as a validation/calibration period.
This is a retrospective, leakage-controlled *selection diagnostic*, not an
untouched validation study. For confirmation use fresh 2026 data.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.isotonic import IsotonicRegression
from compare_xgb_lightgbm_judges_with_lgbm import (
    NUMERIC,CATEGORICAL,KEY,SEED,metric,prep,input_matrix,model_factory
)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lightgbm-joined',required=True,type=Path)
    ap.add_argument('--xgb-predictions',type=Path,default=None,
                    help='Optional: restrict to same common-eligible stock-dates as controlled comparison')
    ap.add_argument('--outdir',type=Path,default=Path('results/statistical_judge/reliability_judge_selection_2024'))
    ap.add_argument('--calibration-end',default='2024-07-01',
                    help='First date of the selection period (default 2024-07-01)')
    ap.add_argument('--seed',type=int,default=SEED)
    ap.add_argument('--logistic-C',type=float,default=0.5)
    args=ap.parse_args()
    df=pd.read_csv(args.lightgbm_joined,low_memory=False)
    req=set(KEY+NUMERIC+CATEGORICAL+['judge_correct','score_lightgbm','target_end_date'])
    if req-set(df): raise ValueError(f'Missing columns: {sorted(req-set(df))}')
    df['date']=pd.to_datetime(df['date']).dt.normalize()
    df['target_end_date']=pd.to_datetime(df['target_end_date']).dt.normalize()
    df['ticker']=df['ticker'].astype(str).str.strip()
    if df.duplicated(KEY).any(): raise ValueError('Duplicate LightGBM stock-dates')
    if args.xgb_predictions:
        x=pd.read_csv(args.xgb_predictions,usecols=KEY+['judge_correct','target_end_date'],low_memory=False)
        x['date']=pd.to_datetime(x['date']).dt.normalize()
        x['ticker']=x['ticker'].astype(str).str.strip()
        x['target_end_date']=pd.to_datetime(x['target_end_date']).dt.normalize()
        if x.duplicated(KEY).any():raise ValueError('Duplicate XGBoost stock-dates')
        df=df.merge(x,on=KEY,how='inner',validate='one_to_one',suffixes=('','_xgb'))
        mism=(df['target_end_date']!=df['target_end_date_xgb']).sum()
        if mism:raise ValueError(f'{mism} target_end_date mismatches')
        df=df[df.judge_correct_xgb.isin([0,1])].copy()
    df=df[df.judge_correct.isin([0,1]) & df.score_lightgbm.notna()].copy()
    df['judge_correct']=df['judge_correct'].astype(int)
    cut=pd.Timestamp(args.calibration_end)
    if cut.year!=2024:raise ValueError('calibration-end must fall in 2024')
    train=df[(df.date>=pd.Timestamp('2019-01-01')) & (df.date<pd.Timestamp('2024-01-01')) &
             (df.target_end_date<pd.Timestamp('2024-01-01'))].copy()
    cal=df[(df.date>=pd.Timestamp('2024-01-01')) & (df.date<cut) & (df.target_end_date<cut)].copy()
    select=df[(df.date>=cut) & (df.date<pd.Timestamp('2025-01-01')) &
              (df.target_end_date<pd.Timestamp('2025-01-01'))].copy()
    for name,frame in [('train',train),('calibration',cal),('selection',select)]:
        if len(frame)<100 or frame.judge_correct.nunique()!=2:
            raise ValueError(f'{name} too small or has only one target class: {len(frame)}')
        print(f'{name:12} n={len(frame):5,} dates={frame.date.nunique():3} '+
              f'{frame.date.min().date()}..{frame.date.max().date()} correct={frame.judge_correct.mean():.4f}')
    rows=[]
    y=select.judge_correct
    rate=float(train.judge_correct.mean())
    rows.append(dict(judge='constant',feature_set='constant',variant='raw',**metric(y,np.full(len(y),rate))))
    for feature_set,nums,cats in [('score',['score_lightgbm'],[]),
                                   ('regime',NUMERIC,CATEGORICAL),
                                   ('combined',['score_lightgbm']+NUMERIC,CATEGORICAL)]:
        for judge in ['logistic','xgboost','lightgbm']:
            model=Pipeline([('prep',prep(nums,cats)),('est',model_factory(judge,args))])
            model.fit(input_matrix(train,nums,cats),train.judge_correct)
            pc=model.predict_proba(input_matrix(cal,nums,cats))[:,1]
            ps=model.predict_proba(input_matrix(select,nums,cats))[:,1]
            rows.append(dict(judge=judge,feature_set=feature_set,variant='raw',**metric(y,ps)))
            iso=IsotonicRegression(out_of_bounds='clip',y_min=0,y_max=1)
            iso.fit(pc,cal.judge_correct)
            rows.append(dict(judge=judge,feature_set=feature_set,variant='calibrated',**metric(y,iso.predict(ps))))
    tab=pd.DataFrame(rows).sort_values(['brier','log_loss','judge']).reset_index(drop=True)
    out=args.outdir;out.mkdir(parents=True,exist_ok=True)
    tab.to_csv(out/'selection_metrics_2024.csv',index=False)
    summary={'cohort':'common XGBoost/LightGBM valid-label rows' if args.xgb_predictions else 'LightGBM valid-label rows',
             'splits':{k:{'n':len(v),'dates':v.date.nunique(),'first':str(v.date.min().date()),'last':str(v.date.max().date())}
                       for k,v in [('train',train),('calibration',cal),('selection',select)]},
             'primary_metric':'brier (lower is better)',
             'best_by_brier':tab.iloc[0][['judge','feature_set','variant','brier','log_loss','auc']].to_dict(),
             'caution':'2024 was previously analyzed. This procedure separates calibration and selection, but does not create a fresh confirmatory holdout.'}
    (out/'selection_summary_2024.json').write_text(json.dumps(summary,indent=2,default=str))
    print('\n2024 SELECTION RESULTS (sorted by Brier):\n'+tab.to_string(index=False,float_format=lambda n:f'{n:.6f}'))
    print('\nSaved to:',out.resolve())

if __name__=='__main__':main()
