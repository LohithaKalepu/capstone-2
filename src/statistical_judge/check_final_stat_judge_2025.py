#!/usr/bin/env python3
"""Audit frozen 2025 LightGBM statistical judge outputs without retraining.

Compares training-prevalence constant, raw logistic and early-2024 isotonic
calibrated logistic on EXACTLY the same 2025 observations. Uses date-block
bootstrap for paired Brier/log-loss differences. Does not select a winner.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

# LightGBM label prevalence on the 17,862-row common eligible training cohort,
# from the user's original controlled-comparison audit.
TRAIN_PREVALENCE = 0.4952972791400739

def evaluate(y,p):
    y=np.asarray(y,dtype=int); p=np.clip(np.asarray(p,dtype=float),1e-10,1-1e-10)
    return {'n':len(y),'prevalence':float(np.mean(y)), 'brier':float(brier_score_loss(y,p)),
            'log_loss':float(log_loss(y,p,labels=[0,1])),
            'auc':float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None}

def ci_bootstrap(df, before, after, n=2000, block=10, seed=42):
    # draw consecutive trading-date blocks, retaining all stock observations per date
    rng=np.random.default_rng(seed); dates=np.sort(df.date.unique()); nd=len(dates)
    if nd < 2*block: raise ValueError('Too few unique trading dates for the selected block length')
    y=df.judge_correct.to_numpy(dtype=int)
    b=df[before].to_numpy(dtype=float); a=df[after].to_numpy(dtype=float)
    idate=df.date.to_numpy()
    idxs=[np.flatnonzero(idate==d) for d in dates]
    stats={k:[] for k in ('brier','log_loss','auc')}
    for _ in range(n):
        ids=[]
        while len(ids)<nd:
            st=int(rng.integers(nd)); ids.extend((st+i)%nd for i in range(block))
        ix=np.concatenate([idxs[j] for j in ids[:nd]])
        eb=evaluate(y[ix],b[ix]); ea=evaluate(y[ix],a[ix])
        for key in stats:
            diff=(eb[key]-ea[key]) if key!='auc' else (ea[key]-eb[key] if ea[key] is not None and eb[key] is not None else None)
            if diff is not None: stats[key].append(diff)
    return {key:{'ci95':np.quantile(v,[.025,.975]).tolist(),
                 'fraction_positive':float(np.mean(np.array(v)>0))}
            for key,v in stats.items() if v}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--predictions',type=Path,default=Path('results/statistical_judge/final_statistical_judge/stat_judge_final_predictions.csv'))
    ap.add_argument('--outdir',type=Path,default=Path('results/statistical_judge/final_statistical_judge/check_2025'))
    ap.add_argument('--baseline-rate',type=float,default=TRAIN_PREVALENCE,
                    help='Correctness prevalence of 2019-2023 common eligible training cohort')
    ap.add_argument('--bootstrap',type=int,default=2000)
    ap.add_argument('--block-length',type=int,default=10)
    args=ap.parse_args()
    if not 0 < args.baseline_rate < 1: ap.error('baseline-rate must be between 0 and 1')
    df=pd.read_csv(args.predictions,parse_dates=['date'])
    required={'ticker','date','judge_correct','stat_judge_probability_raw','stat_judge_probability','common_eligible'}
    if required-set(df.columns): raise ValueError(f'Missing columns: {sorted(required-set(df.columns))}')
    if df.duplicated(['ticker','date']).any(): raise ValueError('Duplicate ticker-date keys')
    if not df.judge_correct.dropna().isin([0,1]).all(): raise ValueError('Invalid labels')
    if df.judge_correct.isna().any(): raise ValueError('Undefined labels in exported evaluation file')
    if df.date.dt.year.nunique()!=1 or df.date.dt.year.iloc[0]!=2025: raise ValueError('Expected 2025-only prediction file')
    for col in ['stat_judge_probability_raw','stat_judge_probability']:
        if df[col].isna().any() or not df[col].between(0,1).all(): raise ValueError(f'Invalid values in {col}')
    df['constant_probability']=args.baseline_rate
    df['raw_logistic_probability']=df.stat_judge_probability_raw
    df['calibrated_logistic_probability']=df.stat_judge_probability
    df['common_eligible']=df.common_eligible.astype(str).str.lower().isin(['true','1','yes'])
    out={'benchmark_training_prevalence':args.baseline_rate,'cohorts':{}}
    rows=[]
    for cohort,sub in [('all_lightgbm_eligible',df),('common_eligible',df[df.common_eligible])]:
        if sub.empty: raise ValueError(f'No rows for cohort {cohort}')
        models={'constant':'constant_probability', 'raw_logistic':'raw_logistic_probability',
                'isotonic_logistic':'calibrated_logistic_probability'}
        metrics={name:evaluate(sub.judge_correct,sub[col]) for name,col in models.items()}
        for name,v in metrics.items(): rows.append({'cohort':cohort,'model':name,**v})
        pairs={'raw_vs_constant':('constant_probability','raw_logistic_probability'),
               'calibrated_vs_constant':('constant_probability','calibrated_logistic_probability'),
               'calibrated_vs_raw':('raw_logistic_probability','calibrated_logistic_probability')}
        comparisons={}
        for name,(before,after) in pairs.items():
            old=evaluate(sub.judge_correct,sub[before]); new=evaluate(sub.judge_correct,sub[after])
            comparisons[name]={'improvement':{
                    'brier':old['brier']-new['brier'],
                    'log_loss':old['log_loss']-new['log_loss'],
                    'auc':new['auc']-old['auc']},
                    'bootstrap':ci_bootstrap(sub,before,after,args.bootstrap,args.block_length)
                                if args.bootstrap else None}
        out['cohorts'][cohort]={'rows':len(sub),'dates':sub.date.nunique(),'metrics':metrics,'comparisons':comparisons}
    args.outdir.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(args.outdir/'metrics_2025.csv',index=False)
    (args.outdir/'paired_comparisons_2025.json').write_text(json.dumps(out,indent=2))
    print('2025 SAME-ROW COMPARISON (lower Brier/logloss better):')
    print(pd.DataFrame(rows).to_string(index=False,float_format=lambda x:f'{x:.6f}'))
    print('\nBrier improvements (+ means second model better):')
    for cohort,content in out['cohorts'].items():
        print(cohort)
        for name,comp in content['comparisons'].items():
            ci=comp['bootstrap']['brier']['ci95'] if comp['bootstrap'] else None
            print(f"  {name}: {comp['improvement']['brier']:+.6f}  CI={ci}")
    print('\nSaved:',args.outdir.resolve())
    print('Interpretation: fixed validation-selected judge; 2025 already inspected, retrospective only. Do not choose winner on 2025.')

if __name__=='__main__': main()
