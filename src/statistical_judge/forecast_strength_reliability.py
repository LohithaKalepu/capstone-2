#!/usr/bin/env python3
"""Forecast-strength stratification for audited LightGBM ranking labels.
No judge fitting or test-set threshold tuning. Train-derived bins; dates clustered
in circular moving-block bootstrap. For exploratory assessment, not a confirmatory test.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = {'absolute_score': 'score_lightgbm', 'prediction_distance': 'prediction_distance', 'rank_extremity': 'rank_extremity'}

def split_data(df, date_col, label_col, train_frac=.6, val_frac=.2, purge=5):
    d=df.copy(); d['_date']=pd.to_datetime(d[date_col],errors='coerce').dt.normalize()
    if d['_date'].isna().any(): raise ValueError('Unparseable dates')
    y=pd.to_numeric(d[label_col],errors='coerce')
    kept=d.loc[y.isin([0,1])].copy(); kept[label_col]=y.loc[kept.index].astype(int)
    days=np.sort(kept['_date'].unique()); a=int(len(days)*train_frac); b=int(len(days)*(train_frac+val_frac))
    if purge<5 or min(a-purge,b-a-purge,len(days)-b)<10: raise ValueError('Invalid split or purge')
    sets={'train':days[:a-purge], 'validation':days[a:b-purge], 'test':days[b:]}
    splits={k:kept.loc[kept['_date'].isin(v)].copy() for k,v in sets.items()}
    return kept,splits

def bin_edges(train, n_bins):
    vals=np.asarray(train.dropna(),float)
    if len(vals)<50: raise ValueError('Too few numeric training samples')
    cuts=np.unique(np.quantile(vals,np.linspace(0,1,n_bins+1)[1:-1]))
    if len(cuts)<1: raise ValueError('Feature is constant in training; no strata possible')
    return cuts

def bin_assign(v, edges):
    ans=np.full(len(v),np.nan)
    vals=pd.to_numeric(v,errors='coerce').to_numpy(float)
    good=np.isfinite(vals)
    ans[good]=np.searchsorted(edges,vals[good],side='right')+1
    return ans

def describe_frame(sub, feature, label, bins):
    x=sub.loc[sub['_strength_bin'].notna()].copy()
    agg=x.groupby('_strength_bin',observed=True).agg(rows=(label,'size'),correct=(label,'sum'),dates=('_date','nunique')).reset_index()
    agg['correctness']=agg['correct']/agg['rows'];agg['feature']=feature
    agg=agg.rename(columns={'_strength_bin':'bin'})
    return agg

def bootstrap_top_bottom(test, label, bottom, top, reps, length, seed):
    days=np.sort(test['_date'].unique()); n=len(days)
    idx=pd.Categorical(test['_date'],categories=days).codes
    b=test['_strength_bin'].to_numpy()
    y=test[label].to_numpy(float)
    counts=np.zeros((n,2)); sums=np.zeros((n,2))
    for j,which in enumerate([bottom,top]):
        mask=b==which
        np.add.at(counts[:,j],idx[mask],1)
        np.add.at(sums[:,j],idx[mask],y[mask])
    totals=counts.sum(axis=0)
    if np.any(totals<30):return {'ci95':None,'reason':'Fewer than 30 observations in extreme bin'}
    observed=(sums.sum(axis=0)/totals)
    rng=np.random.default_rng(seed)
    res=[]
    for _ in range(reps):
        starts=rng.integers(0,n,size=int(np.ceil(n/length)))
        selected=(starts[:,None]+np.arange(length))%n
        chosen=selected.ravel()[:n]
        c=counts[chosen].sum(axis=0); s=sums[chosen].sum(axis=0)
        if np.all(c>0):res.append(s[1]/c[1]-s[0]/c[0])
    return {'delta_top_minus_bottom':float(observed[1]-observed[0]), 'ci95':np.quantile(res,[.025,.975]).tolist() if len(res)>=reps*.8 else None,'valid_reps':len(res),'n_bottom':int(totals[0]),'n_top':int(totals[1])}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True);p.add_argument('--outdir',default='results/statistical_judge/lightgbm_forecast_strength')
    p.add_argument('--date-col',default='date');p.add_argument('--label-col',default='judge_correct')
    p.add_argument('--score-col',default='score_lightgbm');p.add_argument('--distance-col',default='prediction_distance');p.add_argument('--extremity-col',default='rank_extremity')
    p.add_argument('--train-frac',type=float,default=.6);p.add_argument('--val-frac',type=float,default=.2)
    p.add_argument('--purge-days',type=int,default=5);p.add_argument('--bins',type=int,default=5)
    p.add_argument('--bootstrap',type=int,default=1000);p.add_argument('--block-length',type=int,default=10);p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); inp=Path(a.input)
    if not inp.exists():p.error('CSV not found: '+str(inp))
    if a.bins<2 or a.bootstrap<100 or a.block_length<5:p.error('Require bins>=2, bootstrap>=100, block-length>=5')
    df=pd.read_csv(inp,low_memory=False)
    cols={'absolute_score':a.score_col,'prediction_distance':a.distance_col,'rank_extremity':a.extremity_col}
    needed=[a.date_col,a.label_col,*cols.values()]
    missing=set(needed)-set(df.columns)
    if missing:p.error('Missing columns: '+str(sorted(missing)))
    eligible,splits=split_data(df,a.date_col,a.label_col,a.train_frac,a.val_frac,a.purge_days)
    print('SPLITS (matching preceding judge analysis):')
    for k,s in splits.items():print(f"  {k:10} rows={len(s):,} dates={s['_date'].nunique()} {s['_date'].min().date()} .. {s['_date'].max().date()}")
    out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True)
    records=[];comparisons=[];metadata={'eligible_rows':len(eligible),'undefined_labels_excluded':len(df)-len(eligible),'features':{},'interpretation':'Exploratory only; no multiplicity correction; must verify point-in-time features.'}
    for feat,col in cols.items():
        for split,s in splits.items():
            v=pd.to_numeric(s[col],errors='coerce')
            s['_strength']=v.abs() if feat=='absolute_score' else v
        train_values=pd.to_numeric(splits['train'][col],errors='coerce')
        if feat=='absolute_score':train_values=train_values.abs()
        try:edges=bin_edges(train_values,a.bins)
        except ValueError as e:
            print(f'WARNING {feat}: {e}');metadata['features'][feat]={'warning':str(e)};continue
        n_bins=len(edges)+1
        metadata['features'][feat]={'input_column':col,'definition':'absolute value' if feat=='absolute_score' else 'as supplied','edges_from_train':edges.tolist(),'effective_bins':n_bins}
        for split,s in splits.items():
            values=pd.to_numeric(s[col],errors='coerce')
            if feat=='absolute_score':values=values.abs()
            s['_strength_bin']=bin_assign(values,edges)
            agg=describe_frame(s,feat,a.label_col,n_bins)
            agg['split']=split
            records.append(agg)
        test=splits['test']
        valid=test['_strength_bin'].notna()
        counts=test.loc[valid,'_strength_bin'].value_counts()
        if 1 not in counts or n_bins not in counts:
            boot={'ci95':None,'reason':'An extreme train-derived bin is absent from test'}
        else:boot=bootstrap_top_bottom(test.loc[valid],a.label_col,1,n_bins,a.bootstrap,a.block_length,a.seed)
        boot['feature']=feat;boot['effective_bins']=n_bins;comparisons.append(boot)
    if not records:raise RuntimeError('No valid strength feature')
    result=pd.concat(records,ignore_index=True)[['feature','split','bin','rows','correct','dates','correctness']]
    result.to_csv(out/'strength_correctness_by_split.csv',index=False)
    pd.DataFrame(comparisons).to_csv(out/'test_top_vs_bottom_bootstrap.csv',index=False)
    (out/'strength_metadata.json').write_text(json.dumps(metadata,indent=2))
    for f in cols:
        print('\n'+f)
        part=result[result['feature']==f]
        if len(part):print(part.pivot(index='bin',columns='split',values='correctness').round(4).to_string())
        match=[x for x in comparisons if x['feature']==f]
        if match:print('TEST TOP - BOTTOM:',match[0])
    print('\nSaved:',out.resolve())
if __name__=='__main__':main()
