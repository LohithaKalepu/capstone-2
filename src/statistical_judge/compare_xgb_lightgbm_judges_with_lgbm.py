#!/usr/bin/env python3
"""Controlled cross-forecaster cross-sectional reliability-judge comparison.

Inputs:
  --lightgbm-joined audited LightGBM/context joined CSV
  --xgb-predictions original XGBoost cross-sectional OOS CSV

Same ticker-date rows, same observed context, same calendar splits, same
judge architectures, hyperparameters, and calibration method across both forecasters.
Judges: regularized logistic regression, XGBoost, and LightGBM.
Use available, model-specific judge_correct labels. Missing/tied labels are
excluded from BOTH on the matched common-eligible cohort; no relabeling.

CAUTION: Both forecasters' reliability labels can legitimately differ. Brier
scores predict *different correctness targets*; do not interpret a lower Brier
as proof one base forecaster forecasts better. Verify point-in-time features.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ['market_return_1d','market_return_5d','market_return_20d',
           'market_volatility_20d','market_breadth',
           'stock_return_1d','stock_return_5d','stock_return_20d',
           'stock_volatility_20d']
CATEGORICAL = ['trend_regime','volatility_regime','correlation_regime','drawdown_regime']
KEY = ['ticker','date']
SEED = 42


def metric(y, prob):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(prob, dtype=float), 1e-10, 1 - 1e-10)
    return {'n': int(len(y)), 'prevalence': float(y.mean()),
            'brier': float(brier_score_loss(y, p)),
            'log_loss': float(log_loss(y, p, labels=[0,1])),
            'auc': float(roc_auc_score(y,p)) if np.unique(y).size == 2 else None}


def improvements(y, a, b):
    x, z = metric(y,a), metric(y,b)
    return {'brier': x['brier'] - z['brier'],
            'log_loss': x['log_loss'] - z['log_loss'],
            'auc': z['auc'] - x['auc'] if x['auc'] is not None and z['auc'] is not None else None}


def prep(num, cat):
    blocks=[]
    if num:
        blocks.append(('numeric', Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler())]), num))
    if cat:
        blocks.append(('categorical', Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), cat))
    return ColumnTransformer(blocks, remainder='drop', sparse_threshold=0)


def model_factory(kind, args):
    if kind == 'logistic':
        return LogisticRegression(C=args.logistic_C, max_iter=2000, random_state=args.seed)
    if kind == 'lightgbm':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=200, max_depth=2, num_leaves=4,
                              learning_rate=0.03, min_child_samples=30,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              reg_lambda=15, reg_alpha=2, objective='binary',
                              verbosity=-1, n_jobs=4, random_state=args.seed)
    if kind != 'xgboost':
        raise ValueError(f'Unknown judge architecture: {kind}')
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=200, max_depth=2, learning_rate=0.03,
                         min_child_weight=15, subsample=0.8, colsample_bytree=0.8,
                         reg_lambda=15, reg_alpha=2, objective='binary:logistic',
                         eval_metric='logloss', tree_method='hist', n_jobs=4,
                         random_state=args.seed)


def input_matrix(frame, nums, cats):
    x = frame[nums+cats].copy()
    for c in nums:
        x[c] = pd.to_numeric(x[c], errors='coerce').replace([np.inf,-np.inf],np.nan)
    for c in cats:
        x[c] = x[c].astype('string').fillna('__MISSING__').astype(str)
    return x


def block_bootstrap(frame, pairs, reps, length, seed):
    days=np.sort(frame['date'].unique())
    nd=len(days)
    if nd < 2*length:
        raise ValueError('Insufficient test dates for bootstrap block length')
    rng=np.random.default_rng(seed)
    by_date=[np.flatnonzero(frame['date'].to_numpy()==day) for day in days]
    preds={col: frame[col].to_numpy(dtype=float) for pair in pairs.values() for col in pair[1:]}
    labels={c: frame[c].to_numpy(dtype=int) for c in {pair[0] for pair in pairs.values()}}
    results={key:{'brier':[], 'log_loss':[], 'auc':[]} for key in pairs}
    for _ in range(reps):
        d=[]
        while len(d)<nd:
            start=int(rng.integers(0,nd))
            d.extend((start+i)%nd for i in range(length))
        ix=np.concatenate([by_date[j] for j in d[:nd]])
        for name,(ycol,oldcol,newcol) in pairs.items():
            dif=improvements(labels[ycol][ix],preds[oldcol][ix],preds[newcol][ix])
            for k,v in dif.items():
                if v is not None: results[name][k].append(v)
    return {key:{k:{'ci95':list(map(float,np.quantile(v,[.025,.975]))),
                     'fraction_positive':float(np.mean(np.asarray(v)>0))}
                 for k,v in m.items() if v}
            for key,m in results.items()}


def summarize(frame):
    return dict(rows=int(len(frame)), dates=int(frame['date'].nunique()),
                first=frame['date'].min().strftime('%Y-%m-%d'),
                last=frame['date'].max().strftime('%Y-%m-%d'),
                xgb_correctness=float(frame['label_xgb'].mean()),
                lightgbm_correctness=float(frame['label_lightgbm'].mean()))


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--lightgbm-joined',required=True,type=Path)
    p.add_argument('--xgb-predictions',required=True,type=Path)
    p.add_argument('--outdir',default='results/statistical_judge/controlled_forecaster_judges',type=Path)
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--block-length',type=int,default=10)
    p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--logistic-C',type=float,default=0.5)
    p.add_argument('--inspect',action='store_true')
    args=p.parse_args()
    if args.block_length < 5: p.error('--block-length must be >=5 for five-day labels')
    lgb=pd.read_csv(args.lightgbm_joined,low_memory=False)
    xgb=pd.read_csv(args.xgb_predictions,low_memory=False)
    if args.inspect:
        print('LightGBM columns:',list(lgb.columns));print('XGBoost columns:',list(xgb.columns))
        return
    lreq=set(KEY+NUMERIC+CATEGORICAL+['score_lightgbm','judge_correct','target_end_date'])
    xreq=set(KEY+['score_xgb','judge_correct','target_end_date'])
    if lreq-set(lgb): raise ValueError(f'LightGBM joined missing {sorted(lreq-set(lgb))}')
    if xreq-set(xgb): raise ValueError(f'XGBoost OOS missing {sorted(xreq-set(xgb))}')
    for name,df in [('LightGBM',lgb),('XGBoost',xgb)]:
        df['date']=pd.to_datetime(df['date'],errors='raise').dt.normalize()
        df['ticker']=df['ticker'].astype(str).str.strip()
        df['target_end_date']=pd.to_datetime(df['target_end_date'],errors='raise').dt.normalize()
        if df.duplicated(KEY).any(): raise ValueError(f'Duplicate ticker-date in {name}')
    source_xcols = KEY + ['score_xgb','judge_correct','target_end_date']
    for extra in ['future_5d','predicted_median_tie','realized_median_tie']:
        if extra in xgb.columns: source_xcols.append(extra)
    merged=lgb.merge(xgb[source_xcols],on=KEY,how='inner',validate='one_to_one',suffixes=('_lightgbm','_xgb'))
    # Both inputs are forecast outputs with a target_end_date. For safety, use both.
    audit={'lightgbm_rows':len(lgb),'xgb_rows':len(xgb),'common_stock_dates':len(merged)}
    for suffix in ('lightgbm','xgb'):
        label=pd.to_numeric(merged[f'judge_correct_{suffix}'],errors='coerce')
        if not bool(label.dropna().isin([0,1]).all()):
            raise ValueError(f'Nonbinary label in {suffix}')
        merged[f'label_{suffix}']=label
        audit[f'{suffix}_undefined_common_rows']=int(label.isna().sum())
    audit['both_labels_defined']=int(merged[['label_lightgbm','label_xgb']].notna().all(axis=1).sum())
    audit['label_disagreements_among_both_defined']=int((merged.loc[merged[['label_lightgbm','label_xgb']].notna().all(axis=1),'label_lightgbm'] != merged.loc[merged[['label_lightgbm','label_xgb']].notna().all(axis=1),'label_xgb']).sum())
    audit['target_end_date_disagreements']=int((merged.target_end_date_lightgbm != merged.target_end_date_xgb).sum())
    if audit['target_end_date_disagreements']:
        raise ValueError(f"Target end dates disagree on {audit['target_end_date_disagreements']} common rows. Audit horizon alignment before proceeding.")
    if 'future_5d_lightgbm' in merged and 'future_5d_xgb' in merged:
        a=pd.to_numeric(merged.future_5d_lightgbm,errors='coerce')
        b=pd.to_numeric(merged.future_5d_xgb,errors='coerce')
        both=a.notna()&b.notna()
        audit['future_returns_max_abs_difference']=float(np.max(np.abs(a[both]-b[both]))) if both.any() else None
        if both.any() and float(np.max(np.abs(a[both]-b[both])))>1e-7:
            raise ValueError('Forward 5d return values differ between sources: cannot safely compare without auditing labels')
    for c in NUMERIC:
        if pd.to_numeric(merged[c],errors='coerce').notna().sum()==0:
            raise ValueError(f'All values missing from numeric feature {c}; regenerate audited joined file with stock features')
    for c in CATEGORICAL:
        if merged[c].isna().all(): raise ValueError(f'All values missing from categorical feature {c}')
    audit['context_regime_columns']=NUMERIC+CATEGORICAL
    audit['unverified_context_forecast_features_excluded']=['ensemble_predicted_return','prediction_dispersion','direction_agreement']
    eligible=merged.dropna(subset=['label_lightgbm','label_xgb','score_lightgbm','score_xgb']).copy()
    eligible['label_lightgbm']=eligible['label_lightgbm'].astype(int)
    eligible['label_xgb']=eligible['label_xgb'].astype(int)
    # Original XGB calendar design. Require each forecaster's target_end_date to be before next period.
    train=eligible[(eligible.date.dt.year.between(2019,2023)) & (eligible.target_end_date_lightgbm < pd.Timestamp('2024-01-01'))].copy()
    val=eligible[(eligible.date.dt.year==2024) & (eligible.target_end_date_lightgbm < pd.Timestamp('2025-01-01'))].copy()
    test=eligible[(eligible.date.dt.year==2025)].copy()
    parts={'train':train,'validation':val,'test':test}
    for name,part in parts.items():
        if len(part)<50 or part.label_lightgbm.nunique()!=2 or part.label_xgb.nunique()!=2:
            raise ValueError(f'{name}: too few common eligible rows or a label contains only one class')
    audit['common_eligible_rows_all_years']=len(eligible)
    audit['splits']={name:summarize(df) for name,df in parts.items()}
    # Explicit caution: a point-in-time audit is still required outside this script.
    out=args.outdir;out.mkdir(parents=True,exist_ok=True)
    valout=val[KEY+['label_lightgbm','label_xgb']].copy()
    testout=test[KEY+['label_lightgbm','label_xgb']].copy()
    records=[]
    pairs={}
    for forecaster,score in [('xgb','score_xgb'),('lightgbm','score_lightgbm')]:
        label=f'label_{forecaster}'
        rate=float(train[label].mean())
        for part,outframe in [(val,valout),(test,testout)]: outframe[f'{forecaster}_constant']=rate
        records.append({'forecaster':forecaster,'judge':'constant','feature_set':'constant','variant':'raw',
                        'validation':metric(val[label],valout[f'{forecaster}_constant']),
                        'test':metric(test[label],testout[f'{forecaster}_constant'])})
        for features,nums,cats in [('score',[score],[]),('regime',NUMERIC,CATEGORICAL),('combined',[score]+NUMERIC,CATEGORICAL)]:
            for kind in ['logistic','xgboost','lightgbm']:
                name=f'{forecaster}_{kind}_{features}'
                pipe=Pipeline([('prep',prep(nums,cats)),('est',model_factory(kind,args))])
                pipe.fit(input_matrix(train,nums,cats),train[label].astype(int))
                raw_val=pipe.predict_proba(input_matrix(val,nums,cats))[:,1]
                raw_test=pipe.predict_proba(input_matrix(test,nums,cats))[:,1]
                iso=IsotonicRegression(y_min=0,y_max=1,out_of_bounds='clip')
                iso.fit(raw_val,val[label].astype(int))
                calibrated=iso.predict(raw_test)
                valout[f'{name}_raw']=raw_val
                testout[f'{name}_raw']=raw_test
                testout[f'{name}_calibrated']=calibrated
                for variant,probs in [('raw',raw_test),('calibrated',calibrated)]:
                    records.append({'forecaster':forecaster,'judge':kind,'feature_set':features,'variant':variant,
                                    'validation':metric(val[label],raw_val) if variant=='raw' else None,
                                    'test':metric(test[label],probs)})
            # end judge loop
        for kind in ['logistic','xgboost','lightgbm']:
            for variant in ['raw','calibrated']:
                scorecol=f'{forecaster}_{kind}_score_{variant}'
                combinedcol=f'{forecaster}_{kind}_combined_{variant}'
                pairs[f'{forecaster}_{kind}_{variant}_combined_minus_score']=(label,scorecol,combinedcol)
                pairs[f'{forecaster}_{kind}_{variant}_score_minus_constant']=(label,f'{forecaster}_constant',scorecol)
                pairs[f'{forecaster}_{kind}_{variant}_combined_minus_constant']=(label,f'{forecaster}_constant',combinedcol)
    differences={name:improvements(testout[y],testout[a],testout[b]) for name,(y,a,b) in pairs.items()}
    ci=block_bootstrap(testout,pairs,args.bootstrap,args.block_length,args.seed) if args.bootstrap>0 else {}
    rows=[]
    for rec in records:
        rows.append({k:rec[k] for k in ['forecaster','judge','feature_set','variant']} | rec['test'])
    pd.DataFrame(rows).to_csv(out/'test_metrics.csv',index=False)
    testout.to_csv(out/'test_predictions.csv',index=False)
    valout.to_csv(out/'validation_predictions.csv',index=False)
    (out/'comparison.json').write_text(json.dumps({'audit':audit,'metrics':records,'improvements':differences,'bootstrap':ci,
        'model_hyperparams':{'logistic_C':args.logistic_C,'xgb_estimators':200,'xgb_depth':2,
                             'xgb_lr':.03,'xgb_l1':2,'xgb_l2':15,
                             'lightgbm_estimators':200,'lightgbm_depth':2,'lightgbm_leaves':4,
                             'lightgbm_min_child_samples':30,'lightgbm_lr':.03,
                             'lightgbm_l1':2,'lightgbm_l2':15},
        'design_notes':['Identical common eligible ticker-dates, context, calendar splits and hyperparameters.',
                        '2024 is used to fit isotonic calibration; 2025 is test.',
                        'Calibration metrics on 2024 are in-sample for isotonic; avoid using these to claim calibration generalizes.',
                        'No automatic leakage verification: audit context feature timestamps.',
                        '2025 was previously inspected: this is a retrospective controlled comparison, not an untouched confirmatory test.',
                        'LightGBM judge hyperparameters were fixed before this additional run; this is an exploratory architecture extension.',
                        'Do not compare forecasters solely by judge Brier: correctness labels differ.']},indent=2))
    print('\nDATA AUDIT:',json.dumps(audit,indent=2))
    print('\nHELD-OUT 2025 TEST METRICS:')
    print(pd.DataFrame(rows).to_string(index=False,float_format=lambda x:f'{x:.5f}'))
    print('\nCOMBINED VS SCORE (positive = regimes help):')
    for name in pairs:
        if name.endswith('_combined_minus_score'):
            print(name, json.dumps(differences[name]),'CI:',json.dumps(ci.get(name,{})))
    print('\nSaved:',out.resolve())

if __name__=='__main__':
    main()
