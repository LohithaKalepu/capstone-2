#!/usr/bin/env python3
"""Diagnostic target-scaled 25-stock cross-sectional five-day XGBoost experiment.

Run: python cross_sectional_xgb.py --data engineered_stock_long.csv --output-dir cross_sectional_results
Development: signal dates through 2025-12-31. 2026+ is never read for evaluation.
Assumes simple_return is adjusted close[t]/adjusted close[t-1] - 1,
and all features for date t are known after close t. Verify upstream first.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from xgboost import XGBRegressor

FEATURES = ['simple_return','return_lag_1','return_lag_2','return_lag_5',
            'return_lag_10','volume_lag_1','volume_lag_5','roc_10','roc_20',
            'ewm_vol_10','relative_return_1','relative_strength_5',
            'relative_strength_20']
H = 5
DEV_END = pd.Timestamp('2025-12-31')
TRAIN_MONTHS = 36
MIN_STOCKS = 20
COST_BPS_PER_SIDE = 10  # applied to absolute change in portfolio weights


def prepare(path):
    d = pd.read_csv(path, parse_dates=['date'])
    needed = set(FEATURES) | {'ticker','date'}
    if needed - set(d):
        raise ValueError(f'Missing required columns: {sorted(needed-set(d))}')
    if d.duplicated(['ticker','date']).any():
        raise ValueError('Duplicate ticker/date rows detected')
    d = d.sort_values(['ticker','date']).reset_index(drop=True)
    d[FEATURES] = d[FEATURES].replace([np.inf,-np.inf],np.nan)
    # IMPORTANT: future targets are computed from the complete source BEFORE
    # date filtering; this does not train on future 2026 labels.
    g = d.groupby('ticker', sort=False)
    f = [g['simple_return'].shift(-j) for j in range(1,H+1)]
    vals = np.column_stack([x.to_numpy(float) for x in f])
    valid = np.isfinite(vals).all(axis=1) & (vals > -1).all(axis=1)
    d['future_5d'] = np.where(valid, np.prod(1+vals, axis=1)-1, np.nan)
    d['target_end_date'] = g['date'].shift(-H)
    # Historical-only factors, available at signal date.
    d['reversal_5d'] = -(g['simple_return'].transform(
        lambda s: (1+s).rolling(5,min_periods=5).apply(np.prod,raw=True)-1))
    # 12-1 momentum: t-252 through t-21 (excludes most recent month)
    d['momentum_12_1'] = g['simple_return'].transform(
        lambda s: (1+s.shift(21)).rolling(231,min_periods=231).apply(np.prod,raw=True)-1)
    d['low_volatility'] = -g['simple_return'].transform(
        lambda s: s.rolling(20,min_periods=20).std())
    # The universe mean is computed from all eligible 25 stocks for each date,
    # before removing observations with missing predictors.
    d['excess_true'] = d['future_5d'] - d.groupby('date')['future_5d'].transform('mean')
    d['realized_median'] = d.groupby('date')['future_5d'].transform('median')
    d['universe_count'] = d.groupby('date')['future_5d'].transform('count')
    d = d.loc[(d.date <= DEV_END) & (d.target_end_date <= DEV_END)
              & (d.universe_count >= MIN_STOCKS)].copy()
    d = d.dropna(subset=FEATURES+['future_5d','excess_true','target_end_date',
                               'reversal_5d','momentum_12_1','low_volatility'])
    d['month'] = d.date.dt.to_period('M')
    if d.empty:
        raise ValueError('No eligible rows after filtering. Check the feature columns.')
    return d


def daily_ic(df, score):
    output=[]
    for date, x in df.groupby('date'):
        if len(x)<MIN_STOCKS or x[score].nunique()<2 or x.future_5d.nunique()<2:
            continue
        ic = spearmanr(x[score], x.future_5d).statistic
        if np.isfinite(ic):
            output.append({'date':date,'score':score,'ic':float(ic),'n_stocks':len(x)})
    return pd.DataFrame(output)


def nw_tstat(values, lags=5):
    """Newey-West HAC t-statistic for mean; Bartlett weights, lag 5."""
    z = np.asarray(values,float)
    z = z[np.isfinite(z)]
    n=len(z)
    if n<lags+3: return None
    c=z-z.mean()
    longvar=np.dot(c,c)/n
    for k in range(1,min(lags,n-1)+1):
        gamma=np.dot(c[k:],c[:-k])/n
        longvar += 2*(1-k/(lags+1))*gamma
    se=np.sqrt(max(longvar,0)/n)
    return float(z.mean()/se) if se>0 else None


def portfolio(nonoverlap, score, cost_bps):
    """One 5-day investment every 5 signal days, no overlapping positions.
    Equal weight top/bottom quintiles: 5 stocks each when 25 are available.
    Cost is paid for changes in positions at entry/exit; baseline flat between
    cohorts. Round-trip gross traded notional per sleeve = 2, thus 2*cost bps.
    Returns computed from same t to t+5 gross simple returns (no cash yield).
    """
    rows=[]
    for date,g in nonoverlap.groupby('date'):
        g=g.sort_values([score,'ticker'])
        if len(g)<MIN_STOCKS: continue
        k=max(1,len(g)//5)
        long=g.tail(k).future_5d.mean()
        short=g.head(k).future_5d.mean()
        gross=float(long-short)
        # long-short roundtrip: long and short each enter/exit, each sleeve 1 notional
        cost=4*cost_bps/10000
        rows.append({'date':date,'gross_spread':gross,'cost':cost,
                     'net_spread':gross-cost,'top_k':k})
    return pd.DataFrame(rows)


def main(args):
    d=prepare(args.data)
    months=sorted(d.month.unique())
    if len(months)<TRAIN_MONTHS+2:
        raise ValueError('Insufficient eligible months for 36m train + validation + test')
    results=[]
    folds=[]
    for i in range(len(months)-TRAIN_MONTHS-1):
        if args.max_folds is not None and len(folds)>=args.max_folds: break
        trainmonths=months[i:i+TRAIN_MONTHS]
        valmonth=months[i+TRAIN_MONTHS]
        testmonth=months[i+TRAIN_MONTHS+1]
        val_start=d.loc[d.month.eq(valmonth),'date'].min()
        test_start=d.loc[d.month.eq(testmonth),'date'].min()
        tr=d.loc[d.month.isin(trainmonths) & d.target_end_date.lt(val_start)]
        va=d.loc[d.month.eq(valmonth) & d.target_end_date.lt(test_start)]
        te=d.loc[d.month.eq(testmonth)].copy()
        if min(len(tr),len(va),len(te)) == 0: continue
        if not (tr.target_end_date.max()<val_start and va.target_end_date.max()<test_start):
            raise AssertionError('Label timing crossed split boundary')
        # Fit using percentage-point targets to prevent L1 regularization
        # from suppressing splits on tiny decimal-return gradients.
        y_train = tr.excess_true * args.target_scale
        y_val = va.excess_true * args.target_scale
        mdl=XGBRegressor(n_estimators=args.estimators,learning_rate=.04,max_depth=3,
                         subsample=.8,colsample_bytree=.8,min_child_weight=10,
                         reg_alpha=.2,reg_lambda=5.,objective='reg:squarederror',
                         eval_metric='rmse',tree_method='hist',random_state=42,
                         n_jobs=args.jobs,verbosity=0)
        mdl.fit(tr[FEATURES],y_train,eval_set=[(va[FEATURES],y_val)],verbose=False)
        te['score_xgb']=mdl.predict(te[FEATURES]) / args.target_scale
        fold_unique = int(te.score_xgb.nunique())
        avg_daily_unique = float(te.groupby('date').score_xgb.nunique().mean())
        n_splits = int((mdl.get_booster().trees_to_dataframe()['Feature'] != 'Leaf').sum())
        te['fold_id']=i+1
        te['train_end']=tr.date.max()
        te['validation_month']=str(valmonth)
        te['test_month']=str(testmonth)
        results.append(te)
        folds.append({'fold_id':i+1,'test_month':str(testmonth),'rounds_used':args.estimators,
                      'n_test':len(te),'train_end':str(tr.date.max().date())})
        print(f'Fold {i+1:03d} test {testmonth} rows={len(te)} '
              f'unique={fold_unique} avg_daily={avg_daily_unique:.2f} '
              f'splits={n_splits} rounds={args.estimators}',flush=True)
    if not results: raise RuntimeError('No completed folds')
    p=pd.concat(results,ignore_index=True).sort_values(['date','ticker']).reset_index(drop=True)
    if p.duplicated(['ticker','date']).any(): raise RuntimeError('Duplicate OOS keys')
    # Predictions are classified relative to each day's median score; ties
    # are excluded from correctness, so output is not forced to 50% positive.
    p['predicted_median']=p.groupby('date')['score_xgb'].transform('median')
    p['pred_above_median']=p.score_xgb.gt(p.predicted_median)
    p['actual_above_median']=p.future_5d.gt(p.realized_median)
    p['judge_correct']=p.pred_above_median.eq(p.actual_above_median).astype(int)
    p['is_predicted_tie']=p.score_xgb.eq(p.predicted_median)
    p['is_actual_tie']=p.future_5d.eq(p.realized_median)
    p.loc[p.is_predicted_tie | p.is_actual_tie,'judge_correct']=np.nan
    scores=['score_xgb','reversal_5d','momentum_12_1','low_volatility']
    ics=pd.concat([daily_ic(p,s) for s in scores],ignore_index=True)
    stats=[]
    for s in scores:
        q=ics.loc[ics.score.eq(s)].sort_values('date')
        stats.append({'score':s,'mean_daily_ic':float(q.ic.mean()),
                      'hac_t_lag5':nw_tstat(q.ic.to_numpy(),5),
                      'ic_days':int(len(q)),
                      'positive_years':int((q.assign(year=q.date.dt.year)
                          .groupby('year').ic.mean()>0).sum()),
                      'years':int(q.date.dt.year.nunique())})
    statdf=pd.DataFrame(stats)
    yearly=(ics.assign(year=ics.date.dt.year)
            .groupby(['score','year']).ic.agg(['mean','count']).reset_index())
    # Use identical every-fifth-date cohort sample across strategies.
    dates=sorted(p.date.unique())
    selected=set(dates[::H])
    cohort=p.loc[p.date.isin(selected)]
    portfolios=pd.concat([portfolio(cohort,s,args.cost_bps).assign(score=s)
                          for s in scores],ignore_index=True)
    port_summary=(portfolios.groupby('score').agg(
        cohorts=('net_spread','size'),gross_mean_5d=('gross_spread','mean'),
        net_mean_5d=('net_spread','mean'),net_std_5d=('net_spread','std')))
    port_summary['illustrative_net_sharpe']=port_summary.net_mean_5d/port_summary.net_std_5d*np.sqrt(252/5)
    # Gate on predefined development requirements, not the apparent visual result.
    x=statdf.set_index('score').loc['score_xgb']
    spread=port_summary.loc['score_xgb']
    pass_rule=bool(x.mean_daily_ic>0 and x.hac_t_lag5 is not None
                   and x.hac_t_lag5>2 and x.positive_years > x.years/2
                   and spread.net_mean_5d>0)
    root=Path(args.output_dir);root.mkdir(parents=True,exist_ok=True)
    columns=['ticker','date','target_end_date','fold_id','train_end','test_month',
             'future_5d','excess_true','score_xgb','pred_above_median',
             'actual_above_median','judge_correct','reversal_5d','momentum_12_1','low_volatility']
    p[columns].to_csv(root/'cross_sectional_oos_predictions.csv',index=False)
    pd.DataFrame(folds).to_csv(root/'folds.csv',index=False)
    ics.to_csv(root/'daily_ic.csv',index=False)
    statdf.to_csv(root/'ic_summary.csv',index=False)
    yearly.to_csv(root/'annual_ic.csv',index=False)
    portfolios.to_csv(root/'portfolio_cohorts.csv',index=False)
    port_summary.to_csv(root/'portfolio_summary.csv')
    summary={'development_only_through':'2025-12-31','horizon_days':H,
             'n_prediction_rows':len(p),'n_dates':p.date.nunique(),
             'judge_accuracy_excluding_ties':float(p.judge_correct.mean()),
             'precommitted_pass':pass_rule,'holdout_2026_evaluated':False,
             'cost_bps_per_side':args.cost_bps,'target_scale':args.target_scale,
             'limitations':['Feature availability and return adjustment require upstream audit',
               'Universe of 25 selected stocks may exhibit survivorship bias',
               'HAC lag 5 approximates dependence from overlapping targets',
               'Non-overlapping 5-day spread ignores execution slippage, borrowing and market impact']}
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    print('\nIC SUMMARY\n'+statdf.to_string(index=False))
    print('\nPORTFOLIO SUMMARY\n'+port_summary.to_string())
    print('\nDECISION\n'+json.dumps(summary,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',required=True)
    ap.add_argument('--output-dir',default='results/forecasting/xgboost_reproduction')
    ap.add_argument('--target-scale',type=float,default=100.0)
    ap.add_argument('--max-folds',type=int,default=None)
    ap.add_argument('--estimators',type=int,default=150)
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--cost-bps',type=float,default=COST_BPS_PER_SIDE)
    args=ap.parse_args()
    if not np.isfinite(args.target_scale) or args.target_scale<=0:
        ap.error('--target-scale must be positive and finite')
    if args.estimators < 1:
        ap.error('--estimators must be >= 1')
    main(args)
