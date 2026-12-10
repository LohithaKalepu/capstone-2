#!/usr/bin/env python3
"""LightGBM diagnostic matched to cross_sectional_xgb.py's five-day experiment.

Same 13 features, target definition, 36-month rolling training window, one-month
purged validation gap, monthly OOS tests, IC and portfolio accounting.

LightGBM parameters are fixed in advance, not selected on test results.
The validation month is left unused to preserve a comparable training
window and purging protocol. Training targets are scaled 100x and predictions
are converted back to decimal excess returns. This is an exploratory diagnostic, NOT a new
untouched holdout. Verify feature timestamp/price adjustment upstream.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from lightgbm import LGBMRegressor

FEATURES = ['simple_return','return_lag_1','return_lag_2','return_lag_5',
            'return_lag_10','volume_lag_1','volume_lag_5','roc_10','roc_20',
            'ewm_vol_10','relative_return_1','relative_strength_5',
            'relative_strength_20']
H = 5
DEV_END = pd.Timestamp('2025-12-31')
TRAIN_MONTHS = 36
MIN_STOCKS = 20
COST_BPS_PER_SIDE = 10


def prepare(path):
    d = pd.read_csv(path, parse_dates=['date'])
    needed = set(FEATURES) | {'ticker', 'date'}
    if needed - set(d):
        raise ValueError(f'Missing required columns: {sorted(needed - set(d))}')
    if d.duplicated(['ticker', 'date']).any():
        raise ValueError('Duplicate ticker/date rows detected')
    d = d.sort_values(['ticker', 'date']).reset_index(drop=True)
    d[FEATURES] = d[FEATURES].replace([np.inf, -np.inf], np.nan)
    g = d.groupby('ticker', sort=False)
    future = [g['simple_return'].shift(-j) for j in range(1, H + 1)]
    values = np.column_stack([x.to_numpy(float) for x in future])
    valid = np.isfinite(values).all(axis=1) & (values > -1).all(axis=1)
    d['future_5d'] = np.where(valid, np.prod(1 + values, axis=1) - 1, np.nan)
    d['target_end_date'] = g['date'].shift(-H)
    d['reversal_5d'] = -(g['simple_return'].transform(
        lambda s: (1 + s).rolling(5, min_periods=5).apply(np.prod, raw=True) - 1))
    d['momentum_12_1'] = g['simple_return'].transform(
        lambda s: (1 + s.shift(21)).rolling(231, min_periods=231).apply(np.prod, raw=True) - 1)
    d['low_volatility'] = -g['simple_return'].transform(
        lambda s: s.rolling(20, min_periods=20).std())
    d['excess_true'] = d['future_5d'] - d.groupby('date')['future_5d'].transform('mean')
    d['realized_median'] = d.groupby('date')['future_5d'].transform('median')
    d['universe_count'] = d.groupby('date')['future_5d'].transform('count')
    d = d.loc[(d.date <= DEV_END) & (d.target_end_date <= DEV_END)
              & (d.universe_count >= MIN_STOCKS)].copy()
    d = d.dropna(subset=FEATURES + ['future_5d', 'excess_true', 'target_end_date',
                                    'reversal_5d', 'momentum_12_1', 'low_volatility'])
    d['month'] = d.date.dt.to_period('M')
    if d.empty:
        raise ValueError('No eligible rows after filtering')
    return d


def daily_ic(df, score):
    rows = []
    for date, x in df.groupby('date'):
        if len(x) < MIN_STOCKS or x[score].nunique() < 2 or x.future_5d.nunique() < 2:
            continue
        ic = spearmanr(x[score], x.future_5d).statistic
        if np.isfinite(ic):
            rows.append({'date': date, 'score': score, 'ic': float(ic), 'n_stocks': len(x)})
    return pd.DataFrame(rows, columns=['date', 'score', 'ic', 'n_stocks'])


def nw_tstat(values, lags=5):
    z = np.asarray(values, float)
    z = z[np.isfinite(z)]
    n = len(z)
    if n < lags + 3:
        return None
    centered = z - z.mean()
    longvar = np.dot(centered, centered) / n
    for k in range(1, min(lags, n - 1) + 1):
        gamma = np.dot(centered[k:], centered[:-k]) / n
        longvar += 2 * (1 - k / (lags + 1)) * gamma
    se = np.sqrt(max(longvar, 0) / n)
    return float(z.mean() / se) if se > 0 else None


def portfolio(nonoverlap, score, cost_bps):
    rows = []
    for date, g in nonoverlap.groupby('date'):
        g = g.sort_values([score, 'ticker'])
        if len(g) < MIN_STOCKS:
            continue
        k = max(1, len(g) // 5)
        gross = float(g.tail(k).future_5d.mean() - g.head(k).future_5d.mean())
        cost = 4 * cost_bps / 10000
        rows.append({'date': date, 'gross_spread': gross, 'cost': cost,
                     'net_spread': gross - cost, 'top_k': k})
    return pd.DataFrame(rows)


def main(args):
    d = prepare(args.data)
    months = sorted(d.month.unique())
    if len(months) < TRAIN_MONTHS + 2:
        raise ValueError('Insufficient eligible months for training, validation, test')
    results, folds = [], []
    for i in range(len(months) - TRAIN_MONTHS - 1):
        if args.max_folds is not None and len(folds) >= args.max_folds:
            break
        trainmonths = months[i:i + TRAIN_MONTHS]
        valmonth = months[i + TRAIN_MONTHS]
        testmonth = months[i + TRAIN_MONTHS + 1]
        val_start = d.loc[d.month.eq(valmonth), 'date'].min()
        test_start = d.loc[d.month.eq(testmonth), 'date'].min()
        tr = d.loc[d.month.isin(trainmonths) & d.target_end_date.lt(val_start)]
        va = d.loc[d.month.eq(valmonth) & d.target_end_date.lt(test_start)]
        te = d.loc[d.month.eq(testmonth)].copy()
        if min(len(tr), len(va), len(te)) == 0:
            continue
        if not (tr.target_end_date.max() < val_start and va.target_end_date.max() < test_start):
            raise AssertionError('Label timing crossed split boundary')
        # Fixed configuration for diagnostic comparability. No test-month tuning.
        model = LGBMRegressor(
            objective='regression', n_estimators=args.estimators,
            learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=100, min_child_weight=1e-3,
            min_split_gain=0.0, reg_alpha=0.0, reg_lambda=1.0,
            colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
            random_state=42, n_jobs=args.jobs, verbosity=-1,
        )
        model.fit(tr[FEATURES], tr.excess_true * args.target_scale)
        te['score_lightgbm'] = model.predict(te[FEATURES]) / args.target_scale
        te['fold_id'] = i + 1
        te['train_end'] = tr.date.max()
        te['test_month'] = str(testmonth)
        results.append(te)
        distinct = int(te.score_lightgbm.nunique())
        splits = int(model.booster_.feature_importance(importance_type='split').sum())
        folds.append({'fold_id': i + 1, 'test_month': str(testmonth),
                      'n_test': len(te), 'train_end': str(tr.date.max().date()),
                      'distinct_month_scores': distinct, 'tree_splits': splits,
                      'avg_daily_distinct': float(te.groupby('date').score_lightgbm.nunique().mean())})
        print(f'Fold {i+1:03d} test {testmonth} rows={len(te)} '
              f'unique={distinct} avg_daily={folds[-1]["avg_daily_distinct"]:.2f} '
              f'splits={splits}', flush=True)
    if not results:
        raise RuntimeError('No completed folds')
    p = pd.concat(results, ignore_index=True).sort_values(['date', 'ticker']).reset_index(drop=True)
    if p.duplicated(['ticker', 'date']).any():
        raise RuntimeError('Duplicate OOS keys')
    p['predicted_median'] = p.groupby('date').score_lightgbm.transform('median')
    p['pred_above_median'] = p.score_lightgbm.gt(p.predicted_median)
    p['actual_above_median'] = p.future_5d.gt(p.realized_median)
    p['judge_correct'] = p.pred_above_median.eq(p.actual_above_median).astype(float)
    p['is_predicted_tie'] = p.score_lightgbm.eq(p.predicted_median)
    p['is_actual_tie'] = p.future_5d.eq(p.realized_median)
    p.loc[p.is_predicted_tie | p.is_actual_tie, 'judge_correct'] = np.nan
    scores = ['score_lightgbm', 'reversal_5d', 'momentum_12_1', 'low_volatility']
    ics = pd.concat([daily_ic(p, s) for s in scores], ignore_index=True)
    stats = []
    for score in scores:
        q = ics.loc[ics.score.eq(score)].sort_values('date')
        stats.append({'score': score, 'mean_daily_ic': float(q.ic.mean()),
                      'hac_t_lag5': nw_tstat(q.ic.to_numpy(), 5),
                      'ic_days': int(len(q)),
                      'positive_years': int((q.assign(year=q.date.dt.year)
                          .groupby('year').ic.mean() > 0).sum()),
                      'years': int(q.date.dt.year.nunique())})
    statdf = pd.DataFrame(stats)
    yearly = (ics.assign(year=ics.date.dt.year)
              .groupby(['score', 'year']).ic.agg(['mean', 'count']).reset_index())
    dates = sorted(p.date.unique())
    cohort = p.loc[p.date.isin(set(dates[::H]))]
    portfolios = pd.concat([portfolio(cohort, s, args.cost_bps).assign(score=s)
                            for s in scores], ignore_index=True)
    port_summary = portfolios.groupby('score').agg(
        cohorts=('net_spread', 'size'), gross_mean_5d=('gross_spread', 'mean'),
        net_mean_5d=('net_spread', 'mean'), net_std_5d=('net_spread', 'std'))
    port_summary['illustrative_net_sharpe'] = (port_summary.net_mean_5d
        / port_summary.net_std_5d * np.sqrt(252 / 5))
    x = statdf.set_index('score').loc['score_lightgbm']
    spread = port_summary.loc['score_lightgbm']
    pass_rule = bool(x.mean_daily_ic > 0 and x.hac_t_lag5 is not None
                     and x.hac_t_lag5 > 2 and x.positive_years > x.years / 2
                     and spread.net_mean_5d > 0)
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    columns = ['ticker', 'date', 'target_end_date', 'fold_id', 'train_end', 'test_month',
               'future_5d', 'excess_true', 'score_lightgbm', 'pred_above_median',
               'actual_above_median', 'judge_correct', 'reversal_5d',
               'momentum_12_1', 'low_volatility']
    p[columns].to_csv(root / 'lightgbm_oos_predictions.csv', index=False)
    pd.DataFrame(folds).to_csv(root / 'folds.csv', index=False)
    ics.to_csv(root / 'daily_ic.csv', index=False)
    statdf.to_csv(root / 'ic_summary.csv', index=False)
    yearly.to_csv(root / 'annual_ic.csv', index=False)
    portfolios.to_csv(root / 'portfolio_cohorts.csv', index=False)
    port_summary.to_csv(root / 'portfolio_summary.csv')
    summary = {'development_only_through': str(DEV_END.date()),
               'horizon_days': H, 'n_prediction_rows': len(p), 'n_dates': p.date.nunique(),
               'judge_accuracy_excluding_ties': float(p.judge_correct.mean()),
               'missing_judge_label_rate': float(p.judge_correct.isna().mean()),
               'months_with_le_5_unique_scores': int((pd.DataFrame(folds).distinct_month_scores <= 5).sum()),
               'dates_with_le_5_unique_scores': int((p.groupby('date').score_lightgbm.nunique() <= 5).sum()),
               'lightgbm_n_estimators': args.estimators, 'target_scale': args.target_scale, 'precommitted_pass': pass_rule,
               'holdout_2026_evaluated': False, 'cost_bps_per_side': args.cost_bps,
               'limitations': [
                   'Feature availability and adjusted-price vintage need upstream audit',
                   '25-stock selected universe may exhibit survivorship bias',
                   '2025 already inspected in prior model experiments; exploratory comparison only',
                   'Five-day targets overlap; HAC lag 5 is an approximation',
                   'Cost model ignores slippage, borrowing and market impact',
                   'Validation month intentionally unused for this fixed-configuration diagnostic']}
    (root / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('\nIC SUMMARY\n' + statdf.to_string(index=False))
    print('\nPORTFOLIO SUMMARY\n' + port_summary.to_string())
    print('\nDECISION\n' + json.dumps(summary, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True)
    ap.add_argument('--output-dir', default='results/forecasting/lightgbm')
    ap.add_argument('--max-folds', type=int, default=None)
    ap.add_argument('--estimators', type=int, default=150)
    ap.add_argument('--target-scale', type=float, default=100.0)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--cost-bps', type=float, default=COST_BPS_PER_SIDE)
    args = ap.parse_args()
    if args.estimators < 1 or args.jobs == 0:
        ap.error('--estimators must be positive and --jobs must not be 0')
    if not np.isfinite(args.target_scale) or args.target_scale <= 0:
        ap.error('--target-scale must be positive and finite')
    main(args)
