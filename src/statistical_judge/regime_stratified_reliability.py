#!/usr/bin/env python3
"""Explore LightGBM ranking correctness by market regime, without training another judge.

Matches the chronological eligible-date splits of statistical_judge_regime_lgbm_xgb.py:
60/20/20 date fractions, purge last 5 train dates and last 5 validation dates.
Bootstrap uses circular moving blocks of consecutive test trading dates; every stock
on each resampled date moves as a cluster. Comparisons are exploratory, not adjusted
for multiple comparisons. Requires: pandas, numpy.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_CATS = 'trend_regime,volatility_regime,correlation_regime,drawdown_regime'


def parse_cols(s):
    return [x.strip() for x in s.split(',') if x.strip()]


def split_eligible(df, date_col, label_col, train_frac, val_frac, purge):
    df = df.copy()
    df['_date'] = pd.to_datetime(df[date_col], errors='coerce').dt.normalize()
    if df['_date'].isna().any():
        raise ValueError('Missing/unparseable dates detected')
    labels = pd.to_numeric(df[label_col], errors='coerce')
    eligible = df.loc[labels.isin([0, 1])].copy()
    eligible[label_col] = labels.loc[eligible.index].astype('int64')
    eligible = eligible.sort_values('_date').reset_index(drop=True)
    days = np.sort(eligible['_date'].unique())
    a = int(len(days) * train_frac)
    b = int(len(days) * (train_frac + val_frac))
    if purge < 5 or min(a - purge, b - a - purge, len(days) - b) < 10:
        raise ValueError('Invalid splits or purge (>=5 trading dates required)')
    split_days = {'train':days[:a-purge], 'validation':days[a:b-purge], 'test':days[b:]}
    splits = {k:eligible[eligible['_date'].isin(d)].copy() for k,d in split_days.items()}
    return eligible, splits


def group_summary(df, col, label):
    r = df.groupby(col, observed=True, dropna=False).agg(
        rows=(label, 'size'), correct=(label, 'sum'), trading_dates=('_date', 'nunique'))
    r['correctness'] = r['correct'] / r['rows']
    return r.reset_index()


def moving_date_block_ci(df, cat_col, label_col, reps, block_length, seed):
    """CI of each regime hit rate and difference versus all other regime categories.

    Resample *dates*, not rows, using overlapping circular moving blocks.
    All observations belonging to the same date travel together.
    """
    days = np.sort(df['_date'].unique())
    n = len(days)
    if n < 15:
        raise ValueError('Too few test dates for block bootstrap')
    levels = sorted(df[cat_col].unique().tolist())
    cats = pd.Categorical(df[cat_col], categories=levels).codes
    y = df[label_col].to_numpy(dtype=float)
    day_idx = pd.Categorical(df['_date'], categories=days).codes
    # Aggregate by (date, category) so bootstrap avoids expanding rows.
    n_by = np.zeros((n, len(levels)), dtype=float)
    sum_by = np.zeros_like(n_by)
    np.add.at(n_by, (day_idx, cats), 1)
    np.add.at(sum_by, (day_idx, cats), y)
    rng = np.random.default_rng(seed)
    rates = np.full((reps, len(levels)), np.nan)
    contrasts = np.full_like(rates, np.nan)
    for i in range(reps):
        sampled = []
        while len(sampled) < n:
            start = int(rng.integers(0, n))
            sampled.extend((start + j) % n for j in range(block_length))
        inds = np.asarray(sampled[:n])
        count = n_by[inds].sum(axis=0)
        correct = sum_by[inds].sum(axis=0)
        overall_count = count.sum()
        overall_correct = correct.sum()
        np.divide(correct, count, out=rates[i], where=count > 0)
        other_count = overall_count - count
        other_correct = overall_correct - correct
        other_rate = np.full(len(levels), np.nan)
        np.divide(other_correct, other_count, out=other_rate, where=other_count > 0)
        contrasts[i] = rates[i] - other_rate
    result = {}
    for j, level in enumerate(levels):
        r = rates[:, j]; d = contrasts[:, j]
        def interval(v):
            v = v[np.isfinite(v)]
            return list(map(float, np.quantile(v, [0.025, 0.975]))) if len(v) >= max(30, reps * .8) else None
        result[level] = {'correctness_ci95': interval(r),
                         'difference_vs_other_ci95': interval(d),
                         'valid_bootstrap_reps': int(np.isfinite(d).sum())}
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', required=True)
    ap.add_argument('--outdir', default='results/statistical_judge/lightgbm_regime_stratified')
    ap.add_argument('--date-col', default='date')
    ap.add_argument('--label-col', default='judge_correct')
    ap.add_argument('--ticker-col', default='ticker')
    ap.add_argument('--categorical-regime-cols', default=DEFAULT_CATS)
    ap.add_argument('--train-frac', type=float, default=.60)
    ap.add_argument('--val-frac', type=float, default=.20)
    ap.add_argument('--purge-days', type=int, default=5)
    ap.add_argument('--bootstrap', type=int, default=1000)
    ap.add_argument('--block-length', type=int, default=10)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if not (0 < args.train_frac < 1 and 0 < args.val_frac < 1 and args.train_frac+args.val_frac < 1):
        ap.error('train-frac and val-frac must be positive and sum to < 1')
    if args.bootstrap < 0 or args.block_length < 5:
        ap.error('bootstrap must be >= 0 and block-length >= 5')
    cats = parse_cols(args.categorical_regime_cols)
    if not cats or len(set(cats)) != len(cats):
        ap.error('Pass unique categorical regime columns')
    frame = pd.read_csv(args.input, low_memory=False)
    missing = [c for c in [args.date_col, args.label_col]+cats if c not in frame.columns]
    if missing:
        ap.error(f'Missing required columns: {missing}')
    if args.ticker_col in frame.columns and frame.duplicated([args.date_col,args.ticker_col]).any():
        raise ValueError('Duplicate (date,ticker) pairs')
    # Explicit missing bucket, rather than discarding rows silently.
    for cat in cats:
        frame[cat] = frame[cat].astype('string').str.strip().fillna('__MISSING__').replace('', '__MISSING__')
    eligible, splits = split_eligible(frame,args.date_col,args.label_col,args.train_frac,args.val_frac,args.purge_days)
    expected_dates = [(x, len(s), s['_date'].nunique(), s['_date'].min().date().isoformat(), s['_date'].max().date().isoformat()) for x,s in splits.items()]
    print('SPLITS (should match previous judge run):')
    for name, rows, dates, first, last in expected_dates:
        print(f'  {name:10} n={rows:,} dates={dates:,} {first} .. {last}')
    print(f'  eligible={len(eligible):,} excluded_undefined_labels={len(frame)-len(eligible):,}')
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    records=[]; bootstrap_rows=[]; spread_rows=[]
    for cat_index, cat in enumerate(cats):
        all_levels = sorted(eligible[cat].unique().tolist())
        for split_name, data in splits.items():
            aggregate = group_summary(data, cat, args.label_col).set_index(cat)
            overall_rate = float(data[args.label_col].mean())
            for level in all_levels:
                if level not in aggregate.index:
                    continue
                g = aggregate.loc[level]
                n = int(g['rows']); hits = int(g['correct'])
                other_n = len(data) - n
                other_rate = (float(data[args.label_col].sum()-hits)/other_n) if other_n else None
                records.append({'feature':cat,'regime':level,'split':split_name,
                    'rows':n,'correct':hits,'trading_dates':int(g['trading_dates']),
                    'correctness':float(g['correctness']), 'overall_correctness':overall_rate,
                    'other_correctness':other_rate,
                    'difference_vs_other':float(g['correctness'])-other_rate if other_rate is not None else None})
        test = splits['test']
        if args.bootstrap > 0:
            ci = moving_date_block_ci(test,cat,args.label_col,args.bootstrap,args.block_length,args.seed+cat_index)
            for level, stats in ci.items():
                bootstrap_rows.append({'feature':cat,'regime':level, **stats})
        # This spread is purely descriptive; the extreme categories are selected after inspection.
        summ = group_summary(test,cat,args.label_col)
        if len(summ) > 1:
            low = summ.loc[summ['correctness'].idxmin()]
            high = summ.loc[summ['correctness'].idxmax()]
            spread_rows.append({'feature':cat,'lowest_regime':str(low[cat]),
                                'lowest_rate':float(low['correctness']), 'highest_regime':str(high[cat]),
                                'highest_rate':float(high['correctness']),
                                'max_minus_min':float(high['correctness']-low['correctness'])})
    summary = pd.DataFrame(records)
    ci_frame = pd.DataFrame(bootstrap_rows)
    summary.to_csv(out/'regime_correctness_by_split.csv', index=False)
    ci_frame.to_csv(out/'test_regime_bootstrap_ci.csv', index=False)
    pd.DataFrame(spread_rows).to_csv(out/'test_descriptive_spreads.csv', index=False)
    info={'input':args.input, 'raw_rows':len(frame), 'eligible_rows':len(eligible),
          'excluded_undefined_labels':len(frame)-len(eligible),
          'splits':{name:{'rows':int(len(df)),'dates':int(df['_date'].nunique()),
                'first':str(df['_date'].min().date()),'last':str(df['_date'].max().date()),
                'correctness':float(df[args.label_col].mean())} for name,df in splits.items()},
          'features':cats, 'bootstrap':{'reps':args.bootstrap,'block_length_trading_dates':args.block_length,
          'method':'circular moving-date-block; clustered stocks by date'},
          'note':'Exploratory, no multiple-testing correction; contrasts are category vs all other categories. Validate regime timing separately.'}
    (out/'analysis_metadata.json').write_text(json.dumps(info,indent=2))
    print('\nHELD-OUT TEST CORRECTNESS BY REGIME (difference vs all other categories):')
    t=summary[summary['split']=='test']
    for cat in cats:
        print(f'\n{cat}:')
        sub=t[t.feature==cat].sort_values('regime')
        cis={(r['feature'],r['regime']):r for r in bootstrap_rows}
        for _,r in sub.iterrows():
            v=cis.get((cat,r.regime),{})
            print(f'  {str(r.regime):18} n={int(r.rows):5} dates={int(r.trading_dates):3} '
                  f'hit={r.correctness:.4f} delta_other={r.difference_vs_other:+.4f} '
                  f'CI_delta={v.get("difference_vs_other_ci95")}')
    print(f'\nSaved CSV and JSON results to: {out.resolve()}')
    print('CAUTION: exploratory comparisons; no multiplicity adjustment; verify features were known at forecast time.')

if __name__=='__main__':
    main()
