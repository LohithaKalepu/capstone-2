"""Evaluate saved Y10 judge probabilities without any API calls.

Run from the LLMJudge folder (beside evaluate.py, config.py and lightgbm_oos_predictions.csv), e.g. in Command Prompt:
    python evaluate_y10_full.py --model claude_sonnet --test-id short_judge_v4_chosen
If the Y9 H1 calibration predictions live in a different results file:
    python evaluate_y10_full.py --model claude_sonnet --test-id short_judge_v4_chosen --cal-id short_judge_v4
Head-to-head with the statistical judge on the same rows (column names depend on that file):
    python evaluate_y10_full.py --model claude_sonnet --test-id short_judge_v4_chosen ^
        --stat-file stat_judge_final_predictions.csv --stat-prob-col <raw prob column> --stat-iso-col <isotonic prob column>

Frozen protocol: calibration is fit ONLY on Y9 H1; the base rate is the Y9 H1 hit rate; nothing is fit or selected on Y10.
Primary metric: raw Brier improvement over the base rate.

What changed from the earlier version (everything else is unchanged):
  1. --block-days (default 5): the bootstrap resamples blocks of consecutive dates, not single dates, because
     5-day labels on neighbouring dates overlap. Resampling single dates (--block-days 1) gives intervals that are too narrow.
  2. Intervals for BOTH raw and isotonic Brier improvement and AUC (all computed on the same resamples).
  3. target_end_date is carried into the scored CSV (the handoff says to merge on ticker, date, target_end_date).
  4. Optional --stat-file: scores the statistical judge on the SAME rows and gives a paired interval for LLM minus stat.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from evaluate import load_labeled, metric_row

HERE = Path(__file__).resolve().parent


# Standardize stock and date keys before matching prediction files.
def norm_keys(df):
    df = df.copy()
    df['ticker'] = df['ticker'].astype(str).str.strip()
    df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
    if 'target_end_date' in df.columns:
        df['target_end_date'] = pd.to_datetime(df['target_end_date']).dt.strftime('%Y-%m-%d')
    return df


# Resample entire trading dates in blocks to preserve overlapping forecast dependence.
def resample_indices(idx_by_date, block_days, n_boot, seed):
    """Return n_boot arrays of row indices. Whole dates are kept together; consecutive dates are kept in blocks."""
    rng = np.random.default_rng(seed)
    n_dates = len(idx_by_date)
    L = max(1, min(block_days, n_dates))
    out = []
    for _ in range(n_boot):
        if L == 1:
            seq = rng.integers(0, n_dates, size=n_dates)
        else:
            starts = rng.integers(0, n_dates - L + 1, size=int(np.ceil(n_dates / L)))
            seq = np.concatenate([np.arange(s, s + L) for s in starts])[:n_dates]
        out.append(np.concatenate([idx_by_date[i] for i in seq]))
    return out


# Use bootstrap percentiles for a 95% confidence interval.
def ci(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return tuple(np.percentile(values, [2.5, 97.5])) if values else (np.nan, np.nan)


# Read the evaluation options without making new LLM requests.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='claude_sonnet')
    ap.add_argument('--test-id', default='short_judge_v4_chosen', help='suffix after results_ in filename, without .csv')
    ap.add_argument('--cal-id', default=None, help='Y9 H1 source result identifier; defaults to test-id')
    ap.add_argument('--bootstrap', type=int, default=1000, help='bootstrap replicates (0 = skip intervals)')
    ap.add_argument('--block-days', type=int, default=5, help='consecutive trading dates resampled together (1 = single dates)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--stat-file', default=None, help='statistical judge CSV for a same-row head-to-head')
    ap.add_argument('--stat-prob-col', default=None, help='column with the stat judge RAW probability')
    ap.add_argument('--stat-iso-col', default=None, help='column with the stat judge isotonic probability (optional)')
    args = ap.parse_args()

    # Locate saved LLM predictions for calibration and 2025 evaluation.
    result_dir = HERE / 'models' / args.model / 'results'
    test_path = result_dir / f'results_{args.test_id}.csv'
    cal_path = result_dir / f'results_{args.cal_id or args.test_id}.csv'
    for path in (test_path, cal_path):
        if not path.exists():
            raise SystemExit(f'Missing {path}. Check --test-id/--cal-id and model directory.')
    # Join saved probabilities with correctness labels and separate the periods.
    test_all = load_labeled(test_path)
    cal_all = load_labeled(cal_path)
    cal = cal_all.loc[cal_all.period.eq('Y9_H1')].sort_values(['date', 'ticker']).copy()
    test = test_all.loc[test_all.period.eq('Y10')].sort_values(['date', 'ticker']).copy()
    # Stop if calibration lacks enough rows or either correctness class.
    if len(cal) < 50 or cal.y.nunique() != 2:
        raise SystemExit(f'Need >=50 Y9 H1 calibration predictions of both classes; found {len(cal)}.')
    if test.empty:
        raise SystemExit('No Y10 rows. Check results file, date ranges in config.py, and --test-id.')

    # carry target_end_date (merge key in the group handoff) from the outcomes file when it has one
    truth = norm_keys(pd.read_csv(HERE / 'lightgbm_oos_predictions.csv', dtype={'ticker': str}))
    if 'target_end_date' in truth.columns:
        test = test.merge(truth[['ticker', 'date', 'target_end_date']], on=['ticker', 'date'], how='left')

    # Fit isotonic calibration on 2024 H1 only; keep the mapping fixed for 2025.
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
    iso.fit(cal.reliability_prob.to_numpy(), cal.y.to_numpy())
    rate = float(cal.y.mean())
    test['llm_raw'] = test.reliability_prob.astype(float)
    test['llm_iso'] = iso.predict(test.llm_raw.to_numpy())
    test['base_rate'] = rate
    cols = {'LLM RAW': 'llm_raw', 'LLM ISOTONIC (Y9 H1)': 'llm_iso', 'BASE RATE (Y9 H1)': 'base_rate'}

    # ---- optional: statistical judge on the same rows ----
    stat_note = None
    if args.stat_file:
        if not args.stat_prob_col:
            raise SystemExit('--stat-file needs --stat-prob-col (the stat judge raw probability column).')
        # Align the statistical judge to exactly the same stock-date observations.
        st = norm_keys(pd.read_csv(HERE / args.stat_file, dtype={'ticker': str}))
        need = ['ticker', 'date', args.stat_prob_col] + ([args.stat_iso_col] if args.stat_iso_col else [])
        miss = [c for c in need if c not in st.columns]
        if miss:
            raise SystemExit(f'{args.stat_file} is missing columns {miss}. Columns found: {list(st.columns)}')
        keys = ['ticker', 'date']
        if 'target_end_date' in st.columns and 'target_end_date' in test.columns:
            keys.append('target_end_date')
        st = st[keys + [c for c in need if c not in keys]].rename(
            columns={args.stat_prob_col: 'stat_raw', **({args.stat_iso_col: 'stat_iso'} if args.stat_iso_col else {})})
        if st.duplicated(keys).any():
            raise SystemExit(f'Duplicate {keys} in {args.stat_file}.')
        n_llm = len(test)
        test = test.merge(st, on=keys, how='inner').sort_values(['date', 'ticker']).reset_index(drop=True)
        for c in ['stat_raw', 'stat_iso']:
            if c in test and not test[c].between(0, 1).all():
                raise SystemExit(f'{c} has values outside 0..1; check the column you passed.')
        stat_note = f'Stat-judge head-to-head on {len(test)} common rows (LLM Y10 rows: {n_llm}; merged on {keys}).'
        if test.empty:
            raise SystemExit('No rows in common with the stat judge file. Check key columns/formats.')
        cols['STAT RAW'] = 'stat_raw'
        if args.stat_iso_col:
            cols['STAT ISOTONIC'] = 'stat_iso'
    else:
        test = test.reset_index(drop=True)

    # Compute accuracy, calibration, and ranking metrics for every available judge.
    metrics = pd.DataFrame({name: metric_row(test.y, test[col]) for name, col in cols.items()}).T
    metrics = metrics[['brier', 'ece', 'roc_auc', 'log_loss', 'acc@0.5']]
    b = metrics['brier']
    report = [
        'FROZEN Y10 EVALUATION (no API calls)',
        f'Model: {args.model} | Y10 file: {test_path.name} | Y9 H1 file: {cal_path.name}',
        f'Y9 H1 rows: {len(cal)}, base rate: {rate:.4f}',
        f'Y10 rows: {len(test)}, distinct dates: {test.date.nunique()}, observed hit rate: {test.y.mean():.4f} (diagnostic only)',
        f'Y10 date range: {test.date.min()} to {test.date.max()}',
        f'Y10 probability range: {test.llm_raw.min():.4f} to {test.llm_raw.max():.4f}, distinct: {test.llm_raw.nunique()}',
    ]
    if stat_note:
        report.append(stat_note)
    report += ['Metrics (lower Brier/ECE/log loss is better, higher AUC is better):', metrics.round(5).to_string(),
               f'Brier improvement over base rate, raw LLM (positive is better): {b["BASE RATE (Y9 H1)"] - b["LLM RAW"]:.6f}',
               f'Brier improvement over base rate, isotonic LLM: {b["BASE RATE (Y9 H1)"] - b["LLM ISOTONIC (Y9 H1)"]:.6f}']
    if stat_note:
        report.append(f'Brier improvement of LLM raw over STAT raw (positive = LLM better): {b["STAT RAW"] - b["LLM RAW"]:.6f}')

    # Build paired confidence intervals from the same resampled dates.
    if args.bootstrap > 0:
        # Keep all forecasts on a date together within each bootstrap sample.
        dates = test.date.to_numpy()
        uniq = np.unique(dates)
        idx_by_date = [np.flatnonzero(dates == d) for d in uniq]
        resamples = resample_indices(idx_by_date, args.block_days, args.bootstrap, args.seed)  # shared => paired
        y = test.y.to_numpy()
        P = {k: test[v].to_numpy() for k, v in cols.items()}

        # Measure Brier-score improvements relative to a selected comparator.
        def gain(a, b_):   # Brier(b_) - Brier(a): positive means a is better
            return lambda ix: float(np.mean((P[b_][ix] - y[ix]) ** 2 - (P[a][ix] - y[ix]) ** 2))

        # Skip AUC when a bootstrap sample contains only one correctness class.
        def auc(a):
            return lambda ix: float(roc_auc_score(y[ix], P[a][ix])) if np.unique(y[ix]).size == 2 else None

        def line(label, fn, fmt='{:.6f}'):
            lo, hi = ci(fn(ix) for ix in resamples)
            return f'{label}: [{fmt.format(lo)}, {fmt.format(hi)}]'

        tag = f'{args.bootstrap} resamples, blocks of {args.block_days} consecutive dates'
        report.append(f'95% bootstrap intervals ({tag}):')
        report.append('  ' + line('Raw LLM Brier improvement over base rate', gain('LLM RAW', 'BASE RATE (Y9 H1)')))
        report.append('  ' + line('Isotonic LLM Brier improvement over base rate', gain('LLM ISOTONIC (Y9 H1)', 'BASE RATE (Y9 H1)')))
        report.append('  ' + line('Raw LLM ROC-AUC', auc('LLM RAW'), '{:.4f}'))
        report.append('  ' + line('Isotonic LLM ROC-AUC', auc('LLM ISOTONIC (Y9 H1)'), '{:.4f}'))
        if stat_note:
            report.append('  ' + line('LLM raw minus STAT raw, Brier improvement (paired)', gain('LLM RAW', 'STAT RAW')))
            if 'STAT ISOTONIC' in cols:
                report.append('  ' + line('LLM isotonic minus STAT isotonic, Brier improvement (paired)',
                                          gain('LLM ISOTONIC (Y9 H1)', 'STAT ISOTONIC')))
        report.append('An interval that includes 0 (Brier) or 0.50 (AUC) means no clear advantage.')
        report.append('Intervals reflect resampling of date blocks in this cohort; not selection bias or market regime shift.')
    report.append('Calibration was fit only on Y9 H1. No Y10 labels were used to fit models or choose the baseline.')
    text = '\n'.join(report) + '\n'

    # Write the readable report, metrics table, and per-forecast scored CSV.
    report_path = result_dir / f'evaluation_Y10_{args.test_id}.txt'
    table_path = result_dir / f'evaluation_Y10_{args.test_id}_metrics.csv'
    rows_path = result_dir / f'evaluation_Y10_{args.test_id}_scored.csv'
    report_path.write_text(text, encoding='utf-8')
    metrics.to_csv(table_path, index_label='judge')
    keep = ['ticker', 'date'] + (['target_end_date'] if 'target_end_date' in test else []) + \
           ['y', 'llm_raw', 'llm_iso', 'base_rate'] + [c for c in ('stat_raw', 'stat_iso') if c in test]
    test[keep].to_csv(rows_path, index=False)
    print(text)
    print(f'Saved: {report_path}\nSaved: {table_path}\nSaved: {rows_path}')


# Run the evaluation only when this file is executed as a script.
if __name__ == '__main__':
    main()
