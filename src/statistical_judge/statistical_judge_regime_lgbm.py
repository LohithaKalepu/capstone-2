#!/usr/bin/env python3
"""Audited LightGBM cross-sectional reliability ablation.

Four judges: constant / score only / regime only / score + regime.
Uses chronological date splits, purged boundary dates, and date-clustered
paired bootstrap on the held-out test period.

Example:
python statistical_judge_regime.py --input audit/joined_labeled.csv \
  --date-col date --label-col judge_correct \
  --score-cols score_lightgbm,prediction_distance,rank_extremity \
  --regime-cols market_return_1d,market_return_5d,market_return_20d,market_volatility_20d,market_breadth \
  --categorical-regime-cols trend_regime,volatility_regime,correlation_regime,drawdown_regime \
  --outdir results/lightgbm_regime

Use --inspect first to print all CSV column names. Column names in the
example are illustrative, not assumed to be present in your data.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def columns_arg(s):
    return [x.strip() for x in (s or '').split(',') if x.strip()]


def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-8, 1 - 1e-8)
    return {'n': int(len(y)), 'positive_rate': float(y.mean()),
            'brier': float(brier_score_loss(y, p)),
            'log_loss': float(log_loss(y, p, labels=[0, 1])),
            'auc': float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None}


def build_model(numeric_cols, categorical_cols, c):
    """Learn numeric imputation/scaling and regime one-hot mapping on TRAIN only."""
    blocks = []
    if numeric_cols:
        blocks.append(('numeric', Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler())
        ]), numeric_cols))
    if categorical_cols:
        blocks.append(('categorical', Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ]), categorical_cols))
    return Pipeline([
        ('preprocess', ColumnTransformer(blocks, remainder='drop')),
        ('model', LogisticRegression(C=c, max_iter=3000,
                                     solver='lbfgs', random_state=42))
    ])


def model_fit_predict(train, val, test, numeric_cols, categorical_cols, label, c):
    if numeric_cols:
        xtr = train[numeric_cols].apply(pd.to_numeric, errors='coerce')
        if xtr.notna().sum().eq(0).any():
            bad = xtr.columns[xtr.notna().sum().eq(0)].tolist()
            raise ValueError(f'Entirely empty numeric training features: {bad}')
    if categorical_cols:
        entirely_missing = [col for col in categorical_cols if train[col].isna().all()]
        if entirely_missing:
            raise ValueError(f'Entirely empty categorical training features: {entirely_missing}')
    pipe = build_model(numeric_cols, categorical_cols, c)
    cols = numeric_cols + categorical_cols
    def prepare(part):
        x = part[cols].copy()
        for col in numeric_cols:
            x[col] = pd.to_numeric(x[col], errors='coerce')
        for col in categorical_cols:
            x[col] = x[col].astype('string').fillna('__MISSING__').astype(str)
        return x
    pipe.fit(prepare(train), train[label].astype(int))
    return pipe.predict_proba(prepare(val))[:, 1], pipe.predict_proba(prepare(test))[:, 1]


def paired_bootstrap(test, label, reps, seed):
    """Resample trading-date clusters, retaining all stocks per date.

    This captures cross-sectional dependence; for overlapping 5-day outcomes,
    consecutive-date block bootstrap is preferable (implemented below).
    """
    rng = np.random.default_rng(seed)
    dates = np.sort(test['_date'].unique())
    by_date = {d: np.flatnonzero(test['_date'].to_numpy() == d) for d in dates}
    n_dates = len(dates)
    if n_dates < 15:
        raise ValueError('Too few test dates for informative bootstrapping')
    block_length = 10  # >= 5-day horizon for overlapping outcome dependence
    arr = test.reset_index(drop=True)
    rows_by_date = [by_date[d] for d in dates]
    yall = arr[label].to_numpy(dtype=int)
    p1all = arr['p_score'].to_numpy()
    p3all = arr['p_combined'].to_numpy()
    differences = {'brier_improvement': [], 'logloss_improvement': [], 'auc_improvement': []}
    for _ in range(reps):
        # Circular moving-block bootstrap at the date level.
        sampled_days = []
        while len(sampled_days) < n_dates:
            s = int(rng.integers(0, n_dates))
            sampled_days.extend((s + j) % n_dates for j in range(block_length))
        idx = np.concatenate([rows_by_date[i] for i in sampled_days[:n_dates]])
        y, a, b = yall[idx], p1all[idx], p3all[idx]
        differences['brier_improvement'].append(brier_score_loss(y, a) - brier_score_loss(y, b))
        differences['logloss_improvement'].append(log_loss(y, a, labels=[0,1]) - log_loss(y, b, labels=[0,1]))
        if len(np.unique(y)) == 2:
            differences['auc_improvement'].append(roc_auc_score(y, b) - roc_auc_score(y, a))
    return {k: {'ci95': [float(q) for q in np.quantile(v, [.025, .975])],
                'fraction_positive': float(np.mean(np.array(v) > 0))}
            for k, v in differences.items() if v}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', required=True)
    parser.add_argument('--outdir', default='results/statistical_judge/lightgbm_regime')
    parser.add_argument('--inspect', action='store_true', help='Print columns and exit')
    parser.add_argument('--date-col', default='date')
    parser.add_argument('--label-col', default='judge_correct')
    parser.add_argument('--ticker-col', default='ticker')
    parser.add_argument('--score-cols', default='', help='Comma-separated forecast-derived columns known at prediction time')
    parser.add_argument('--regime-cols', default='', help='Comma-separated NUMERIC regime/context columns known at prediction time')
    parser.add_argument('--categorical-regime-cols', default='', help='Comma-separated categorical regime columns (one-hot encoded)')
    parser.add_argument('--train-frac', type=float, default=.60)
    parser.add_argument('--val-frac', type=float, default=.20)
    parser.add_argument('--purge-days', type=int, default=5, help='Trading dates removed AFTER earlier split at each boundary')
    parser.add_argument('--C', type=float, default=0.1)
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    frame = pd.read_csv(args.input, low_memory=False)
    if args.inspect:
        print('\n'.join(map(str, frame.columns)))
        print(f'rows={len(frame):,}')
        return
    scores, regime = columns_arg(args.score_cols), columns_arg(args.regime_cols)
    categorical_regime = columns_arg(args.categorical_regime_cols)
    if not scores or not (regime or categorical_regime):
        parser.error('Pass BOTH --score-cols and --regime-cols (use --inspect to list columns)')
    feature_lists = [scores, regime, categorical_regime]
    all_features = sum(feature_lists, [])
    if len(all_features) != len(set(all_features)):
        parser.error('Score, numeric regime, and categorical regime feature lists must be disjoint with no duplicates')
    prohibited = {'future_5d', 'target_end_date', 'judge_correct', 'judge_correctness',
                  'predicted_median_tie', 'realized_median_tie'}
    if prohibited.intersection(all_features) or args.label_col in all_features:
        parser.error('Target / outcome / tie metadata cannot be used as features')
    needed = [args.date_col, args.label_col] + all_features
    absent = [c for c in needed if c not in frame.columns]
    if absent:
        parser.error(f'Missing columns: {absent}')
    if args.ticker_col in frame and frame.duplicated([args.date_col, args.ticker_col]).any():
        raise ValueError('Duplicate (date, ticker) keys in joined dataset')
    frame['_date'] = pd.to_datetime(frame[args.date_col], errors='raise').dt.normalize()
    # Preserve the audit's undefined median ties. Do NOT coerce missing labels to zero.
    label_numeric = pd.to_numeric(frame[args.label_col], errors='coerce')
    eligible = frame.loc[label_numeric.isin([0,1])].copy()
    eligible[args.label_col] = label_numeric.loc[eligible.index].astype(int)
    eligible = eligible.sort_values(['_date'] + ([args.ticker_col] if args.ticker_col in frame else []))
    eligible = eligible.reset_index(drop=True)
    days = np.sort(eligible['_date'].unique())
    n = len(days)
    if not (0 < args.train_frac < 1 and 0 < args.val_frac < 1 and args.train_frac + args.val_frac < 1):
        parser.error('Fractions must be positive and sum to less than 1')
    a, b = int(n * args.train_frac), int(n * (args.train_frac + args.val_frac))
    purge = args.purge_days
    # Purge the last horizon dates of train / validation to avoid labels extending into the next split.
    if min(a-purge, b-a-purge, n-b) < 10:
        raise ValueError('Split too short after purging; revise fractions/purge')
    train_days = days[:a-purge]
    val_days = days[a:b-purge]
    test_days = days[b:]
    train = eligible[eligible['_date'].isin(train_days)].copy()
    val = eligible[eligible['_date'].isin(val_days)].copy()
    test = eligible[eligible['_date'].isin(test_days)].copy().reset_index(drop=True)
    if train[args.label_col].nunique() != 2:
        raise ValueError('Training labels must include both 0 and 1')
    for data in [train, val, test]:
        if not len(data):
            raise ValueError('Empty partition')
    # Freeze models fitted on TRAIN; validation reported separately, never used for model selection here.
    result = {'rows_raw': len(frame), 'rows_labeled': len(eligible),
              'rows_excluded_undefined_labels': len(frame)-len(eligible),
              'features': {'score': scores, 'numeric_regime': regime, 'categorical_regime': categorical_regime},
              'split': {name: {'rows': len(part), 'dates': int(part['_date'].nunique()),
                               'first': str(part['_date'].min().date()), 'last': str(part['_date'].max().date())}
                        for name, part in [('train',train),('validation',val),('test',test)]},
              'purge_days': purge, 'models': {}}
    base_rate = float(train[args.label_col].mean())
    val_out = val[[args.date_col] + ([args.ticker_col] if args.ticker_col in val else []) + [args.label_col]].copy()
    test_out = test[[args.date_col] + ([args.ticker_col] if args.ticker_col in test else []) + [args.label_col, '_date']].copy()
    for name, numeric_cols, categorical_cols, key in [
            ('constant', [], [], 'p_constant'),
            ('score', scores, [], 'p_score'),
            ('regime', regime, categorical_regime, 'p_regime'),
            ('combined', scores + regime, categorical_regime, 'p_combined')]:
        if numeric_cols or categorical_cols:
            val_pred, test_pred = model_fit_predict(
                train, val, test, numeric_cols, categorical_cols, args.label_col, args.C)
        else:
            val_pred = np.full(len(val), base_rate)
            test_pred = np.full(len(test), base_rate)
        val_out[key] = val_pred
        test_out[key] = test_pred
        result['models'][name] = {'validation': metrics(val[args.label_col], val_pred),
                                  'test': metrics(test[args.label_col], test_pred)}
    result['test_improvement_combined_vs_score'] = {
        'brier': result['models']['score']['test']['brier'] - result['models']['combined']['test']['brier'],
        'log_loss': result['models']['score']['test']['log_loss'] - result['models']['combined']['test']['log_loss'],
        'auc': (result['models']['combined']['test']['auc'] - result['models']['score']['test']['auc'])
        if result['models']['score']['test']['auc'] is not None and result['models']['combined']['test']['auc'] is not None else None}
    result['bootstrap'] = paired_bootstrap(test_out, args.label_col, args.bootstrap, args.seed)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    val_out.to_csv(out/'validation_predictions.csv', index=False)
    test_out.drop(columns=['_date']).to_csv(out/'test_predictions.csv', index=False)
    (out/'comparison.json').write_text(json.dumps(result, indent=2))
    print('SPLITS:', json.dumps(result['split'], indent=2))
    print('\nHELD-OUT TEST METRICS (lower Brier/logloss is better):')
    for name, v in result['models'].items():
        m = v['test']
        print(f'{name:10s} Brier={m["brier"]:.6f} LogLoss={m["log_loss"]:.6f} AUC={m["auc"] if m["auc"] is not None else "NA"}')
    print('\nCOMBINED - SCORE improvement (positive = combined better):')
    print(json.dumps(result['test_improvement_combined_vs_score'], indent=2))
    print('Date-block bootstrap 95% CIs:', json.dumps(result['bootstrap'], indent=2))
    print(f'Files written to {out.resolve()}')


if __name__ == '__main__':
    main()
