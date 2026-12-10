#!/usr/bin/env python3
"""Audited LightGBM reliability experiment: logistic versus XGBoost judges.

Four feature sets (constant, score, regime, combined), fixed date splits,
train-only preprocessing, 5-trading-day purge, and paired moving-date-block CIs.
No calibration/tuning on test. Requires pandas, numpy, scikit-learn, xgboost.

Example: see --help. IMPORTANT: confirm feature availability at forecast timestamp.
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


def csv_cols(s):
    return [v.strip() for v in (s or '').split(',') if v.strip()]


def score_metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-8, 1 - 1e-8)
    return dict(n=int(len(y)), prevalence=float(np.mean(y)),
                brier=float(brier_score_loss(y, p)),
                log_loss=float(log_loss(y, p, labels=[0, 1])),
                auc=float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None)


def processor(numeric, categorical):
    parts = []
    if numeric:
        parts.append(('numeric', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())]), numeric))
    if categorical:
        parts.append(('category', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), categorical))
    return ColumnTransformer(parts, remainder='drop', sparse_threshold=0)


def make_estimator(kind, seed, c, xgb_depth, xgb_estimators, xgb_learning_rate):
    if kind == 'logistic':
        return LogisticRegression(C=c, max_iter=3000, solver='lbfgs', random_state=seed)
    if kind == 'xgboost':
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise SystemExit('Install XGBoost: python -m pip install xgboost') from exc
        return XGBClassifier(
            n_estimators=xgb_estimators,
            max_depth=xgb_depth,
            learning_rate=xgb_learning_rate,
            subsample=0.8, colsample_bytree=0.8,
            min_child_weight=15, reg_lambda=10.0, reg_alpha=1.0,
            objective='binary:logistic', eval_metric='logloss',
            tree_method='hist', n_jobs=4, random_state=seed)
    raise ValueError(kind)


def train_predict(kind, train, val, test, numeric, categorical, label, args):
    for col in numeric:
        if pd.to_numeric(train[col], errors='coerce').notna().sum() == 0:
            raise ValueError(f'Numeric feature has no usable training data: {col}')
    for col in categorical:
        if train[col].isna().all():
            raise ValueError(f'Categorical feature has no usable training data: {col}')
    cols = numeric + categorical
    def features(rows):
        x = rows[cols].copy()
        for col in numeric:
            x[col] = pd.to_numeric(x[col], errors='coerce')
            x[col] = x[col].replace([np.inf, -np.inf], np.nan)
        for col in categorical:
            x[col] = x[col].astype('string').fillna('__MISSING__').astype(str)
        return x
    pipe = Pipeline([
        ('preprocessing', processor(numeric, categorical)),
        ('estimator', make_estimator(kind, args.seed, args.C, args.xgb_depth,
                                     args.xgb_estimators, args.xgb_learning_rate))])
    pipe.fit(features(train), train[label].astype(int))
    return (pipe.predict_proba(features(val))[:, 1],
            pipe.predict_proba(features(test))[:, 1])


def paired_improvement(y, old, new):
    old_metric, new_metric = score_metrics(y, old), score_metrics(y, new)
    return dict(brier=old_metric['brier'] - new_metric['brier'],
                log_loss=old_metric['log_loss'] - new_metric['log_loss'],
                auc=(new_metric['auc'] - old_metric['auc'])
                if new_metric['auc'] is not None and old_metric['auc'] is not None else None)


def paired_date_block_bootstrap(test, label, pairs, reps, seed, block_length):
    """Bootstrap contiguous trading-date blocks; all stocks for a date move together."""
    rng = np.random.default_rng(seed)
    ordered_days = np.sort(test['_date'].unique())
    n_days = len(ordered_days)
    if n_days < 15:
        raise ValueError('Too few test dates to bootstrap')
    if block_length < 5:
        raise ValueError('Block length must be >= 5 for overlapping five-day labels')
    lookup = test['_date'].to_numpy()
    by_date = [np.flatnonzero(lookup == d) for d in ordered_days]
    y_all = test[label].to_numpy(dtype=int)
    preds = {col: test[col].to_numpy(dtype=float) for pair in pairs.values() for col in pair}
    distributions = {name: {'brier': [], 'log_loss': [], 'auc': []} for name in pairs}
    for _ in range(reps):
        sampled_days = []
        while len(sampled_days) < n_days:
            start = int(rng.integers(0, n_days))
            sampled_days.extend((start + j) % n_days for j in range(block_length))
        idx = np.concatenate([by_date[j] for j in sampled_days[:n_days]])
        y = y_all[idx]
        for name, (baseline, candidate) in pairs.items():
            d = paired_improvement(y, preds[baseline][idx], preds[candidate][idx])
            for key, val in d.items():
                if val is not None:
                    distributions[name][key].append(val)
    return {name: {metric: {'ci95': list(map(float, np.quantile(values, [0.025, 0.975]))),
                            'fraction_positive': float(np.mean(np.asarray(values) > 0))}
                   for metric, values in metrics.items() if values}
            for name, metrics in distributions.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input', required=True)
    p.add_argument('--outdir', default='results/statistical_judge/lightgbm_regime_xgb')
    p.add_argument('--inspect', action='store_true')
    p.add_argument('--date-col', default='date')
    p.add_argument('--label-col', default='judge_correct')
    p.add_argument('--ticker-col', default='ticker')
    p.add_argument('--score-cols', default='')
    p.add_argument('--regime-cols', default='')
    p.add_argument('--categorical-regime-cols', default='')
    p.add_argument('--train-frac', type=float, default=0.60)
    p.add_argument('--val-frac', type=float, default=0.20)
    p.add_argument('--purge-days', type=int, default=5,
                   help='Purge final N trading dates of train and validation')
    p.add_argument('--C', type=float, default=0.1)
    p.add_argument('--xgb-depth', type=int, default=2)
    p.add_argument('--xgb-estimators', type=int, default=150)
    p.add_argument('--xgb-learning-rate', type=float, default=0.03)
    p.add_argument('--bootstrap', type=int, default=1000)
    p.add_argument('--block-length', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    frame = pd.read_csv(args.input, low_memory=False)
    if args.inspect:
        print('\n'.join(frame.columns))
        print(f'rows={len(frame):,}')
        return
    scores = csv_cols(args.score_cols)
    numeric_regime = csv_cols(args.regime_cols)
    categorical_regime = csv_cols(args.categorical_regime_cols)
    all_features = scores + numeric_regime + categorical_regime
    if not scores or not (numeric_regime or categorical_regime):
        p.error('Provide score features and at least one regime feature')
    if len(all_features) != len(set(all_features)):
        p.error('Feature lists overlap')
    prohibited = {'future_5d', 'target_end_date', 'judge_correct', 'judge_correctness',
                  'predicted_median_tie', 'realized_median_tie', 'fold_id', 'train_end'}
    if args.label_col in all_features or set(all_features) & prohibited:
        p.error('Outcome or audit metadata included in predictor columns')
    missing = [c for c in [args.date_col, args.label_col] + all_features if c not in frame]
    if missing:
        p.error(f'Missing columns: {missing}')
    if args.ticker_col in frame and frame.duplicated([args.date_col, args.ticker_col]).any():
        raise ValueError('Duplicate (date, ticker) rows')
    frame['_date'] = pd.to_datetime(frame[args.date_col]).dt.normalize()
    labels = pd.to_numeric(frame[args.label_col], errors='coerce')
    eligible = frame.loc[labels.isin([0, 1])].copy()
    eligible[args.label_col] = labels.loc[eligible.index].astype(int)
    eligible = eligible.sort_values(['_date'] + ([args.ticker_col] if args.ticker_col in frame else [])).reset_index(drop=True)
    days = np.sort(eligible['_date'].unique())
    n = len(days)
    if not (0 < args.train_frac < 1 and 0 < args.val_frac < 1 and args.train_frac + args.val_frac < 1):
        p.error('Bad split fractions')
    a = int(n * args.train_frac)
    b = int(n * (args.train_frac + args.val_frac))
    purge = args.purge_days
    if purge < 5:
        p.error('Use >=5 trading-date purge for the five-day forecast horizon')
    if min(a-purge, b-a-purge, n-b) < 10:
        p.error('Too few dates after purge')
    partitions = [days[:a-purge], days[a:b-purge], days[b:]]
    train, val, test = [eligible[eligible['_date'].isin(dates)].copy().reset_index(drop=True)
                        for dates in partitions]
    if train[args.label_col].nunique() != 2:
        raise ValueError('Training set must have both target classes')

    result = {
        'input': str(args.input), 'rows_raw': len(frame), 'rows_labeled': len(eligible),
        'excluded_undefined_labels': len(frame) - len(eligible),
        'features': dict(score=scores, numeric_regime=numeric_regime,
                         categorical_regime=categorical_regime),
        'split': {name: dict(rows=len(part), dates=int(part['_date'].nunique()),
                             first=str(part['_date'].min().date()), last=str(part['_date'].max().date()))
                  for name, part in [('train', train), ('validation', val), ('test', test)]},
        'purge_days': purge, 'hyperparameters': dict(C=args.C, xgb_depth=args.xgb_depth,
             xgb_estimators=args.xgb_estimators, xgb_learning_rate=args.xgb_learning_rate),
        'models': {}, 'improvements': {}, 'bootstrap': {}}
    base_rate = float(train[args.label_col].mean())
    metadata_cols = [args.date_col] + ([args.ticker_col] if args.ticker_col in frame else []) + [args.label_col]
    val_out = val[metadata_cols].copy()
    test_out = test[metadata_cols + ['_date']].copy()
    for name, numeric, categorical in [
            ('constant', [], []),
            ('score', scores, []),
            ('regime', numeric_regime, categorical_regime),
            ('combined', scores + numeric_regime, categorical_regime)]:
        models = ['constant'] if name == 'constant' else ['logistic', 'xgboost']
        for kind in models:
            key = f'{kind}_{name}'
            col = 'p_' + key
            if kind == 'constant':
                val_pred = np.full(len(val), base_rate)
                test_pred = np.full(len(test), base_rate)
            else:
                val_pred, test_pred = train_predict(kind, train, val, test,
                                                     numeric, categorical, args.label_col, args)
            val_out[col] = val_pred
            test_out[col] = test_pred
            result['models'][key] = {
                'validation': score_metrics(val[args.label_col], val_pred),
                'test': score_metrics(test[args.label_col], test_pred)}

    pairs = {}
    for kind in ['logistic', 'xgboost']:
        pairs[f'{kind}: combined vs score'] = (f'p_{kind}_score', f'p_{kind}_combined')
        pairs[f'{kind}: score vs constant'] = ('p_constant_constant', f'p_{kind}_score')
        pairs[f'{kind}: combined vs constant'] = ('p_constant_constant', f'p_{kind}_combined')
    for name, (old, new) in pairs.items():
        result['improvements'][name] = paired_improvement(test[args.label_col], test_out[old], test_out[new])
    if args.bootstrap > 0:
        result['bootstrap'] = paired_date_block_bootstrap(
            test_out, args.label_col, pairs, args.bootstrap, args.seed, args.block_length)

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    val_out.to_csv(out / 'validation_predictions.csv', index=False)
    test_out.drop(columns=['_date']).to_csv(out / 'test_predictions.csv', index=False)
    (out / 'comparison.json').write_text(json.dumps(result, indent=2))
    print('SPLITS:', json.dumps(result['split'], indent=2))
    print('\nHELD-OUT TEST RESULTS (lower Brier and log-loss is better):')
    for name, record in result['models'].items():
        m = record['test']
        print(f'{name:20} Brier={m["brier"]:.6f} LogLoss={m["log_loss"]:.6f} AUC={m["auc"]:.5f}')
    print('\nPAIRED IMPROVEMENTS (+ means second model is better):')
    for name, values in result['improvements'].items():
        print(name, json.dumps(values))
        if args.bootstrap > 0:
            print('  Date-block 95% CIs:', json.dumps(result['bootstrap'][name]))
    print(f'\nFiles saved in: {out.resolve()}')


if __name__ == '__main__':
    main()
