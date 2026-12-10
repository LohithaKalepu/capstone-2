"""Phase 2 context-aware reliability router: offline, exploratory evaluation.

Rules are hypotheses, NOT validated findings. The LLM score is used only AFTER
an escalation decision, for offline counterfactual evaluation.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REGIMES = ['trend_regime','volatility_regime','correlation_regime','drawdown_regime']
NUMERIC = ['market_return_1d','market_return_5d','market_return_20d',
           'market_volatility_20d','market_breadth','stock_return_1d',
           'stock_return_5d','stock_return_20d','stock_volatility_20d',
           'score_lightgbm','prediction_distance','rank_extremity']
REQUIRED = ['ticker','date','target_end_date','y','p_stat','p_llm'] + REGIMES + NUMERIC


def validate(df):
    absent = [c for c in REQUIRED if c not in df]
    if absent:
        raise ValueError(f'Missing columns: {absent}')
    df = df.copy()
    for col in ['date','target_end_date']:
        df[col] = pd.to_datetime(df[col], errors='raise')
    if df.duplicated(['ticker','date','target_end_date']).any():
        raise ValueError('Duplicate observation keys')
    if df[REQUIRED].isna().any().any():
        raise ValueError('Missing required values')
    if not df.y.isin([0,1]).all():
        raise ValueError('Correctness y must be 0 or 1')
    if not df.p_stat.between(0,1).all() or not df.p_llm.between(0,1).all():
        raise ValueError('Probabilities must lie in [0,1]')
    if not (df.target_end_date > df.date).all():
        raise ValueError('Invalid target_end_date')
    return df.sort_values(['date','ticker','target_end_date']).reset_index(drop=True)


def candidate_rules(df):
    """Pre-call boolean conditions. Exact labels are checked, never inferred."""
    t = df.trend_regime.astype(str).str.lower()
    v = df.volatility_regime.astype(str).str.lower()
    c = df.correlation_regime.astype(str).str.lower()
    d = df.drawdown_regime.astype(str).str.lower()
    return {
        'bear': (t == 'bear').to_numpy(),
        'high_volatility': (v == 'high').to_numpy(),
        'drawdown_stress': (d == 'stress').to_numpy(),
        'high_correlation': (c == 'high').to_numpy(),
        'bear_and_high_volatility': ((t == 'bear') & (v == 'high')).to_numpy(),
        'bear_or_stress': ((t == 'bear') | (d == 'stress')).to_numpy(),
        'high_vol_or_stress': ((v == 'high') | (d == 'stress')).to_numpy(),
    }


def metrics(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1-1e-12)
    y = np.asarray(y, dtype=float)
    return {'brier': float(np.mean((y-p)**2)),
            'log_loss': float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))),
            'auc': float(roc_auc_score(y,p)) if len(np.unique(y)) == 2 else np.nan}


def date_bootstrap(df, p, reference, reps, seed):
    """Paired bootstrap resamples whole prediction dates, retaining all stocks per day."""
    rng = np.random.default_rng(seed)
    y = df.y.to_numpy(dtype=float)
    delta = (y-np.asarray(p))**2 - (y-np.asarray(reference))**2
    day_ids = pd.factorize(df.date)[0]
    n_days = day_ids.max()+1
    day_sum = np.bincount(day_ids, weights=delta, minlength=n_days)
    day_count = np.bincount(day_ids, minlength=n_days)
    draws = np.empty(reps)
    for i in range(reps):
        sample = rng.integers(0,n_days,size=n_days)
        draws[i] = day_sum[sample].sum()/day_count[sample].sum()
    return [float(x) for x in np.quantile(draws,[0.025,0.975])]


def main():
    ap = argparse.ArgumentParser(description='Exploratory Phase 2 context-aware routing')
    ap.add_argument('--input', required=True, type=Path)
    ap.add_argument('--output', default='results/hierarchical_router/original/context_rules', type=Path)
    ap.add_argument('--bootstrap-reps', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--allow-exploratory-2025', action='store_true')
    args = ap.parse_args()
    df = validate(pd.read_csv(args.input))
    if not args.allow_exploratory_2025:
        ap.error('These rules are exploratory; pass --allow-exploratory-2025 to acknowledge inspected data')
    if args.bootstrap_reps < 100:
        ap.error('Use at least 100 bootstrap repetitions')
    args.output.mkdir(parents=True,exist_ok=True)
    y = df.y.to_numpy()
    stat = df.p_stat.to_numpy()
    llm = df.p_llm.to_numpy()
    rules = candidate_rules(df)
    policies = {'stat_only': np.zeros(len(df),dtype=bool),
                'llm_only': np.ones(len(df),dtype=bool), **rules}
    # Random and uncertainty controls are included only for matched-cost context.
    rng = np.random.default_rng(args.seed)
    random_rank = rng.random(len(df))
    uncertainty = -np.abs(stat-0.5)
    for budget in [0.1,0.2,0.3]:
        k = int(np.floor(budget*len(df)))
        for label,score in [('random',random_rank),('uncertainty',uncertainty)]:
            mask = np.zeros(len(df),dtype=bool)
            mask[np.argsort(-score,kind='stable')[:k]] = True
            policies[f'{label}_{budget:g}'] = mask
    rows, predictions = [], []
    for name, mask in policies.items():
        p = np.where(mask,llm,stat)
        result = {'policy':name, 'n':len(df), 'dates':df.date.nunique(),
                  'escalation_rate':float(mask.mean()), 'llm_calls':int(mask.sum()),
                  **metrics(y,p), 'delta_brier_vs_stat':float(np.mean((y-p)**2-(y-stat)**2))}
        result['delta_brier_ci_low'],result['delta_brier_ci_high'] = date_bootstrap(
            df,p,stat,args.bootstrap_reps,args.seed)
        rows.append(result)
        predictions.append(pd.DataFrame({
            'ticker':df.ticker,'date':df.date.dt.strftime('%Y-%m-%d'),
            'target_end_date':df.target_end_date.dt.strftime('%Y-%m-%d'),
            'y':y,'policy':name,'p_stat':stat,'p_routed':p,'escalated':mask.astype(int)}))
    result_df = pd.DataFrame(rows)
    result_df.to_csv(args.output/'context_policy_metrics.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_csv(args.output/'context_routed_predictions.csv',index=False)
    (args.output/'context_run_manifest.json').write_text(json.dumps({
        'input':str(args.input),'n':len(df),'dates':int(df.date.nunique()),
        'first_date':str(df.date.min().date()),'last_date':str(df.date.max().date()),
        'stat_probability_column':'p_stat','llm_probability_column':'p_llm',
        'rules':list(rules),'bootstrap_reps':args.bootstrap_reps,'seed':args.seed,
        'evaluation':'exploratory, previously inspected 2025; no condition selected as validated',
        'cautions':[
            'Context rules are unvalidated hypotheses, not confirmed Phase 1 winners.',
            'No routing decision uses p_llm or future correctness y.',
            'LLM outputs are precomputed: this is an offline counterfactual, not live API execution.',
            'Date bootstrap preserves same-day cross-sectional dependence but does not fully model serial overlap from 5-day targets.',
            'Multiple policy comparisons require multiplicity-aware inference; do not select a winner from this test.',
            'Check cohort matching and judge versions before comparing against Phase 1 scoreboard.',
            '2026 must remain untouched until policy rules are frozen.'
        ]},indent=2))
    print(result_df[['policy','n','brier','auc','escalation_rate','llm_calls',
                     'delta_brier_vs_stat','delta_brier_ci_low','delta_brier_ci_high']].to_string(index=False))
    print('\nSaved:',args.output.resolve())

if __name__=='__main__':
    main()
