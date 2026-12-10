"""Align Phase 1 outputs for a 2025 diagnostic cohort (not router training)."""
from pathlib import Path
import argparse
import pandas as pd

KEYS = ['ticker','date','target_end_date']
CONTEXT_KEYS = ['ticker','date']
REGIMES = ['trend_regime','volatility_regime','correlation_regime','drawdown_regime']
NUMERIC = ['market_return_1d','market_return_5d','market_return_20d','market_volatility_20d','market_breadth','stock_return_1d','stock_return_5d','stock_return_20d','stock_volatility_20d','score_lightgbm','prediction_distance','rank_extremity']

def unique(df, keys, name):
    if df[keys].isna().any().any() or df.duplicated(keys).any():
        raise ValueError(f'{name}: null or duplicate keys {keys}')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stat', required=True, type=Path)
    p.add_argument('--llm', required=True, type=Path)
    p.add_argument('--context', required=True, type=Path)
    p.add_argument('--output', default='data/router/original/aligned_judges_2025.csv', type=Path)
    p.add_argument('--stat-column', choices=['stat_judge_probability','stat_judge_probability_raw'], default='stat_judge_probability_raw')
    p.add_argument('--llm-column', choices=['llm_raw','llm_iso'], default='llm_iso')
    a = p.parse_args()
    stat, llm, ctx = (pd.read_csv(f) for f in [a.stat,a.llm,a.context])
    for name, df, cols in [('stat',stat,KEYS+['judge_correct',a.stat_column]),('llm',llm,KEYS+['y',a.llm_column]),('context',ctx,CONTEXT_KEYS)]:
        missing=set(cols)-set(df.columns)
        if missing: raise ValueError(f'{name}: missing {sorted(missing)}')
        unique(df, KEYS if name!='context' else CONTEXT_KEYS, name)
    stat = stat.loc[stat['judge_correct'].isin([0,1]),KEYS+['judge_correct',a.stat_column]].rename(columns={'judge_correct':'stat_y',a.stat_column:'p_stat'})
    llm = llm.loc[llm['y'].isin([0,1]),KEYS+['y',a.llm_column]].rename(columns={a.llm_column:'p_llm'})
    m = llm.merge(stat, on=KEYS, how='left', validate='one_to_one', indicator=True)
    unmatched_stat=(m['_merge']!='both').sum()
    m=m.loc[m['_merge']=='both'].drop(columns='_merge')
    mismatched=(m['y']!=m['stat_y']).sum()
    if mismatched: raise ValueError(f'{mismatched} label mismatches between Claude and statistical judge; stop and investigate')
    m=m.drop(columns='stat_y')
    keep=CONTEXT_KEYS+[c for c in REGIMES+NUMERIC if c in ctx.columns and c!='score_lightgbm']
    m=m.merge(ctx[keep],on=CONTEXT_KEYS,how='left',validate='one_to_one',indicator=True)
    unmatched_context=(m['_merge']!='both').sum()
    m=m.loc[m['_merge']=='both'].drop(columns='_merge')
    if 'score_lightgbm' in ctx.columns:
        score=ctx[CONTEXT_KEYS+['score_lightgbm']]
        m=m.merge(score,on=CONTEXT_KEYS,how='left',validate='one_to_one')
    for col in ['p_stat','p_llm']:
        if not pd.to_numeric(m[col],errors='coerce').between(0,1).all(): raise ValueError(f'{col} has missing/invalid probabilities')
    m['date']=pd.to_datetime(m['date'])
    m['target_end_date']=pd.to_datetime(m['target_end_date'])
    if not m['date'].dt.year.eq(2025).all(): raise ValueError('This preparation script is for 2025 only')
    m['split']='test'
    m=m.sort_values(KEYS)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    m.to_csv(a.output,index=False)
    print(f'Claude input: {len(llm)} | aligned: {len(m)} | unmatched stat: {unmatched_stat} | unmatched context: {unmatched_context} | label mismatches: {mismatched}')
    print(f'Stat column: {a.stat_column}; LLM column: {a.llm_column}')
    print(f'Saved: {a.output}')
    print('IMPORTANT: This is 2025 diagnostic data only. Existing router.py requires chronological train, val and test cohorts and cannot be trained on this file alone.')

if __name__=='__main__': main()
