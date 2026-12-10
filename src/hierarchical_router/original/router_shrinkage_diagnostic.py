#!/usr/bin/env python3
"""Phase 2 Experiment 1: pre-specified shrinkage diagnostic, 2024 fit, 2025 exploratory."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

def brier(y,p): return float(np.mean((np.asarray(y)-np.asarray(p))**2))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',required=True)
    ap.add_argument('--output',default='results/hierarchical_router/original/shrinkage_diagnostic')
    ap.add_argument('--bootstrap-reps',type=int,default=2000)
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.input,parse_dates=['date'])
    df=df.loc[(df.claude_judged==1)&df.correct.notna()&df.stat_prob_eval.notna()&df.claude_prob_eval.notna()].copy()
    df=df[df.year.isin([2024,2025])].sort_values(['date','ticker'])
    dev=df[df.year==2024];test=df[df.year==2025]
    if len(dev)==0 or len(test)==0: raise ValueError('Need both 2024 and 2025 judged rows')
    # Minimize squared error of 0.5+k*(p_stat-0.5), using 2024 only.
    x=(dev.stat_prob_eval.to_numpy()-.5);y=dev.correct.to_numpy()-.5
    k_unconstrained=float(np.dot(x,y)/np.dot(x,x)) if np.dot(x,x)>0 else 0.
    k=float(np.clip(k_unconstrained,0,1))
    print('2024-fitted shrinkage k:',k,'unconstrained:',k_unconstrained)
    rows=[]; monthly=[];bins=[];pairs=[]
    for year,frame in [(2024,dev),(2025,test)]:
        p=frame.stat_prob_eval.to_numpy();c=frame.claude_prob_eval.to_numpy();y=frame.correct.to_numpy()
        s=.5+k*(p-.5);base=float(dev.correct.mean()) # 2024-only constant; no test leakage
        delta=(y-p)**2-(y-c)**2
        extremity=np.abs(p-.5)
        slope,intercept=np.polyfit(p,c,1) if np.std(p)>1e-12 else (np.nan,np.nan)
        rho,pval=spearmanr(delta,extremity)
        rows.append({'year':year,'n':len(frame),'stat_brier':brier(y,p),'claude_brier':brier(y,c),
                     'shrunk_stat_brier':brier(y,s),'constant_2024_brier':brier(y,np.full(len(y),base)),
                     'stat_minus_claude':brier(y,p)-brier(y,c),
                     'shrunk_stat_minus_claude':brier(y,s)-brier(y,c),
                     'shrunk_stat_minus_stat':brier(y,s)-brier(y,p),
                     'stat_mean':float(p.mean()),'claude_mean':float(c.mean()),
                     'stat_sd':float(p.std()),'claude_sd':float(c.std()),
                     'claude_on_stat_slope':float(slope),'claude_on_stat_intercept':float(intercept),
                     'spearman_delta_extremity':float(rho),'spearman_p_naive':float(pval)})
        tmp=frame[['date','ticker']].copy();tmp['month']=tmp.date.dt.to_period('M').astype(str)
        tmp['delta']=delta;tmp['extremity']=extremity
        tmp['stat_loss']=(y-p)**2;tmp['claude_loss']=(y-c)**2;tmp['shrunk_loss']=(y-s)**2
        for month,g in tmp.groupby('month'):
            monthly.append({'year':year,'month':month,'n':len(g),'mean_delta':g.delta.mean(),
                            'stat_brier':g.stat_loss.mean(),'claude_brier':g.claude_loss.mean(),
                            'shrunk_brier':g.shrunk_loss.mean()})
        # Bins defined by 2024 stat extremity quantiles, not 2025 outcomes.
        cut=np.quantile(np.abs(dev.stat_prob_eval.to_numpy()-.5),[.2,.4,.6,.8])
        # identical boundaries possible, collapse gracefully
        cat=np.searchsorted(cut,extremity,side='right')+1
        tmp['extremity_bin']=cat
        for binid,g in tmp.groupby('extremity_bin'):
            bins.append({'year':year,'extremity_bin':int(binid),'n':len(g),'mean_extremity':g.extremity.mean(),
                         'mean_claude_benefit':g.delta.mean(),'stat_brier':g.stat_loss.mean(),
                         'claude_brier':g.claude_loss.mean(),'shrunk_brier':g.shrunk_loss.mean()})
        # Date cluster bootstrap of paired Brier difference, and Spearman rho.
        rng=np.random.default_rng(args.seed+year)
        dates=tmp.date.unique(); groups=[np.flatnonzero(tmp.date.to_numpy()==date) for date in dates]
        boot=[];bootrho=[]
        for _ in range(args.bootstrap_reps):
            idx=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])
            boot.append(float(np.mean(tmp.shrunk_loss.to_numpy()[idx]-tmp.claude_loss.to_numpy()[idx])))
            bootrho.append(float(spearmanr(tmp.delta.to_numpy()[idx],tmp.extremity.to_numpy()[idx]).statistic))
        pairs.append({'year':year,'comparison':'shrunk_stat_minus_claude','estimate':float(np.mean(tmp.shrunk_loss-tmp.claude_loss)),
                      'ci_low':float(np.quantile(boot,.025)),'ci_high':float(np.quantile(boot,.975))})
        pairs.append({'year':year,'comparison':'spearman_delta_extremity','estimate':float(rho),
                      'ci_low':float(np.quantile(bootrho,.025)),'ci_high':float(np.quantile(bootrho,.975))})
    pd.DataFrame(rows).to_csv(out/'year_summary.csv',index=False)
    pd.DataFrame(monthly).to_csv(out/'monthly_benefit.csv',index=False)
    pd.DataFrame(bins).to_csv(out/'extremity_bins.csv',index=False)
    pd.DataFrame(pairs).to_csv(out/'date_bootstrap_ci.csv',index=False)
    (out/'readme.txt').write_text(f'2024-fitted k={k:.8f}; unconstrained k={k_unconstrained:.8f}\n'
       'k restricted to [0,1] and 0.5 fixed as shrinkage target. 2025 is exploratory.\n'
       '2024 judged-only cohort used for fitting; 2024 in-sample shrinkage Brier is optimistic.\n'
       'Year-specific observed prevalence is NOT used to construct the constant predictor.\n'
       'Date bootstrap preserves same-day stock dependence but not multi-day overlap; use longer blocks for inference.\n')
    print(pd.DataFrame(rows).round(7).to_string(index=False))
    print(pd.DataFrame(pairs).round(7).to_string(index=False))
    print('Saved:',out)
if __name__=='__main__':main()
