#!/usr/bin/env python3
"""Audit Phase-2 routing and freeze a conservative deployment policy.
Run after phase2_router.py; no model tuning or 2025-based policy selection.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd

def smd(a,b):
    a=pd.to_numeric(a,errors='coerce').dropna().to_numpy(float);b=pd.to_numeric(b,errors='coerce').dropna().to_numpy(float)
    if len(a)<2 or len(b)<2:return np.nan
    den=np.sqrt((np.var(a,ddof=1)+np.var(b,ddof=1))/2)
    return float((np.mean(a)-np.mean(b))/den) if den>0 else 0.

def audit(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(args.input,parse_dates=['date']);d['claude_judged']=d.claude_judged.astype(int)
    rng=np.random.default_rng(args.seed)
    rows=[]; selection=[]; coverage=[]
    for yr,g in d.groupby('year'):
        judged=g[g.claude_judged==1].copy();un=g[g.claude_judged==0].copy()
        counts=g.groupby('date').claude_judged.agg(['sum','count']);counts['rate']=counts['sum']/counts['count']
        coverage.append(dict(year=int(yr),all_rows=len(g),judged=len(judged),unjudged=len(un),judged_rate=len(judged)/len(g),dates=g.date.nunique(),judged_dates=judged.date.nunique(),days_with_zero_calls=int((counts['sum']==0).sum()),days_all_calls=int((counts['sum']==counts['count']).sum()),min_daily_rate=float(counts.rate.min()),max_daily_rate=float(counts.rate.max()),median_daily_rate=float(counts.rate.median())))
        for col in ['stat_prob_eval','prediction_distance','rank_extremity','market_volatility_20d','market_return_20d','stock_volatility_20d','predicted_rank','correct']:
            selection.append(dict(year=int(yr),feature=col,judged_mean=float(pd.to_numeric(judged[col],errors='coerce').mean()),unjudged_mean=float(pd.to_numeric(un[col],errors='coerce').mean()),standardized_mean_difference=smd(judged[col],un[col])))
        for col in ['pred_side','trend_regime','volatility_regime','correlation_regime','drawdown_regime']:
            for val in sorted(g[col].dropna().astype(str).unique()):
                j=(judged[col].astype(str)==val).mean();u=(un[col].astype(str)==val).mean()
                selection.append(dict(year=int(yr),feature=f'{col}={val}',judged_mean=float(j),unjudged_mean=float(u),standardized_mean_difference=np.nan))
        delta=((judged.correct-judged.stat_prob_eval)**2-(judged.correct-judged.claude_prob_eval)**2).to_numpy(float)
        datecodes=judged.date.dt.to_period('W').astype(str).to_numpy();weeks=np.unique(datecodes)
        byweek={w:np.flatnonzero(datecodes==w) for w in weeks}
        for budget in [0.1,0.2,0.3,0.5]:
            # Conservative precision calculation for a fixed policy's gain vs expected random.
            # SD of (action-b)*Delta depends on action; use sqrt(b*(1-b))*SD(Delta) as a rough scale.
            # Cluster bootstrap uses random assignment for a null policy and preserves week dependence.
            # Also report full-Delta mean CI for context.
            boot=[]
            for _ in range(args.bootstrap_reps):
                ws=rng.choice(weeks,size=len(weeks),replace=True)
                idx=np.concatenate([byweek[w] for w in ws]);z=delta[idx]
                # Within each resample, hypothetical independent Bernoulli assignment
                a=rng.binomial(1,budget,size=len(idx))
                boot.append(float(np.mean((a-budget)*z)))
            se=float(np.std(boot,ddof=1))
            rows.append(dict(year=int(yr),budget=budget,n=len(delta),weeks=len(weeks),mean_delta=float(delta.mean()),sd_delta=float(delta.std(ddof=1)),approx_independent_se=float(np.sqrt(budget*(1-budget))*delta.std(ddof=1)/np.sqrt(len(delta))),random_assignment_week_bootstrap_se=se,illustrative_mde_80pct_5pct=float((1.96+0.84)*se),note='Illustrative MDE under randomized allocation; not power for an unknown learned router; sampling bias not corrected'))
    pd.DataFrame(coverage).to_csv(out/'sampling_coverage.csv',index=False)
    pd.DataFrame(selection).to_csv(out/'sampling_balance.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'power_diagnostics.csv',index=False)
    cv=pd.read_csv(Path(args.router_results)/'alpha_selection_2024.csv')
    m24=pd.read_csv(Path(args.router_results)/'metrics_2024.csv')
    m25=pd.read_csv(Path(args.router_results)/'metrics_2025.csv')
    manifest=json.loads((Path(args.router_results)/'manifest.json').read_text())
    alpha=float(manifest['alpha']);row=cv[np.isclose(cv.alpha,alpha)].iloc[0]
    gain=float(row['gain_over_random_30'])
    oof=m24.loc[m24.policy=='ridge_30'].iloc[0]
    # Gate fixed before inspecting 2025 results: require positive OOF gain and lower 95% CI > 0.
    gate_pass=bool(gain>0 and float(oof.random_gain_ci_low)>0)
    freeze={"version":"phase2-router-freeze-v1","train_year":2024,"exploratory_year":2025,
            "selected_alpha":alpha,"primary_budget":0.30,"primary_endpoint":"gain_vs_expected_random_at_30pct",
            "2024_oof_gain_30pct":gain,"2024_oof_ci_low":float(oof.random_gain_ci_low),"2024_oof_ci_high":float(oof.random_gain_ci_high),
            "gate_pass":gate_pass,"deployment_policy":"ridge_with_frozen_2024_threshold" if gate_pass else "stat_only_fallback",
            "research_policy":"ridge_30_evaluated_regardless_of_gate",
            "threshold_30pct":manifest['2024_oof_thresholds']['30'],
            "input_sha256":hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
            "model_file":str(Path(args.router_results)/'ridge_router.joblib'),
            "warnings":["Sampling mechanism not established by observed covariate balance; confirm with teammate", "2025 results exploratory and must not change frozen policy", "2024 cross-fitted calibration may overlap router CV folds", "2025 top-budget ranking is batch retrospective, not sequential real-time routing", "No 2026 validation yet"]}
    (out/'frozen_router_policy.json').write_text(json.dumps(freeze,indent=2))
    report=['# Phase 2 router: sampling, power, and freeze audit','',
            '## Cohort coverage',pd.DataFrame(coverage).to_markdown(index=False),'',
            '## Primary policy gate (2024 only)',
            f'- Selected ridge alpha: {alpha:g}',f'- 2024 out-of-fold 30% gain over expected random: {gain:+.8f}',
            f'- 2024 date-bootstrap CI: [{float(oof.random_gain_ci_low):+.8f}, {float(oof.random_gain_ci_high):+.8f}]',
            f'- Gate passed: **{gate_pass}**; conservative deployment policy: **{freeze["deployment_policy"]}**.',
            '- The learned ridge policy remains a research comparator even if the gate fails.','',
            '## Power diagnostics',pd.DataFrame(rows).round(7).to_markdown(index=False),'',
            'The MDE is illustrative for a randomized selection policy under the observed week structure. It is NOT a rigorous power calculation for a learned context-dependent router, and does not adjust for how Claude calls were sampled.','',
            '## Sampling caveats','- A difference between judged and unjudged features does not prove nonrandom selection; balance does not prove random sampling.',
            '- Confirm selection algorithm, eligibility filters, random seed, and whether calls were sampled by date, stock, direction, or confidence.',
            '- For 2026, log random inclusion probabilities and retain all eligible observations for representativeness analysis.','',
            '## Next steps','- Confirm Claude sampling mechanism with Dhruv/Ryan.',
            '- Freeze the model artifact and config; do not tune based on 2025.',
            '- Arrange 2026 independent evaluation with forecast/context/Claude outputs.']
    (out/'audit_report.md').write_text('\n'.join(report))
    print('Coverage:\n',pd.DataFrame(coverage).to_string(index=False))
    print('2024 30% OOF gain:',gain,'CI:',float(oof.random_gain_ci_low),float(oof.random_gain_ci_high))
    print('Deployment gate:',freeze['deployment_policy'])
    print('Saved:',out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--router-results',required=True);p.add_argument('--output',default='results/hierarchical_router/original/phase2_audit');p.add_argument('--bootstrap-reps',type=int,default=1000);p.add_argument('--seed',type=int,default=42);audit(p.parse_args())
