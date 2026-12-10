#!/usr/bin/env python3
"""Final exploratory Phase-2 diagnostics. No router selection or test-set tuning."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge

NUM=['stat_prob_eval','prediction_distance','rank_extremity','market_volatility_20d','market_return_20d','stock_volatility_20d']
CAT=['pred_side','trend_regime','drawdown_regime']
# Eight pre-declared numerical / ordinal screens. No feature selection based on 2025.
SCREENS=['stat_prob_eval','prediction_distance','rank_extremity','market_volatility_20d',
         'market_return_20d','stock_volatility_20d','pred_side','regime_change_5d']

def rho(x,y):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    ok=np.isfinite(x)&np.isfinite(y)
    if ok.sum()<4 or np.std(x[ok])<1e-14 or np.std(y[ok])<1e-14:return np.nan
    return float(spearmanr(x[ok],y[ok]).statistic)

def weeks(f):return f.date.dt.strftime('%G-W%V').to_numpy()
def boot_rho(f,x,y,reps,seed):
    w=weeks(f); groups=[np.flatnonzero(w==z) for z in np.unique(w)];rng=np.random.default_rng(seed)
    out=[]
    for _ in range(reps):
        idx=np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))])
        out.append(rho(np.asarray(x)[idx],np.asarray(y)[idx]))
    out=np.asarray(out);out=out[np.isfinite(out)]
    return (float(np.quantile(out,.025)),float(np.quantile(out,.975))) if len(out)>5 else (np.nan,np.nan)

def folds(f):
    dates=np.sort(f.date.unique())
    for v in np.array_split(dates,5):
        lo=pd.Timestamp(v[0]);hi=pd.Timestamp(v[-1])
        val=np.flatnonzero(f.date.between(lo,hi).to_numpy())
        train=np.flatnonzero(~f.date.between(lo-pd.Timedelta(days=8),hi+pd.Timedelta(days=8)).to_numpy())
        yield train,val

def model(alpha=10000):
    return Pipeline([('pre',ColumnTransformer([
        ('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM),
        ('cat',OneHotEncoder(handle_unknown='ignore'),CAT)])),
        ('ridge',Ridge(alpha=alpha,fit_intercept=True))])

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(a.input,parse_dates=['date'])
    needed=set(NUM+CAT+['date','year','correct','claude_judged','claude_prob_eval']+SCREENS)
    if needed-set(df):raise ValueError('Missing columns: '+str(sorted(needed-set(df))))
    df=df[(df.claude_judged==1)&df.correct.notna()&df.stat_prob_eval.notna()&df.claude_prob_eval.notna()].copy()
    df['delta']=(df.correct-df.stat_prob_eval)**2-(df.correct-df.claude_prob_eval)**2
    df['abs_disagreement']=(df.claude_prob_eval-df.stat_prob_eval).abs()
    df['signed_stat']=df.stat_prob_eval-.5
    df['extremity']=df.signed_stat.abs()
    d24=df[df.year==2024].sort_values(['date','ticker']).reset_index(drop=True)
    d25=df[df.year==2025].sort_values(['date','ticker']).reset_index(drop=True)
    if len(d24)<100 or len(d25)<100:raise ValueError('Expected 2024 and 2025 judged rows')
    # Intercept-only OOF baseline: mean of training fold, excluding embargo.
    rows=[]
    oof_const=np.full(len(d24),np.nan);oof_ridge=np.full(len(d24),np.nan)
    for tr,va in folds(d24):
        oof_const[va]=d24.delta.iloc[tr].mean()
        oof_ridge[va]=model(a.alpha).fit(d24.iloc[tr],d24.delta.iloc[tr]).predict(d24.iloc[va])
    y=d24.delta.to_numpy();mse_const=float(np.mean((y-oof_const)**2));mse_ridge=float(np.mean((y-oof_ridge)**2))
    rows=[{'cohort':'2024_oof','policy':'intercept_only','mse':mse_const,'r2_vs_intercept_oof':0.0},
          {'cohort':'2024_oof','policy':f'ridge_alpha_{a.alpha:g}','mse':mse_ridge,'r2_vs_intercept_oof':1-mse_ridge/mse_const}]
    full=model(a.alpha).fit(d24,d24.delta)
    pred25=full.predict(d25)
    baseline25=np.full(len(d25),d24.delta.mean())
    mse25=float(np.mean((d25.delta.to_numpy()-baseline25)**2))
    mse25ridge=float(np.mean((d25.delta.to_numpy()-pred25)**2))
    rows += [{'cohort':'2025_frozen','policy':'2024_intercept_only','mse':mse25,'r2_vs_intercept_oof':0.0},
             {'cohort':'2025_frozen','policy':f'2024_ridge_alpha_{a.alpha:g}','mse':mse25ridge,'r2_vs_intercept_oof':1-mse25ridge/mse25}]
    pd.DataFrame(rows).to_csv(out/'intercept_baseline.csv',index=False)
    # Univariate screens, yearwise and pooled; clustered CIs. 2025 exploratory.
    screens=[]
    for cohort,f in [('2024',d24),('2025',d25),('pooled',pd.concat([d24,d25],ignore_index=True))]:
        for i,feat in enumerate(SCREENS):
            x=pd.to_numeric(f[feat],errors='coerce').to_numpy(dtype=float)
            ci=boot_rho(f,x,f.delta.to_numpy(),a.bootstrap_reps,a.seed+100*i+int(cohort[:4] if cohort!='pooled' else 3000))
            screens.append({'cohort':cohort,'feature':feat,'n_valid':int(np.isfinite(x).sum()),
                            'spearman':rho(x,f.delta),'ci_low':ci[0],'ci_high':ci[1]})
    pd.DataFrame(screens).to_csv(out/'univariate_screens.csv',index=False)
    # Bins are defined by fixed signed ranges and fixed extremity ranges, shared across years.
    bins=[]
    signed_edges=[-np.inf,-.10,-.05,-.02,0,.02,.05,.10,np.inf]
    abs_edges=[0,.01,.02,.03,.05,.08,np.inf]
    for year,f in [(2024,d24),(2025,d25)]:
        for variable,edges in [('signed_stat',signed_edges),('extremity',abs_edges)]:
            z=pd.cut(f[variable],edges,include_lowest=True)
            for b,g in f.groupby(z,observed=False):
                bins.append({'year':year,'variable':variable,'bin':str(b),'n':len(g),
                             'mean_delta':g.delta.mean() if len(g) else np.nan,
                             'mean_stat_prob':g.stat_prob_eval.mean() if len(g) else np.nan,
                             'mean_abs_disagreement':g.abs_disagreement.mean() if len(g) else np.nan})
    pd.DataFrame(bins).to_csv(out/'fixed_probability_bins.csv',index=False)
    # Label-free disagreement magnitude prediction, 2024 blocked OOF / 2025 frozen.
    oof_dis=np.full(len(d24),np.nan)
    for tr,va in folds(d24):
        oof_dis[va]=model(a.alpha).fit(d24.iloc[tr],d24.abs_disagreement.iloc[tr]).predict(d24.iloc[va])
    mdl_dis=model(a.alpha).fit(d24,d24.abs_disagreement)
    p25=mdl_dis.predict(d25)
    dis=[]
    for name,f,pred in [('2024_oof',d24,oof_dis),('2025_frozen',d25,p25)]:
        truth=f.abs_disagreement.to_numpy()
        low,high=boot_rho(f,pred,truth,a.bootstrap_reps,a.seed+41)
        dis.append({'cohort':name,'n':len(f),'spearman':rho(pred,truth),'ci_low':low,'ci_high':high,
                    'prediction_sd':float(np.std(pred)),'target_sd':float(np.std(truth))})
    pd.DataFrame(dis).to_csv(out/'disagreement_prediction.csv',index=False)
    # Monthly mean benefit, with separate calibration protocols noted in manifest.
    monthly=df.assign(month=df.date.dt.to_period('M').astype(str)).groupby(['year','month'],as_index=False).agg(
        n=('delta','size'),mean_delta=('delta','mean'),sd_delta=('delta','std'),
        mean_stat_prob=('stat_prob_eval','mean'),mean_claude_prob=('claude_prob_eval','mean'))
    monthly.to_csv(out/'monthly_benefit.csv',index=False)
    # Week-local placebo: permutation of frozen ridge scores within each week.
    # Tests association under conditional within-week exchangeability, NOT generic CI coverage.
    placebo=[]
    rng=np.random.default_rng(a.seed+777)
    for name,f,score in [('2024_oof',d24,oof_ridge),('2025_frozen',d25,pred25)]:
        target=f.delta.to_numpy();w=weeks(f);groups=[np.flatnonzero(w==v) for v in np.unique(w)]
        observed=rho(score,target)
        shuffled=np.empty(a.placebo_reps)
        for j in range(a.placebo_reps):
            s=np.array(score,copy=True)
            for idx in groups:s[idx]=s[idx][rng.permutation(len(idx))]
            shuffled[j]=rho(s,target)
        # Permuting within week preserves between-week association; null need not center at zero.
        placebo.append({'cohort':name,'observed_spearman':observed,
                        'within_week_null_mean':float(np.mean(shuffled)),
                        'within_week_null_p025':float(np.quantile(shuffled,.025)),
                        'within_week_null_p975':float(np.quantile(shuffled,.975)),
                        'two_sided_centered_permutation_p':float((1+np.sum(np.abs(shuffled-np.mean(shuffled))>=abs(observed-np.mean(shuffled))))/(a.placebo_reps+1)),
                        'placebo_reps':a.placebo_reps})
    pd.DataFrame(placebo).to_csv(out/'within_week_placebo.csv',index=False)
    manifest={'purpose':'exploratory diagnostics; not model selection','ridge_alpha':a.alpha,
              'training':'2024 judged; blocked 5 folds, 8 calendar-day embargo','test':'2025 judged; frozen 2024 fit',
              'features':{'numeric':NUM,'categorical':CAT,'univariate_screens':SCREENS},
              'bootstrap':'ISO week resampling for Spearman intervals',
              'placebo':'within-week score shuffling tests within-week association only; not 95% CI coverage',
              'caveats':['2025 previously inspected','2024 OOF calibration may share other 2024 observations',
                         'judged-row sampling mechanism unknown','year and calibration protocol confounded']}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('\nINTERCEPT-ONLY VS RIDGE\n',pd.DataFrame(rows).to_string(index=False))
    print('\nUNIVARIATE SCREENS\n',pd.DataFrame(screens).to_string(index=False))
    print('\nDISAGREEMENT PREDICTABILITY\n',pd.DataFrame(dis).to_string(index=False))
    print('\nWITHIN-WEEK PLACEBO\n',pd.DataFrame(placebo).to_string(index=False))
    print('\nSaved:',out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True);p.add_argument('--output',default='results/hierarchical_router/original/final_diagnostics')
    p.add_argument('--alpha',type=float,default=10000)
    p.add_argument('--bootstrap-reps',type=int,default=1000)
    p.add_argument('--placebo-reps',type=int,default=1000)
    p.add_argument('--seed',type=int,default=42)
    run(p.parse_args())
