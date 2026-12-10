#!/usr/bin/env python3
"""Phase 2: pre-call ridge benefit router. 2024 development; 2025 exploratory evaluation."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["stat_prob_eval", "prediction_distance", "rank_extremity",
       "market_volatility_20d", "market_return_20d", "stock_volatility_20d"]
CAT = ["pred_side", "trend_regime", "drawdown_regime"]
ALPHAS = [1, 10, 100, 1000, 10000]
BUDGETS = [.1, .2, .3, .5]

def model(alpha):
    pre = ColumnTransformer([
        ("num", Pipeline([("impute",SimpleImputer(strategy="median")),
                          ("scale",StandardScaler())]), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)
    ])
    return Pipeline([("features",pre),("ridge",Ridge(alpha=alpha))])

def brier(y,p):
    return float(np.mean((np.asarray(y)-np.asarray(p))**2))

def benefit(frame):
    return (frame.correct-frame.stat_prob_eval)**2 - (frame.correct-frame.claude_prob_eval)**2

def blocked_folds(df, nfold=5):
    dates = np.sort(df.date.unique())
    for test_dates in np.array_split(dates,nfold):
        lo,hi=pd.Timestamp(test_dates[0]),pd.Timestamp(test_dates[-1])
        val=(df.date>=lo)&(df.date<=hi)
        train=~((df.date>=lo-pd.Timedelta(days=8))&(df.date<=hi+pd.Timedelta(days=8)))
        yield np.flatnonzero(train),np.flatnonzero(val)

def evaluate(df, score, year, out, reps, seed):
    df=df.reset_index(drop=True).copy()
    delta=benefit(df).to_numpy()
    y=df.correct.to_numpy()
    ps=df.stat_prob_eval.to_numpy()
    pc=df.claude_prob_eval.to_numpy()
    n=len(df)
    rng=np.random.default_rng(seed)
    dates=df.date.to_numpy()
    uniq=np.unique(dates)
    date_to_idx={dt:np.flatnonzero(dates==dt) for dt in uniq}
    policies={"stat_only":np.zeros(n,dtype=int),"claude_only":np.ones(n,dtype=int)}
    # Top-budget offline batch ranking; does not use outcomes or Claude scores.
    for b in BUDGETS:
        k=int(round(n*b))
        action=np.zeros(n,dtype=int)
        action[np.argsort(-score,kind="stable")[:k]]=1
        policies[f"ridge_{int(b*100)}"]=action
        # Deterministic random baseline, expected performance also reported.
        random_action=np.zeros(n,dtype=int)
        random_action[rng.choice(n,size=k,replace=False)]=1
        policies[f"random_{int(b*100)}"]=random_action
        uncertain=np.zeros(n,dtype=int)
        uncertain[np.argsort(np.abs(ps-.5),kind="stable")[:k]]=1
        policies[f"uncertainty_{int(b*100)}"]=uncertain
    for col in ["cond_H1_high_volatility","cond_H2_market_stress","cond_H5_low_confidence","cond_H6_high_comovement"]:
        if col in df:
            policies[col]=df[col].fillna(0).astype(int).to_numpy()
    rows=[]
    decisions=df[["row_id","ticker","date","correct","stat_prob_eval","claude_prob_eval"]].copy()
    decisions["predicted_benefit"]=score
    for name,a in policies.items():
        routed=np.where(a==1,pc,ps)
        gain=float(np.mean(a*delta))
        budget=float(a.mean())
        excess=float(np.mean((a-budget)*delta))
        # Bootstrap by date: preserve within-day cross-stock dependence.
        boot=[]
        if reps:
            for _ in range(reps):
                sample=rng.choice(uniq,size=len(uniq),replace=True)
                idx=np.concatenate([date_to_idx[dt] for dt in sample])
                boot.append(float(np.mean((a[idx]-budget)*delta[idx])))
        low,high=np.quantile(boot,[.025,.975]) if boot else (np.nan,np.nan)
        rows.append(dict(year=year,policy=name,n=n,brier=brier(y,routed),
                         stat_brier=brier(y,ps),claude_brier=brier(y,pc),
                         escalation_rate=budget,claude_calls=int(a.sum()),
                         gain_vs_stat=gain,gain_vs_expected_random=excess,
                         random_gain_expected=budget*float(delta.mean()),
                         random_gain_ci_low=low,random_gain_ci_high=high))
        decisions["route_"+name]=a
    pd.DataFrame(rows).to_csv(out/f"metrics_{year}.csv",index=False)
    decisions.to_csv(out/f"decisions_{year}.csv",index=False)
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",required=True)
    ap.add_argument("--output",default='results/hierarchical_router/original/phase2')
    ap.add_argument("--bootstrap-reps",type=int,default=1000)
    ap.add_argument("--seed",type=int,default=42)
    args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.input,parse_dates=["date"])
    required=set(NUM+CAT+["correct","claude_judged","claude_prob_eval","row_id","date","year"])
    missing=required-set(df.columns)
    if missing: raise ValueError(f"Missing columns: {sorted(missing)}")
    df=df[(df.claude_judged==1)&df.claude_prob_eval.notna()&df.stat_prob_eval.notna()&df.correct.notna()].copy()
    dev=df[df.year==2024].sort_values(["date","ticker"]).reset_index(drop=True)
    test=df[df.year==2025].sort_values(["date","ticker"]).reset_index(drop=True)
    if len(dev)<100 or len(test)<100:raise ValueError("Need 2024 and 2025 judged rows")
    ydev=benefit(dev).to_numpy()
    cvrows=[]
    for alpha in ALPHAS:
        preds=np.full(len(dev),np.nan)
        for tr,va in blocked_folds(dev):
            fitted=model(alpha).fit(dev.iloc[tr],ydev[tr])
            preds[va]=fitted.predict(dev.iloc[va])
        if np.isnan(preds).any():raise ValueError("Incomplete blocked CV")
        cvrow={"alpha":alpha,"cv_mse":float(np.mean((ydev-preds)**2))}
        for b in BUDGETS:
            k=int(round(len(dev)*b))
            a=np.zeros(len(dev));a[np.argsort(-preds)[:k]]=1
            cvrow[f"gain_over_random_{int(b*100)}"]=float(np.mean((a-b)*ydev))
        cvrows.append(cvrow)
    cv=pd.DataFrame(cvrows);cv.to_csv(out/"alpha_selection_2024.csv",index=False)
    # Alpha selection by predictive error, not by 2025 or by optimized routing gain.
    best_alpha=float(cv.sort_values(["cv_mse","alpha"]).iloc[0].alpha)
    oof=np.full(len(dev),np.nan)
    for tr,va in blocked_folds(dev):
        oof[va]=model(best_alpha).fit(dev.iloc[tr],ydev[tr]).predict(dev.iloc[va])
    final=model(best_alpha).fit(dev,ydev)
    scores=final.predict(test)
    dev_metrics=evaluate(dev,oof,2024,out,args.bootstrap_reps,args.seed)
    test_metrics=evaluate(test,scores,2025,out,args.bootstrap_reps,args.seed+1)
    from joblib import dump
    dump(final,out/"ridge_router.joblib")
    # Important: 2024 thresholds for deployment; 2025 top-b is offline fixed-budget batch evaluation.
    thresholds={str(int(b*100)):float(np.quantile(oof,1-b)) for b in BUDGETS}
    manifest={"model":"ridge_incremental_brier_benefit","alpha":best_alpha,
              "train_year":2024,"exploratory_year":2025,"num_features":NUM,
              "categorical_features":CAT,"2024_oof_thresholds":thresholds,
              "notes":["2025 is exploratory, not independent confirmation",
                       "top-b evaluation assumes batch ranking; live decisions use frozen 2024 thresholds",
                       "Claude-judged subset only; representativeness requires sampling audit",
                       "2024 calibration is cross-fitted, but its training may overlap routing folds"]}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print("2024 judged:",len(dev),"2025 judged:",len(test),"selected alpha:",best_alpha)
    print(test_metrics[["policy","brier","escalation_rate","gain_vs_expected_random","random_gain_ci_low","random_gain_ci_high"]].to_string(index=False))
    print("Saved:",out)
if __name__=="__main__":main()
