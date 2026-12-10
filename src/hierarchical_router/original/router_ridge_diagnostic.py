#!/usr/bin/env python3
"""Diagnose the frozen Phase-2 ridge benefit router without retuning it on 2025."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ['stat_prob_eval', 'prediction_distance', 'rank_extremity',
       'market_volatility_20d', 'market_return_20d', 'stock_volatility_20d']
CAT = ['pred_side', 'trend_regime', 'drawdown_regime']
ALPHAS = [1, 10, 100, 1000, 10000]


def make_model(alpha):
    pre = ColumnTransformer([
        ('num', Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler())]), NUM),
        ('cat', OneHotEncoder(handle_unknown='ignore'), CAT),
    ])
    return Pipeline([('features', pre), ('ridge', Ridge(alpha=float(alpha), fit_intercept=True))])


def folds(frame, nfold=5):
    dates = np.sort(frame['date'].unique())
    for i, val_dates in enumerate(np.array_split(dates, nfold), 1):
        lo, hi = pd.Timestamp(val_dates[0]), pd.Timestamp(val_dates[-1])
        va = frame['date'].between(lo, hi).to_numpy()
        embargo = frame['date'].between(lo-pd.Timedelta(days=8), hi+pd.Timedelta(days=8)).to_numpy()
        tr = ~embargo
        yield i, np.flatnonzero(tr), np.flatnonzero(va), str(lo.date()), str(hi.date())


def rho(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) < 1e-15 or np.std(y[ok]) < 1e-15:
        return np.nan
    return float(spearmanr(x[ok], y[ok]).statistic)


def week_bootstrap_rho(frame, score, target, reps, seed):
    # Resample ISO calendar weeks, keeping all within-week stocks/dates together.
    weeks = frame['date'].dt.strftime('%G-W%V').to_numpy()
    unique = np.unique(weeks)
    idx_by_week = [np.flatnonzero(weeks == w) for w in unique]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        selected = rng.integers(0, len(unique), size=len(unique))
        idx = np.concatenate([idx_by_week[j] for j in selected])
        out.append(rho(score[idx], target[idx]))
    valid = np.array([v for v in out if np.isfinite(v)])
    return (float(np.quantile(valid, .025)), float(np.quantile(valid, .975))) if len(valid) else (np.nan, np.nan)


def gain30(score, delta):
    n = len(score)
    k = round(.30*n)
    action = np.zeros(n)
    action[np.argsort(-np.asarray(score), kind='stable')[:k]] = 1
    return float(np.mean((action-.30)*delta))


def feature_coefficients(fitted):
    names = fitted.named_steps['features'].get_feature_names_out()
    weights = fitted.named_steps['ridge'].coef_
    return dict(zip(names, np.asarray(weights, dtype=float)))


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.input, parse_dates=['date'])
    needed = set(NUM+CAT+['date','year','correct','claude_judged','claude_prob_eval'])
    missing = needed-set(data.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    data = data.loc[(data.claude_judged==1) & data.correct.notna() &
                    data.stat_prob_eval.notna() & data.claude_prob_eval.notna()].copy()
    data['delta'] = ((data.correct-data.stat_prob_eval)**2 -
                     (data.correct-data.claude_prob_eval)**2)
    dev = data[data.year==2024].sort_values(['date','ticker']).reset_index(drop=True)
    test = data[data.year==2025].sort_values(['date','ticker']).reset_index(drop=True)
    if len(dev)<100 or len(test)<100:
        raise ValueError('Expected Claude-judged rows in both 2024 and 2025')
    y24 = dev.delta.to_numpy(dtype=float)
    y25 = test.delta.to_numpy(dtype=float)
    split_info = list(folds(dev))
    curve = []
    preds_by_alpha = {}
    for alpha in ALPHAS:
        oof = np.full(len(dev), np.nan)
        for fold_id, tr, va, lo, hi in split_info:
            fitted = make_model(alpha).fit(dev.iloc[tr], y24[tr])
            oof[va] = fitted.predict(dev.iloc[va])
        if not np.isfinite(oof).all():
            raise RuntimeError(f'Incomplete OOF predictions for alpha={alpha}')
        preds_by_alpha[alpha] = oof
        curve.append({'alpha':alpha,'oof_mse':float(np.mean((oof-y24)**2)),
                      'oof_spearman':rho(oof,y24),'oof_gain_30':gain30(oof,y24),
                      'oof_score_sd':float(np.std(oof)),
                      'oof_score_min':float(np.min(oof)),
                      'oof_score_max':float(np.max(oof))})
    curve_df = pd.DataFrame(curve)
    curve_df.to_csv(output/'alpha_diagnostic.csv',index=False)
    selected = float(curve_df.sort_values(['oof_mse','alpha']).iloc[0].alpha)
    if args.alpha is not None:
        if args.alpha not in ALPHAS:
            raise ValueError(f'--alpha must be one of {ALPHAS}')
        selected = float(args.alpha)
    oof = preds_by_alpha[int(selected)]
    full = make_model(selected).fit(dev,y24)
    test_score = full.predict(test)

    metrics = []
    for label, frame, scores, targets, s in [('2024_oof',dev,oof,y24,args.seed),
                                              ('2025_frozen',test,test_score,y25,args.seed+1)]:
        low,high = week_bootstrap_rho(frame,scores,targets,args.bootstrap_reps,s)
        metrics.append({'cohort':label,'n':len(frame),'spearman':rho(scores,targets),
                        'week_bootstrap_ci_low':low,'week_bootstrap_ci_high':high,
                        'score_mean':float(np.mean(scores)),
                        'score_sd':float(np.std(scores)),
                        'score_p05':float(np.quantile(scores,.05)),
                        'score_p95':float(np.quantile(scores,.95)),
                        'target_mean':float(np.mean(targets)),
                        'target_sd':float(np.std(targets)),
                        'gain_vs_random_30':gain30(scores,targets)})
    pd.DataFrame(metrics).to_csv(output/'score_diagnostics.csv',index=False)

    coeff_rows = []
    for fold_id,tr,va,lo,hi in split_info:
        fitted=make_model(selected).fit(dev.iloc[tr],y24[tr])
        for feature,weight in feature_coefficients(fitted).items():
            coeff_rows.append({'model':f'2024_fold_{fold_id}','validation_start':lo,
                               'validation_end':hi,'feature':feature,'coefficient':weight})
    for feature,weight in feature_coefficients(full).items():
        coeff_rows.append({'model':'2024_full','validation_start':'','validation_end':'',
                           'feature':feature,'coefficient':weight})
    # 2025 refit is strictly a diagnostic of sign stability; never use it for 2025 prediction.
    refit25=make_model(selected).fit(test,y25)
    for feature,weight in feature_coefficients(refit25).items():
        coeff_rows.append({'model':'2025_diagnostic_refit_NOT_DEPLOYABLE',
                           'validation_start':'','validation_end':'',
                           'feature':feature,'coefficient':weight})
    coef_df=pd.DataFrame(coeff_rows)
    coef_df.to_csv(output/'coefficients.csv',index=False)
    pivot=coef_df.pivot_table(index='feature',columns='model',values='coefficient',aggfunc='first')
    a=pivot.get('2024_full',pd.Series(dtype=float))
    b=pivot.get('2025_diagnostic_refit_NOT_DEPLOYABLE',pd.Series(dtype=float))
    stability=pd.DataFrame({'feature':pivot.index,
                            'coefficient_2024':a.reindex(pivot.index).to_numpy(),
                            'coefficient_2025_diagnostic':b.reindex(pivot.index).to_numpy()})
    stability['same_sign']=np.sign(stability.coefficient_2024)==np.sign(stability.coefficient_2025_diagnostic)
    stability.to_csv(output/'coefficient_sign_stability.csv',index=False)

    # Raw-feature association by year: observational diagnostics, not candidate policy selection.
    assoc=[]
    for year,frame in [(2024,dev),(2025,test)]:
        for name in NUM:
            assoc.append({'year':year,'feature':name,'spearman_feature_delta':rho(frame[name],frame.delta)})
    pd.DataFrame(assoc).to_csv(output/'feature_delta_correlations.csv',index=False)

    for label,frame,scores in [('2024_oof',dev,oof),('2025_frozen',test,test_score)]:
        cols=[c for c in ['row_id','date','ticker','correct','stat_prob_eval','claude_prob_eval','delta'] if c in frame.columns]
        rows=frame[cols].copy()
        rows['ridge_predicted_benefit']=scores
        rows.to_csv(output/f'predictions_{label}.csv',index=False)

    pre=full.named_steps['features']
    ridge=full.named_steps['ridge']
    scale=pre.named_transformers_['num'].named_steps['scale']
    config={'selected_alpha':selected,'alpha_selection':'2024 blocked CV MSE only',
            'ridge_fit_intercept':bool(ridge.fit_intercept),
            'ridge_intercept_unpenalized':True,
            'numeric_standardized_in_each_fold':True,
            'numeric_feature_names':NUM,'categorical_feature_names':CAT,
            'numeric_scaler_mean_2024_full':dict(zip(NUM,scale.mean_.tolist())),
            'numeric_scaler_sd_2024_full':dict(zip(NUM,scale.scale_.tolist())),
            'embargo_calendar_days_each_side':8,
            'warning':'2025 diagnostic refit uses 2025 outcomes ONLY to inspect sign stability; never deploy or score 2025 with it',
            'limitations':['2024 calibration cross-fitting may still depend on other router folds',
                           '2025 has been inspected; findings exploratory',
                           '2024 and 2025 Claude sampling differ; inclusion mechanism unconfirmed',
                           'weekly bootstrap handles within-week dependence, but not correlation spanning multiple weeks']}
    (output/'diagnostic_manifest.json').write_text(json.dumps(config,indent=2))
    print('\nSelected alpha:',selected)
    print('\nALPHA CURVE (2024 only):')
    print(curve_df.to_string(index=False))
    print('\nSCORE SIGNAL:')
    print(pd.DataFrame(metrics).to_string(index=False))
    print('\nCOEFFICIENT SIGN STABILITY (2024 vs diagnostic 2025 refit):')
    print(stability.to_string(index=False))
    print('\nFeature preprocessing: StandardScaler inside each training fold; Ridge intercept unpenalized.')
    print('\nSaved:',output)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True)
    parser.add_argument('--output',default='results/hierarchical_router/original/ridge_diagnostic')
    parser.add_argument('--bootstrap-reps',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--alpha',type=int,default=None,help='Optional frozen alpha override (1,10,100,1000,10000)')
    run(parser.parse_args())
