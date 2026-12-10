#!/usr/bin/env python3
"""Audit and assemble LightGBM judge inputs without model training.

Features are separately allowlisted; future outcomes and labels are retained ONLY
for creating the supervised evaluation target. Assumes after-close signals.
Does not certify point-in-time adjusted-price data or original feature provenance.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

KEYS=['ticker','date']
REGIMES=['trend_regime','volatility_regime','correlation_regime','drawdown_regime']
MARKET=['market_return_1d','market_return_5d','market_return_20d','market_volatility_20d','market_breadth']
STOCK=['stock_return_1d','stock_return_5d','stock_return_20d','stock_volatility_20d']
SCORES=['score_lightgbm','prediction_distance','rank_extremity']
FEATURES=REGIMES+MARKET+STOCK+SCORES
PRED_COLS=KEYS+['target_end_date','fold_id','train_end','future_5d','score_lightgbm','judge_correct']

def check(ok,msg):
    if not bool(ok): raise ValueError(msg)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--vector',required=True,type=Path,help='results/context_features/lightgbm_vector/lightgbm_condition_vector.csv')
    ap.add_argument('--predictions',required=True,type=Path,help='results/forecasting/lightgbm/lightgbm_oos_predictions.csv')
    ap.add_argument('--context',required=True,type=Path,help='original condition_vector.csv, for unmatched-date audit')
    ap.add_argument('--out-dir',type=Path,default=Path('results/context_features/lightgbm_audit'))
    args=ap.parse_args()
    vector=pd.read_csv(args.vector,parse_dates=['date'])
    pred=pd.read_csv(args.predictions,usecols=PRED_COLS,parse_dates=['date','target_end_date','train_end'])
    context=pd.read_csv(args.context,usecols=KEYS,parse_dates=['date'])
    for name,df in [('vector',vector),('predictions',pred),('context',context)]:
        df['ticker']=df.ticker.astype(str).str.strip()
        check(not df[KEYS].isna().any().any(),f'{name}: null ticker/date')
        check(not df.duplicated(KEYS).any(),f'{name}: duplicate ticker/date')
    check(set(FEATURES).issubset(vector.columns),f'missing vector columns: {sorted(set(FEATURES)-set(vector))}')
    check(np.isfinite(vector[MARKET+STOCK+SCORES].to_numpy(float)).all(),'nonfinite feature')
    check(not vector[REGIMES].isna().any().any(),'missing regime')
    check(pred[PRED_COLS[2:6]].notna().all().all(),'missing prediction metadata/targets')
    check(np.isfinite(pred[['future_5d','score_lightgbm']].to_numpy(float)).all(),'nonfinite targets/scores')
    check((pred.target_end_date > pred.date).all(),'target_end_date must follow signal date')
    check((pred.target_end_date <= pd.Timestamp('2025-12-31')).all(),'forward outcomes extend past development end')
    check((pred.train_end < pred.date).all(),'training end must precede test date')
    check((pred.groupby('date').ticker.nunique()==25).all(),'prediction date with incomplete 25-stock universe')
    # An exact match by ticker/date must preserve OOS scores, not just similar values.
    merged=vector[KEYS+FEATURES].merge(pred,on=KEYS,how='left',validate='one_to_one',indicator=True,suffixes=('','_oos'))
    check(merged['_merge'].eq('both').all(),'vector contains rows without OOS predictions')
    check(np.allclose(merged.score_lightgbm,merged.score_lightgbm_oos,rtol=1e-12,atol=1e-14),
          'LightGBM score differs between vector and OOS file')
    # Independently reproduce median-based labels over the FULL 25-stock OOS universe.
    full=pred.copy()
    by=full.groupby('date',sort=False)
    pm=by.score_lightgbm.transform('median')
    am=by.future_5d.transform('median')
    predtie=full.score_lightgbm.eq(pm)
    actualtie=full.future_5d.eq(am)
    recomputed=(full.score_lightgbm.gt(pm)==full.future_5d.gt(am)).astype(float)
    recomputed.loc[predtie|actualtie]=np.nan
    original=pd.to_numeric(full.judge_correct,errors='coerce')
    mismatched=~((original.isna()&recomputed.isna()) | (original.eq(recomputed)))
    check(not mismatched.any(),f'{mismatched.sum()} existing judge_correct labels disagree with independent recomputation')
    full['recomputed_correct']=recomputed
    full['predicted_median_tie']=predtie
    full['realized_median_tie']=actualtie
    labeled=merged.drop(columns=['_merge','score_lightgbm_oos','judge_correct']).merge(
        full[KEYS+['recomputed_correct','predicted_median_tie','realized_median_tie']],
        on=KEYS,validate='one_to_one')
    labeled=labeled.rename(columns={'recomputed_correct':'judge_correct'})
    check(labeled['judge_correct'].notna().any(),'no eligible judge labels')
    # Source coverage: list exactly which context dates are not forecasted.
    unmatch=context.merge(pred[KEYS],on=KEYS,how='left',indicator=True)
    unmatch=unmatch.loc[unmatch._merge.eq('left_only'),KEYS].sort_values(KEYS)
    details=full.assign(year=full.date.dt.year)
    summary_by_year=details.groupby('year').agg(
        n=('ticker','size'),missing_label=('judge_correct',lambda x:int(x.isna().sum())),
        predicted_median_ties=('predicted_median_tie','sum'),realized_median_ties=('realized_median_tie','sum'))
    summary_by_year['missing_rate']=summary_by_year.missing_label/summary_by_year.n
    missing_pred=int(predtie.sum()); missing_actual=int(actualtie.sum()); overlap=int((predtie&actualtie).sum())
    audit={
        'context_rows':len(context),'oos_rows':len(pred),'vector_rows':len(vector),
        'missing_context_dates':unmatch.date.dt.strftime('%Y-%m-%d').value_counts().sort_index().to_dict(),
        'unmatched_context_rows':len(unmatch),'matched_rows':len(labeled),
        'label_mismatches':int(mismatched.sum()),
        'oos_missing_labels':int(original.isna().sum()),
        'oos_missing_label_fraction':float(original.isna().mean()),
        'predicted_median_tie_rows':missing_pred,
        'realized_median_tie_rows':missing_actual,
        'both_tie_rows':overlap,
        'union_tie_rows':int((predtie|actualtie).sum()),
        'matched_missing_labels':int(labeled.judge_correct.isna().sum()),
        'matched_eligible_labels':int(labeled.judge_correct.notna().sum()),
        'full_day_rank_required':True,
        'feature_columns':FEATURES,
        'labels_are_not_features':True,
        'caveats':[
            'After-close data availability is an upstream assumption, not proven by CSVs.',
            'Original context uses an equal-weight fixed 25-stock market proxy, not S&P 500.',
            'Adjusted historical prices can be retrospectively revised; point-in-time vintage not verified.',
            'Original 25-stock selection may have survivorship bias.',
            'This audit validates the existing median-correctness definition; it does not prove that this is the best reliability target.',
            '2025 has been examined repeatedly and is exploratory, not an untouched holdout.',
        ]
    }
    args.out_dir.mkdir(parents=True,exist_ok=True)
    # Retain the full matched population including missing labels; judge stage must filter targets explicitly.
    labeled.sort_values(KEYS).to_csv(args.out_dir/'lightgbm_judge_joined_all.csv',index=False)
    labeled.loc[labeled.judge_correct.notna()].sort_values(KEYS).to_csv(args.out_dir/'lightgbm_judge_labeled.csv',index=False)
    unmatch.to_csv(args.out_dir/'unmatched_context_rows.csv',index=False)
    summary_by_year.to_csv(args.out_dir/'label_coverage_by_year.csv')
    (args.out_dir/'audit_report.json').write_text(json.dumps(audit,indent=2,default=int)+'\n')
    print(json.dumps({k:audit[k] for k in ['unmatched_context_rows','missing_context_dates','matched_rows',
        'label_mismatches','oos_missing_labels','predicted_median_tie_rows','realized_median_tie_rows',
        'both_tie_rows','union_tie_rows','matched_missing_labels','matched_eligible_labels']},indent=2))
    print('\nWrote audit to',args.out_dir.resolve())

if __name__=='__main__':
    main()
