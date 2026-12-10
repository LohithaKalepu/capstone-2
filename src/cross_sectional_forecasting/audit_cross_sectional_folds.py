#!/usr/bin/env python3
"""Audit score collapse and tie-related label coverage. Does not modify predictions."""
import argparse
from pathlib import Path
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--output-dir', default='results/forecasting/audit')
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.predictions, parse_dates=['date'])
    required = {'ticker', 'date', 'fold_id', 'score_xgb', 'judge_correct'}
    if required - set(df):
        raise ValueError(f'Missing required columns: {sorted(required - set(df))}')
    if df.duplicated(['ticker', 'date']).any():
        raise ValueError('Duplicate ticker/date observations')
    by_date = df.groupby(['fold_id', 'date'], observed=True).agg(
        stocks=('ticker', 'nunique'), distinct_scores=('score_xgb', 'nunique'),
        missing_labels=('judge_correct', lambda v: v.isna().sum()),
        minimum_score=('score_xgb', 'min'), maximum_score=('score_xgb', 'max')).reset_index()
    by_date['has_ties'] = by_date['distinct_scores'] < by_date['stocks']
    by_date['collapsed_day'] = by_date['distinct_scores'] <= 5
    by_date.to_csv(out/'daily_score_resolution.csv', index=False)
    by_fold = df.groupby('fold_id', observed=True).agg(
        start=('date','min'), end=('date','max'), rows=('ticker','size'),
        distinct_month_scores=('score_xgb','nunique'),
        minimum_score=('score_xgb','min'), maximum_score=('score_xgb','max'),
        missing_labels=('judge_correct',lambda v:v.isna().sum())).reset_index()
    day_summary = by_date.groupby('fold_id', observed=True).agg(
        avg_daily_distinct=('distinct_scores','mean'),
        share_days_with_ties=('has_ties','mean'),
        share_days_with_5_or_fewer=('collapsed_day','mean')).reset_index()
    by_fold = by_fold.merge(day_summary,on='fold_id',validate='one_to_one')
    by_fold['missing_label_rate'] = by_fold['missing_labels']/by_fold['rows']
    by_fold['review_priority'] = by_fold['distinct_month_scores'].le(5).map({True:'HIGH',False:'NORMAL'})
    by_fold.sort_values(['distinct_month_scores','fold_id']).to_csv(out/'fold_score_resolution.csv',index=False)
    print('Total rows:',len(df))
    print('Monthly folds:',len(by_fold))
    print('Folds with <=5 unique scores in entire month:',int(by_fold.distinct_month_scores.le(5).sum()))
    print('Observations in those folds:',int(by_fold.loc[by_fold.distinct_month_scores.le(5),'rows'].sum()))
    print('Dates with <=5 unique scores:',int(by_date.collapsed_day.sum()),'/',len(by_date))
    print('Missing judge labels:',int(df.judge_correct.isna().sum()),'/',len(df))
    print('\nWorst 10 folds:')
    print(by_fold.sort_values('distinct_month_scores')[['fold_id','start','distinct_month_scores','avg_daily_distinct','missing_label_rate']].head(10).to_string(index=False))
    print('\nSaved:',out.resolve())

if __name__=='__main__':
    main()
