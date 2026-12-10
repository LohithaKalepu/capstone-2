#!/usr/bin/env python3
"""Frozen cross-sectional forecast: tie and confidence diagnostic.
Read-only source; does not retrain, relabel, or touch 2026.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",default='results/forecasting/xgboost_original/frozen_v1/forecasts_full_2015_2025.csv')
    ap.add_argument("--output",default='results/forecasting/xgboost_original/confidence_diagnostic')
    a=ap.parse_args()
    out=Path(a.output)
    out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(a.input,parse_dates=["date"])
    cols={"ticker","date","score_xgb","judge_correct"}
    if missing:=cols-set(df.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if not df["date"].between("2015-01-01","2025-12-31").all():
        raise ValueError("Input outside development 2015–2025; 2026 holdout must remain untouched.")
    if df.duplicated(["ticker","date"]).any(): raise ValueError("Duplicate ticker-date rows")
    df["score_xgb"]=pd.to_numeric(df["score_xgb"],errors="coerce")
    df["judge_correct"]=pd.to_numeric(df["judge_correct"],errors="coerce")
    if df["score_xgb"].isna().any(): raise ValueError("Null forecast score")

    grp=df.groupby("date",sort=True)
    df["median_score"]=grp["score_xgb"].transform("median")
    df["distance_to_median"]=(df["score_xgb"]-df["median_score"]).abs()
    df["pred_median_tie"]=df["distance_to_median"].eq(0)
    # Rank position, using mean ranks for ties; values 0..1
    df["pct_rank"]=grp["score_xgb"].rank(pct=True,method="average")
    df["rank_extremity"]=(df["pct_rank"]-0.5).abs()
    df["year"]=df["date"].dt.year

    daily=grp.agg(n_stocks=("ticker","nunique"),
                  distinct_scores=("score_xgb","nunique"),
                  min_score=("score_xgb","min"),
                  max_score=("score_xgb","max"),
                  score_std=("score_xgb","std"))
    daily["median_tied_stocks"]=df.groupby("date")["pred_median_tie"].sum()
    daily["median_tie_frac"]=daily["median_tied_stocks"]/daily["n_stocks"]
    daily["year"]=daily.index.year
    daily["all_scores_equal"]=daily["distinct_scores"].eq(1)
    daily["majority_at_median"]=daily["median_tied_stocks"]>=np.ceil(daily["n_stocks"]/2)
    annual=daily.groupby("year").agg(
        days=("n_stocks","size"),mean_distinct_scores=("distinct_scores","mean"),
        median_distinct_scores=("distinct_scores","median"),
        mean_tie_frac=("median_tie_frac","mean"),
        days_majority_tied=("majority_at_median","sum"),
        days_all_equal=("all_scores_equal","sum"),
    )
    annual["eligible_rows"]=df.groupby("year")["judge_correct"].count()
    annual["total_rows"]=df.groupby("year").size()
    annual["label_coverage"]=annual["eligible_rows"]/annual["total_rows"]

    by_ticker=df.groupby("ticker").agg(
        total_rows=("date","size"),median_ties=("pred_median_tie","sum"),
        valid_labels=("judge_correct","count"),
        eligible_accuracy=("judge_correct","mean"))
    by_ticker["median_tie_frac"]=by_ticker.median_ties/by_ticker.total_rows
    by_ticker["label_coverage"]=by_ticker.valid_labels/by_ticker.total_rows

    # Dataset-wide diagnostic: define quintile cut points on training-only
    # eligible rows, and apply unchanged to validation/test.
    eligible=df[df["judge_correct"].notna()].copy()
    if "judge_split" not in eligible:
        eligible["judge_split"]=np.select([
            eligible.date.dt.year<=2022,
            eligible.date.dt.year==2023,
            eligible.date.dt.year>=2024
        ],["train","validation","test"],default="unknown")
    else:
        eligible["judge_split"]=eligible["judge_split"].astype(str)
    train=eligible[eligible.judge_split.eq("train")]
    if train.empty: raise ValueError("No train rows for bin boundaries")
    q=np.quantile(train.distance_to_median,[0,.2,.4,.6,.8,1])
    # Duplicate cutpoints signal insufficient forecast resolution; cannot
    # force five distinct amplitude bins without changing the meaning.
    edges=np.unique(np.concatenate(([-np.inf],q[1:-1],[np.inf])))
    eligible["distance_bin"]=pd.cut(eligible.distance_to_median,bins=edges,labels=False,include_lowest=True)+1
    summary=eligible.groupby(["judge_split","distance_bin"],observed=True).agg(
        n=("judge_correct","size"),correctness=("judge_correct","mean"),
        avg_distance=("distance_to_median","mean"),
        avg_rank_extremity=("rank_extremity","mean")).reset_index()
    rank_q=eligible[eligible.judge_split.eq("test")].copy()
    rank_q["extremity_bin"]=pd.qcut(rank_q.rank_extremity.rank(method="first"),5,labels=False)+1
    rank_summary=rank_q.groupby("extremity_bin").agg(
        n=("judge_correct","size"),correctness=("judge_correct","mean"),
        avg_extremity=("rank_extremity","mean")).reset_index()

    daily.to_csv(out/"daily_score_resolution.csv")
    annual.to_csv(out/"annual_tie_summary.csv")
    by_ticker.to_csv(out/"ticker_tie_summary.csv")
    summary.to_csv(out/"distance_confidence_by_split.csv",index=False)
    rank_summary.to_csv(out/"test_rank_extremity_quintiles.csv",index=False)
    # Candidate predictors for later judge. Export all original rows rather than
    # filtering out ties, and DO NOT use realized outcomes in these new features.
    df.drop(columns=["year"]).to_csv(out/"forecasts_with_confidence_features.csv",index=False)

    print("\nANNUAL TIE SUMMARY")
    print(annual.round(4).to_string())
    print("\nSCORE RESOLUTION OVER ALL DATES")
    print(daily[["distinct_scores","median_tie_frac"]].describe().round(4).to_string())
    print("\nTRAIN-DERIVED DISTANCE BIN EDGES:",edges.tolist())
    print("\nDISTANCE CONFIDENCE BY SPLIT")
    print(summary.round(6).to_string(index=False))
    print("\nTEST RANK EXTREMITY QUINTILES")
    print(rank_summary.round(6).to_string(index=False))
    print("\nOutputs:",out.resolve())

if __name__=="__main__":
    main()
