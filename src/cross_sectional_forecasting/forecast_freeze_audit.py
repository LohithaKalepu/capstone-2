#!/usr/bin/env python3
"""Read-only audit of frozen 5-day cross-sectional OOS forecasts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

H = 5
FACTORS = ["score_xgb", "reversal_5d", "momentum_12_1", "low_volatility"]


def hac(mean_series, lag=5):
    z = np.asarray(mean_series, float)
    z = z[np.isfinite(z)]
    n = len(z)
    if n < lag + 3:
        return {"mean": None, "se": None, "t": None, "n": n}
    c = z - z.mean()
    long_var = np.dot(c, c) / n
    for j in range(1, min(lag, n - 1) + 1):
        long_var += 2 * (1 - j / (lag + 1)) * np.dot(c[j:], c[:-j]) / n
    se = float(np.sqrt(max(long_var, 0) / n))
    return {"mean": float(z.mean()), "se": se,
            "t": float(z.mean() / se) if se > 0 else None, "n": n}


def run(args):
    path = Path(args.output_dir)
    path.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(args.predictions, parse_dates=["date", "target_end_date", "train_end"])
    src = pd.read_csv(args.data, parse_dates=["date"])
    errors, cautions = [], []
    required = {"ticker", "date", "target_end_date", "fold_id", "train_end",
                "future_5d", "excess_true", "score_xgb", "pred_above_median",
                "actual_above_median", "judge_correct", *FACTORS}
    missing = required - set(p.columns)
    if missing:
        raise ValueError(f"Prediction columns missing: {sorted(missing)}")
    if not {"ticker", "date", "simple_return"}.issubset(src.columns):
        raise ValueError("Source must contain ticker, date and simple_return")
    if p.duplicated(["ticker", "date"]).any():
        errors.append("Duplicate OOS ticker/date keys")
    if src.duplicated(["ticker", "date"]).any():
        errors.append("Duplicate source ticker/date keys")
    if p["date"].max() > pd.Timestamp("2025-12-31"):
        errors.append("Development predictions include dates after 2025")
    if p["target_end_date"].max() > pd.Timestamp("2025-12-31"):
        errors.append("Development targets mature after 2025")
    if (p["target_end_date"] <= p["date"]).any():
        errors.append("Invalid target maturity dates")
    if (p["train_end"] >= p["date"]).any():
        errors.append("Train end not before signal date")
    if p["score_xgb"].isna().any():
        errors.append("Missing XGBoost scores")

    # Reconstruct targets using the complete, unfiltered source time series.
    src = src.sort_values(["ticker", "date"]).copy()
    grp = src.groupby("ticker", sort=False)
    f = [grp["simple_return"].shift(-k) for k in range(1, H+1)]
    mat = np.column_stack([x.to_numpy(float) for x in f])
    valid = np.isfinite(mat).all(axis=1) & (mat > -1).all(axis=1)
    src["recomputed_future"] = np.where(valid, np.prod(1 + mat, axis=1) - 1, np.nan)
    src["recomputed_end"] = grp["date"].shift(-H)
    src["recomputed_excess"] = (src["recomputed_future"]
                                - src.groupby("date")["recomputed_future"].transform("mean"))
    src["recomputed_median"] = src.groupby("date")["recomputed_future"].transform("median")
    z = p.merge(src[["ticker", "date", "recomputed_future", "recomputed_end",
                     "recomputed_excess", "recomputed_median"]],
                on=["ticker", "date"], how="left", validate="one_to_one")
    if z["recomputed_future"].isna().any():
        errors.append("Missing matching valid future return in source data")
    diff_future = (z["future_5d"] - z["recomputed_future"]).abs()
    diff_excess = (z["excess_true"] - z["recomputed_excess"]).abs()
    if diff_future.max() > 1e-6:
        errors.append(f"Future-return discrepancy max={diff_future.max():.8g}")
    if diff_excess.max() > 1e-6:
        errors.append(f"Excess-return discrepancy max={diff_excess.max():.8g}")
    if not (z["target_end_date"].eq(z["recomputed_end"])).all():
        errors.append("Target maturity date inconsistent with 5-row shift")
    # The stored labels use daily median of predictions and realized returns.
    pred_med = z.groupby("date")["score_xgb"].transform("median")
    pred_side = z["score_xgb"] > pred_med
    real_side = z["future_5d"] > z["recomputed_median"]
    predicted_tie = z["score_xgb"].eq(pred_med)
    actual_tie = z["future_5d"].eq(z["recomputed_median"])
    label = pred_side.eq(real_side).astype(float)
    label[predicted_tie | actual_tie] = np.nan
    if (z["pred_above_median"].astype(bool) != pred_side).any():
        errors.append("Predicted above-median labels inconsistent")
    if (z["actual_above_median"].astype(bool) != real_side).any():
        errors.append("Actual above-median labels inconsistent")
    if not np.allclose(z["judge_correct"].to_numpy(float),
                       label.to_numpy(float), equal_nan=True):
        errors.append("Judge correctness labels inconsistent with median/tie rule")
    if z["date"].min() < pd.Timestamp("2015-01-01"):
        cautions.append("Forecast file includes evaluation observations before 2015; limiting analysis to 2015+")
    dev = z.loc[z.date.between("2015-01-01", "2025-12-31")].copy()
    counts = dev.groupby("date")["ticker"].nunique()
    if (counts < 20).any():
        cautions.append("Some dates have fewer than 20 stocks")
    if (counts != 25).any():
        cautions.append("Not every evaluation date has 25 stocks; report sample selection")

    daily = []
    for dt, g in dev.groupby("date"):
        if g["ticker"].nunique() < 20:
            continue
        for name in FACTORS:
            a = g[[name, "future_5d"]].dropna()
            if len(a) >= 20 and a[name].nunique() > 1 and a.future_5d.nunique() > 1:
                ic = a[name].corr(a.future_5d, method="spearman")
                if np.isfinite(ic):
                    daily.append({"date": dt, "factor": name, "ic": float(ic)})
    ic_df = pd.DataFrame(daily)
    if ic_df.empty:
        raise RuntimeError("No daily IC values generated")
    wide = ic_df.pivot(index="date", columns="factor", values="ic")
    comparisons = []
    for name in FACTORS:
        a = wide[name].dropna()
        st = hac(a)
        st.update({"factor": name, "positive_years": int((a.groupby(a.index.year).mean() > 0).sum())})
        comparisons.append(st)
    paired = []
    for name in FACTORS[1:]:
        aligned = wide[["score_xgb", name]].dropna()
        st = hac(aligned["score_xgb"] - aligned[name])
        st.update({"comparison": f"score_xgb minus {name}"})
        paired.append(st)

    # Residualize cross-sectionally, each day, using only contemporaneous
    # forecast and historical momentum scores. This is a diagnostic, not a
    # newly trained or deployable forecast model.
    residual = []
    for dt, g in dev.groupby("date"):
        a = g[["score_xgb", "momentum_12_1", "future_5d"]].dropna()
        if len(a) < 20:
            continue
        x = a["momentum_12_1"].to_numpy(float)
        y = a["score_xgb"].to_numpy(float)
        if np.std(x) == 0:
            continue
        design = np.column_stack([np.ones(len(x)), x])
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        resid = y - design @ beta
        if np.std(resid) > 0:
            residual.append({"date": dt, "ic": pd.Series(resid).corr(
                pd.Series(a.future_5d.to_numpy(float)), method="spearman")})
    residual_stat = hac(pd.DataFrame(residual)["ic"]) if residual else {}

    # Replicate original fixed-cost cohort convention; only use fully populated
    # 25-stock dates and every fifth eligible date.
    eligible = dev.loc[dev.date.isin(counts[counts == 25].index)]
    chosen = sorted(eligible.date.unique())[::H]
    cohort = []
    for dt in chosen:
        g = eligible.loc[eligible.date.eq(dt)].sort_values(["score_xgb", "ticker"])
        if len(g) != 25 or g.score_xgb.isna().any():
            continue
        gross = float(g.tail(5).future_5d.mean() - g.head(5).future_5d.mean())
        cohort.append({"date": dt, "gross": gross})
    cohort_df = pd.DataFrame(cohort)
    gross_se = float(cohort_df.gross.std(ddof=1) / np.sqrt(len(cohort_df))) if len(cohort_df)>1 else None
    # These are bp per traded side, times 4 sides of a long/short roundtrip.
    cost_grid = [0, 5, 10, 20]
    costs = [{"bps_per_traded_side": bps,
              "roundtrip_bps": 4*bps,
              "net_mean_5d": float(cohort_df.gross.mean() - 4*bps/10000),
              "gross_mean_5d": float(cohort_df.gross.mean())}
             for bps in cost_grid]

    # Turnover-aware diagnostic: date-to-date target weights. Does not model
    # actual trade execution, drift or short financing.
    rebals = []
    prev = {}
    for dt in chosen:
        g = eligible.loc[eligible.date.eq(dt)].sort_values(["score_xgb", "ticker"])
        if len(g) != 25:
            continue
        current = {t: 0.2 for t in g.tail(5).ticker}
        current.update({t: -0.2 for t in g.head(5).ticker})
        turnover = sum(abs(current.get(t,0)-prev.get(t,0)) for t in set(current)|set(prev))
        rebals.append({"date": dt, "traded_notional": turnover})
        prev = current
    # Include terminal liquidation for complete backtest cost.
    if rebals:
        rebals[-1]["terminal_liquidation_notional"] = 2.0
    turnover_summary = {
        "mean_rebalance_traded_notional": float(np.mean([r["traded_notional"] for r in rebals])) if rebals else None,
        "terminal_liquidation_notional": 2.0 if rebals else None
    }

    summary = {"status": "FAIL" if errors else "PASS_WITH_MANUAL_CHECKS",
               "errors": errors, "cautions": cautions,
               "prediction_start": str(dev.date.min().date()),
               "prediction_end": str(dev.date.max().date()),
               "rows": int(len(dev)), "dates": int(dev.date.nunique()),
               "max_future_difference": float(diff_future.max()),
               "max_excess_difference": float(diff_excess.max()),
               "n_judge_labels": int(dev.judge_correct.notna().sum()),
               "judge_correctness": float(dev.judge_correct.mean()),
               "factor_ic": comparisons, "paired_hac_ic_differences": paired,
               "momentum_residual_ic": residual_stat,
               "cohorts": int(len(cohort_df)),
               "gross_cohort_mean": float(cohort_df.gross.mean()),
               "gross_cohort_se": gross_se,
               "gross_cohort_t_naive": float(cohort_df.gross.mean()/gross_se) if gross_se and gross_se>0 else None,
               "fixed_cost_sensitivity": costs,
               "approx_turnover": turnover_summary,
               "manual_checks": [
                   "Inspect upstream adjusted-price convention and corporate actions",
                   "Inspect timestamp provenance of every input feature, especially market-relative features",
                   "Verify universe membership at historical dates and survivorship exposure",
                   "Verify each fold's train/validation label maturity and source-code hash",
                   "No 2026 holdout evaluation"
               ]}
    (path / "audit_summary.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(comparisons).to_csv(path / "factor_ic.csv", index=False)
    pd.DataFrame(paired).to_csv(path / "paired_hac.csv", index=False)
    pd.DataFrame(costs).to_csv(path / "cost_sensitivity.csv", index=False)
    print(json.dumps(summary, indent=2))
    print(f"\nAudit saved in {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default='results/forecasting/xgboost_original/cross_sectional_dev_2015_2025.csv')
    ap.add_argument("--data", default='data/processed/engineered_stock_long.csv')
    ap.add_argument("--output-dir", default='results/forecasting/xgboost_original/freeze_audit')
    run(ap.parse_args())
