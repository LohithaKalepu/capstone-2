#!/usr/bin/env python3
"""Build 16 causal features at the close of each supplied prediction date.

Requires numpy and pandas. No model training, network access, labels, or fitted
scalers are used. See README.md for the forecast-origin and provenance limits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["ticker", "date"]
MODELS = ["XGBoost", "CNN_LSTM", "TFT"]
REGIMES = ["trend_regime", "volatility_regime", "correlation_regime", "drawdown_regime"]
MARKET = ["market_return_1d", "market_return_5d", "market_return_20d",
          "market_volatility_20d", "market_breadth"]
STATE = ["ensemble_predicted_return", "prediction_dispersion", "direction_agreement",
         "stock_return_1d", "stock_return_5d", "stock_return_20d", "stock_volatility_20d"]
FEATURES = REGIMES + MARKET + STATE


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_inputs(price_path, ml_path, dl_path):
    # Explicit allowlists: target columns are never read by this builder.
    prices = pd.read_csv(price_path, usecols=KEYS + ["adj_close"], parse_dates=["date"])
    predictions = pd.concat([
        pd.read_csv(p, usecols=KEYS + ["model", "y_pred"], parse_dates=["date"])
        for p in [ml_path, dl_path]
    ], ignore_index=True)
    require(not prices[KEYS].isna().any().any(), "Missing price keys")
    require(not prices.duplicated(KEYS).any(), "Duplicate price keys")
    require(not predictions[KEYS + ["model"]].isna().any().any(), "Missing prediction keys")
    require(not predictions.duplicated(KEYS + ["model"]).any(), "Duplicate model predictions")
    require(set(predictions.model) == set(MODELS), "Unexpected or missing prediction models")
    require(np.isfinite(prices.adj_close).all() and (prices.adj_close > 0).all(),
            "Prices must be positive and finite")
    require(np.isfinite(predictions.y_pred).all(), "Nonfinite model prediction")
    return prices.sort_values(KEYS), predictions.sort_values(KEYS + ["model"])


def trailing_regime(series):
    """Thresholds on t use 252 complete observations ending on t-1."""
    history = series.shift(1).rolling(252, min_periods=252)
    q30, q70 = history.quantile(0.30), history.quantile(0.70)
    result = pd.Series(pd.NA, index=series.index, dtype="string")
    valid = series.notna() & q30.notna() & q70.notna()
    result.loc[valid] = "Normal"
    result.loc[valid & (series < q30)] = "Low"
    result.loc[valid & (series > q70)] = "High"
    return result, q30, q70


def build_history(prices, tickers):
    price = prices.pivot(index="date", columns="ticker", values="adj_close")
    require(set(price.columns) == set(tickers), "Price/prediction universes differ")
    price = price.reindex(columns=tickers).sort_index()
    require(not price.isna().any().any(), "Incomplete price panel; no imputation is allowed")
    r1 = price.pct_change(1, fill_method=None)
    r5 = price.pct_change(5, fill_method=None)
    r20 = price.pct_change(20, fill_method=None)
    vol = r1.rolling(20, min_periods=20).std(ddof=1) * np.sqrt(252)
    stock = pd.concat({
        "stock_return_1d": r1.stack(),
        "stock_return_5d": r5.stack(),
        "stock_return_20d": r20.stack(),
        "stock_volatility_20d": vol.stack(),
    }, axis=1).reset_index()

    # Daily rebalanced equal-weight return basket; never average raw prices.
    market = pd.DataFrame(index=price.index)
    market.index.name = "date"
    mr = r1.mean(axis=1).where(r1.notna().all(axis=1))
    market["market_return_1d"] = mr
    index = (1 + mr.fillna(0)).cumprod()
    for n in [5, 20]:
        market[f"market_return_{n}d"] = index.pct_change(n, fill_method=None)
    market["market_volatility_20d"] = mr.rolling(20, min_periods=20).std(ddof=1) * np.sqrt(252)
    market["market_breadth"] = (r1 > 0).mean(axis=1).where(r1.notna().all(axis=1))

    sma50 = index.rolling(50, min_periods=50).mean()
    sma200 = index.rolling(200, min_periods=200).mean()
    trend = pd.Series(pd.NA, index=index.index, dtype="string")
    trend.loc[sma200.notna()] = "Neutral"
    trend.loc[(index > sma50) & (sma50 > sma200)] = "Bull"
    trend.loc[(index < sma50) & (sma50 < sma200)] = "Bear"
    market["trend_regime"] = trend

    # Each pair uses precisely the same trailing 20 trading observations.
    corr = r1.rolling(20, min_periods=20).corr()
    corr_values = corr.to_numpy().reshape(len(r1), len(tickers), len(tickers))
    upper = np.triu_indices(len(tickers), k=1)
    avg_corr = pd.Series(corr_values[:, upper[0], upper[1]].mean(axis=1), index=r1.index)
    market["volatility_regime"], v30, v70 = trailing_regime(market.market_volatility_20d)
    market["correlation_regime"], c30, c70 = trailing_regime(avg_corr)

    drawdown = index / index.rolling(252, min_periods=252).max() - 1
    stress = pd.Series(pd.NA, index=index.index, dtype="string")
    stress.loc[drawdown.notna()] = "Normal"
    stress.loc[drawdown < -0.05] = "Pullback"
    stress.loc[drawdown < -0.10] = "Stress"
    market["drawdown_regime"] = stress
    diagnostics = pd.DataFrame({
        "market_index": index, "sma50": sma50, "sma200": sma200,
        "average_correlation_20d": avg_corr, "drawdown_252d": drawdown,
        "volatility_q30_prior252": v30, "volatility_q70_prior252": v70,
        "correlation_q30_prior252": c30, "correlation_q70_prior252": c70,
        "threshold_history_end": pd.Series(index.index, index=index.index).shift(1),
    })
    return stock, market.reset_index(), diagnostics


def build_vector(prices, predictions):
    wide = predictions.pivot(index=KEYS, columns="model", values="y_pred").reindex(columns=MODELS)
    require(not wide.isna().any().any(), "Every ticker/date must have all three model predictions")
    tickers = sorted(wide.index.get_level_values("ticker").unique())
    stock, market, diagnostics = build_history(prices, tickers)
    state = pd.DataFrame(index=wide.index)
    state["ensemble_predicted_return"] = wide.mean(axis=1)
    state["prediction_dispersion"] = wide.std(axis=1, ddof=1)
    state["direction_agreement"] = np.sign(wide).eq(
        np.sign(state.ensemble_predicted_return), axis=0).mean(axis=1)
    out = state.reset_index().merge(stock, on=KEYS, how="left", validate="one_to_one")
    out = out.merge(market, on="date", how="left", validate="many_to_one")
    out = out[KEYS + FEATURES].sort_values(["date", "ticker"]).reset_index(drop=True)
    require(len(out) == len(wide), "Unexpected coverage change")
    require(not out[FEATURES].isna().any().any(), "Insufficient historical warm-up or missing features")
    require(np.isfinite(out[MARKET + STATE].to_numpy()).all(), "Nonfinite numeric feature")
    require(not out.duplicated(KEYS).any(), "Duplicate output keys")
    require(set(map(tuple, out[KEYS].to_numpy())) == set(wide.index), "Output key mismatch")
    return out, diagnostics


def verify_causality(prices, predictions, full):
    """Future truncation + price mutation must leave historical outputs unchanged."""
    dates = full.date.drop_duplicates().sort_values().to_numpy()
    cutoffs = sorted(set(pd.Timestamp(dates[i]) for i in [0, len(dates)//2, len(dates)-2]))
    results = []
    for cutoff in cutoffs:
        prefix, _ = build_vector(prices.loc[prices.date <= cutoff],
                                 predictions.loc[predictions.date <= cutoff])
        expected = full.loc[full.date <= cutoff].reset_index(drop=True)
        pd.testing.assert_frame_equal(prefix, expected, check_exact=False, rtol=1e-11, atol=1e-12)
        results.append({"cutoff": str(cutoff.date()), "prefix_rows": len(prefix), "passed": True})
    cutoff = cutoffs[1]
    changed = prices.copy()
    mask = changed.date > cutoff
    changed.loc[mask, "adj_close"] *= np.linspace(0.5, 3.0, int(mask.sum()))
    # No changes to the supplied prediction features on/before the cutoff.
    mutated, _ = build_vector(changed, predictions)
    pd.testing.assert_frame_equal(full.loc[full.date <= cutoff], mutated.loc[mutated.date <= cutoff],
                                  check_exact=False, rtol=1e-11, atol=1e-12)
    return {"prefix_tests": results, "future_price_mutation_test_passed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, required=True)
    parser.add_argument("--ml", type=Path, required=True)
    parser.add_argument("--dl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("condition_vector_output"))
    parser.add_argument("--expected-rows", type=int, default=43975)
    parser.add_argument("--expected-tickers", type=int, default=25)
    parser.add_argument("--verify-causality", action="store_true")
    args = parser.parse_args()
    prices, predictions = load_inputs(args.prices, args.ml, args.dl)
    result, diagnostics = build_vector(prices, predictions)
    require(len(result) == args.expected_rows, "Output row count differs from --expected-rows")
    require(result.ticker.nunique() == args.expected_tickers, "Unexpected ticker count")
    check = verify_causality(prices, predictions, result) if args.verify_causality else {"run": False}
    counts = result.groupby("ticker").agg(rows=("date", "size"), start=("date", "min"), end=("date", "max"))
    daily_counts = result.groupby("date").ticker.nunique()
    require((daily_counts == args.expected_tickers).all(), "Incomplete date coverage")
    d = diagnostics.loc[result.date.unique()]
    require((d.threshold_history_end < d.index).all(), "Regime threshold includes forecast-origin date")
    audit = {
        "rows": len(result), "columns": len(result.columns), "input_features": len(FEATURES),
        "identifiers": KEYS, "features": FEATURES,
        "tickers": sorted(result.ticker.unique()), "ticker_count": result.ticker.nunique(),
        "unique_dates": result.date.nunique(), "first_date": str(result.date.min().date()),
        "last_date": str(result.date.max().date()), "duplicate_keys": int(result.duplicated(KEYS).sum()),
        "missing_feature_cells": int(result[FEATURES].isna().sum().sum()),
        "all_prediction_keys_retained": True, "complete_ticker_coverage_each_date": True,
        "labels_read_by_builder": False, "fitted_scaler": None,
        "threshold_window": "Previous 252 trading observations; excludes current date",
        "forecast_origin": "After close on date t, predicting adjusted close return t to next trading day",
        "upstream_predictions_certified_leakage_free": False,
        "historical_features_causality_checks": check,
        "per_year_rows": {str(y): int(n) for y,n in result.groupby(result.date.dt.year).size().items()},
        "per_ticker_rows": {str(t): int(n) for t,n in counts.rows.items()},
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in [args.prices, args.ml, args.dl]},
        "versions": {"numpy": np.__version__, "pandas": pd.__version__},
        "limitations": [
            "Forecast origin is an explicit after-close convention, not a verified export timestamp.",
            "OOS provenance of supplied predictions cannot be certified from CSVs.",
            "Market proxy uses the fixed supplied 25-stock universe; historical selection bias remains.",
            "Historical adjusted prices are not a point-in-time data-vintage archive.",
        ],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out_dir / "condition_vector.csv", index=False, float_format="%.17g", date_format="%Y-%m-%d")
    (args.out_dir / "validation_report.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({k:audit[k] for k in ["rows", "columns", "input_features", "ticker_count", "unique_dates", "first_date", "last_date", "missing_feature_cells"]}, indent=2))


if __name__ == "__main__":
    main()
