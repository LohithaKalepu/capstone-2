#!/usr/bin/env python3
"""Capstone II | Build a LightGBM cross-sectional reliability feature vector.

Reuses the 13 historical market/regime/stock features produced by Dhruv's
build_condition_vector.py, and replaces its three absolute-return ensemble
features with three features derived from the CROSS-SECTIONAL OOS LightGBM score:

    score_lightgbm          : OOS cross-sectional prediction score
    prediction_distance: abs(score_lightgbm - same-date median score)
    rank_extremity     : 2 * abs(midrank_percentile - 0.5), in [0, 1]

The new forecast features use ONLY scores for stocks on the same forecast date.
They do not use realized forward returns or correctness labels.

CAUSALITY / PROVENANCE BOUNDARIES:
- The input context CSV must already have been constructed with only information
  available at the prediction timestamp (after the close on date t).
- The OOS forecast scores must truly be walk-forward predictions available on t.
- This script cannot independently certify those upstream properties.
- The date's full stock universe must be available when ranking scores.
- The 25-stock market proxy is NOT the S&P 500.

Example:
    python build_cross_sectional_vector.py \
      --context condition_vector.csv \
      --predictions lightgbm_oos_predictions.csv \
      --out-dir lightgbm_vector_output

Dependencies: numpy, pandas. No network access or model fitting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["ticker", "date"]
REGIMES = ["trend_regime", "volatility_regime", "correlation_regime", "drawdown_regime"]
MARKET = [
    "market_return_1d", "market_return_5d", "market_return_20d",
    "market_volatility_20d", "market_breadth",
]
STOCK = [
    "stock_return_1d", "stock_return_5d",
    "stock_return_20d", "stock_volatility_20d",
]
CONTEXT_FEATURES = REGIMES + MARKET + STOCK  # 13 features
FORECAST_FEATURES = ["score_lightgbm", "prediction_distance", "rank_extremity"]
ALL_FEATURES = CONTEXT_FEATURES + FORECAST_FEATURES  # 16 features


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_context(path: Path) -> pd.DataFrame:
    # Explicit allowlist: drops the three OLD absolute-return ensemble features.
    frame = pd.read_csv(path, usecols=KEYS + CONTEXT_FEATURES, parse_dates=["date"])
    frame["ticker"] = frame["ticker"].astype("string").str.strip()
    require(not frame[KEYS].isna().any().any(), "Context has missing ticker/date")
    require(not frame.duplicated(KEYS).any(), "Context has duplicate ticker/date pairs")
    require(not frame[CONTEXT_FEATURES].isna().any().any(), "Context has missing feature values")
    for name in REGIMES:
        require((frame[name].astype("string").str.len() > 0).all(), f"Empty regime label: {name}")
    for name in MARKET + STOCK:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
    require(np.isfinite(frame[MARKET + STOCK].to_numpy(dtype=float)).all(),
            "Context has nonfinite numerical features")
    return frame


def load_oos_scores(path: Path) -> pd.DataFrame:
    # Explicit allowlist: forward returns, label columns, and test metadata are
    # deliberately NOT read into the feature builder.
    frame = pd.read_csv(path, usecols=KEYS + ["score_lightgbm"], parse_dates=["date"])
    frame["ticker"] = frame["ticker"].astype("string").str.strip()
    require(not frame[KEYS].isna().any().any(), "Predictions have missing ticker/date")
    require(not frame.duplicated(KEYS).any(), "Predictions have duplicate ticker/date pairs")
    frame["score_lightgbm"] = pd.to_numeric(frame["score_lightgbm"], errors="raise")
    require(np.isfinite(frame["score_lightgbm"].to_numpy(dtype=float)).all(),
            "Predictions have missing or nonfinite score_lightgbm")
    return frame


def build_features(context: pd.DataFrame, scores: pd.DataFrame, expected_tickers: int) -> tuple[pd.DataFrame, dict]:
    # Compute ranks on the FULL prediction universe first; only afterwards
    # select rows covered by the regime vector. This avoids distorted ranks
    # if the context CSV is missing a stock or a trading date.
    counts = scores.groupby("date")["ticker"].nunique()
    require((counts == expected_tickers).all(),
            f"OOS prediction universe is not {expected_tickers} stocks on every date. "
            f"Example irregular dates: {counts[counts != expected_tickers].head().to_dict()}")

    group = scores.groupby("date", sort=False)["score_lightgbm"]
    enriched = scores.copy()
    enriched["prediction_distance"] = (enriched["score_lightgbm"] - group.transform("median")).abs()

    # Average ranks assign tied stocks the same value. For N stocks,
    # percentile 0 corresponds to the lowest rank and 1 to the highest.
    rank = group.rank(method="average", ascending=True)
    denom = group.transform("size") - 1
    require((denom > 0).all(), "Rank extremity requires at least two stocks per date")
    percentile = (rank - 1) / denom
    enriched["rank_extremity"] = (2 * (percentile - 0.5).abs()).clip(0, 1)

    # Diagnostic only, not an input feature.
    enriched["score_tie_count"] = group.transform("size") - group.transform("nunique")

    result = context.merge(
        enriched[KEYS + FORECAST_FEATURES], on=KEYS,
        how="inner", validate="one_to_one", sort=False,
    )
    result = result[KEYS + ALL_FEATURES].sort_values(["date", "ticker"]).reset_index(drop=True)
    require(len(result) > 0, "No ticker/date overlap between context and predictions")
    require(not result.duplicated(KEYS).any(), "Output has duplicate keys")
    require(not result[ALL_FEATURES].isna().any().any(), "Output contains missing features")
    require(np.isfinite(result[MARKET + STOCK + FORECAST_FEATURES].to_numpy(dtype=float)).all(),
            "Output contains nonfinite features")

    diagnostics = {
        "context_rows": int(len(context)),
        "oos_prediction_rows": int(len(scores)),
        "matched_rows": int(len(result)),
        "unmatched_context_rows": int(len(context) - len(result)),
        "unmatched_oos_rows": int(len(scores) - len(result)),
        "matched_tickers": int(result.ticker.nunique()),
        "matched_dates": int(result.date.nunique()),
        "first_date": str(result.date.min().date()),
        "last_date": str(result.date.max().date()),
        "n_features": len(ALL_FEATURES),
        "features": ALL_FEATURES,
        "old_ensemble_features_discarded": [
            "ensemble_predicted_return", "prediction_dispersion", "direction_agreement"
        ],
        "new_score_features": FORECAST_FEATURES,
        "base_forecaster": "LightGBM",
        "score_source_column": "score_lightgbm",
        "all_prediction_dates_have_expected_ticker_count": True,
        "output_date_ticker_counts": {
            "minimum": int(result.groupby("date").ticker.nunique().min()),
            "maximum": int(result.groupby("date").ticker.nunique().max()),
        },
        "fraction_prediction_dates_with_exact_score_ties": float(
            (enriched.groupby("date").score_tie_count.first() > 0).mean()
        ),
        "labels_or_future_returns_read": False,
        "upstream_oos_provenance_certified": False,
        "forecast_origin_assumption": "after market close on prediction date",
        "market_proxy": "equal-weight return basket from fixed context stock universe (not S&P 500)",
        "notes": [
            "The context CSV's 13 historical features are reused as supplied; their upstream causality is not reverified here.",
            "score_lightgbm is the LightGBM forecast of 5-day cross-sectional excess return, exported in decimal return units by the forecaster.",
            "prediction_distance is measured in raw score units and depends on score scaling.",
            "rank_extremity is in [0,1] and uses average ranks for exact ties.",
            "The script does not create or modify judge_correct labels; labels must be joined from the matching LightGBM OOS file during judge training.",
            "LightGBM scores must have been generated out of sample and be known on date t. A historical context vector does not certify upstream point-in-time price vintages.",
        ],
    }
    return result, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, required=True,
                        help="Original condition_vector.csv generated by build_condition_vector.py; only its 13 historical features are retained")
    parser.add_argument("--predictions", type=Path, required=True,
                        help="Cross-sectional out-of-sample predictions CSV containing score_lightgbm")
    parser.add_argument("--out-dir", type=Path, default=Path('results/context_features/lightgbm_vector'))
    parser.add_argument("--expected-tickers", type=int, default=25)
    args = parser.parse_args()

    require(args.expected_tickers >= 2, "--expected-tickers must be at least 2")
    context = load_context(args.context)
    scores = load_oos_scores(args.predictions)
    result, audit = build_features(context, scores, args.expected_tickers)
    audit["source_sha256"] = {
        str(args.context): sha256_file(args.context),
        str(args.predictions): sha256_file(args.predictions),
    }
    audit["versions"] = {"numpy": np.__version__, "pandas": pd.__version__}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.out_dir / "lightgbm_condition_vector.csv"
    report_path = args.out_dir / "validation_report.json"
    result.to_csv(output_path, index=False, float_format="%.17g", date_format="%Y-%m-%d")
    report_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        k: audit[k] for k in [
            "context_rows", "oos_prediction_rows", "matched_rows",
            "unmatched_context_rows", "matched_tickers", "matched_dates",
            "first_date", "last_date", "n_features",
            "fraction_prediction_dates_with_exact_score_ties",
        ]
    }, indent=2))
    print(f"Saved features: {output_path.resolve()}")
    print(f"Saved audit report: {report_path.resolve()}")


if __name__ == "__main__":
    main()
