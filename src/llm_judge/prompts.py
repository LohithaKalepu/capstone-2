"""
Prompt templates for the LLM reliability judge.

V1: Original prompt with all 16 features
V2: Context-only prompt without forecast confidence
V3: V1 with a historical correctness-rate anchor
V4: V1 with reasoning requested before probability

"""

# All features available to the LLM judge
FEATURE_COLUMNS = [
    "trend_regime", "volatility_regime",
    "correlation_regime", "drawdown_regime",
    "market_return_1d", "market_return_5d",
    "market_return_20d", "market_volatility_20d",
    "market_breadth", "stock_return_1d",
    "stock_return_5d", "stock_return_20d",
    "stock_volatility_20d", "score_lightgbm",
    "prediction_distance", "rank_extremity",
]

# Forecast-derived features excluded from V2
SCORE_FEATURE_COLUMNS = ["score_lightgbm", "prediction_distance", "rank_extremity"]
CONTEXT_COLUMNS = [c for c in FEATURE_COLUMNS if c not in SCORE_FEATURE_COLUMNS]

# Historical correctness rate used by V3 (from training data)
PRIOR_PCT = 51


# Format selected features into readable prompt lines
def _lines(row, columns):
    return "\n".join(
        f"{name}: {float(row[name]):.4f}"
        if isinstance(row[name], (int, float))
        else f"{name}: {row[name]}"
        for name in columns
    )


# Convert LightGBM's predicted side into ABOVE or BELOW
def _call(row):
    return "ABOVE" if int(row["pred_above_median"]) == 1 else "BELOW"


# V1: Original prompt using all 16 features
def short_judge_v1(row):
    return f"""LightGBM predicts this stock will finish {_call(row)} the median five-day return of 25 stocks.

Estimate the probability (0 to 1) that LightGBM is correct, not your own stock prediction.
Use only the provided features; do not infer the stock, date, or future outcomes.
This is a relative ranking task; do not assume a stronger model score guarantees correctness.

{_lines(row, FEATURE_COLUMNS)}

Return JSON only, in exactly this form:
{{"reliability_prob": <number 0 to 1>, "largest_risk_factor": "<short label>", "reasoning_summary": "<one short sentence>"}}
"""


# V2: Use market and stock context without forecast confidence
def short_judge_v2(row):
    return f"""LightGBM predicts this stock will finish {_call(row)} the median five-day return of 25 stocks.
You are not shown its score or confidence, only its call.
Estimate the probability (0 to 1) that the call is correct, based only on whether the market regime and the stock's recent behavior support or contradict it.
Do not infer the stock, date, or future outcomes.

{_lines(row, CONTEXT_COLUMNS)}

Return JSON only, in exactly this form:
{{"reliability_prob": <number 0 to 1>, "largest_risk_factor": "<short label>", "reasoning_summary": "<one short sentence>"}}
"""


# V3: Add a historical base-rate anchor to V1
def short_judge_v3(row):
    return f"""LightGBM predicts this stock will finish {_call(row)} the median five-day return of 25 stocks.

Estimate the probability (0 to 1) that LightGBM is correct, not your own stock prediction.
These calls are correct only about {PRIOR_PCT}% of the time; stay near {PRIOR_PCT / 100:.2f} unless the features give a clear reason to move away from it.
Use only the provided features; do not infer the stock, date, or future outcomes.
This is a relative ranking task; do not assume a stronger model score guarantees correctness.

{_lines(row, FEATURE_COLUMNS)}

Return JSON only, in exactly this form:
{{"reliability_prob": <number 0 to 1>, "largest_risk_factor": "<short label>", "reasoning_summary": "<one short sentence>"}}
"""


# V4: Request reasoning before the probability estimate
def short_judge_v4(row):
    return f"""LightGBM predicts this stock will finish {_call(row)} the median five-day return of 25 stocks.

Estimate the probability (0 to 1) that LightGBM is correct, not your own stock prediction.
Use only the provided features; do not infer the stock, date, or future outcomes.
This is a relative ranking task; do not assume a stronger model score guarantees correctness.

{_lines(row, FEATURE_COLUMNS)}

Return JSON only, in exactly this form, writing the reasoning first and the probability last:
{{"reasoning_summary": "<one short sentence>", "largest_risk_factor": "<short label>", "reliability_prob": <number 0 to 1>}}
"""


# Map configuration names to their prompt functions
PROMPTS = {
    "short_judge_v1": short_judge_v1,
    "short_judge_v2": short_judge_v2,
    "short_judge_v3": short_judge_v3,
    "short_judge_v4": short_judge_v4,
}


# Build the requested prompt or reject an invalid version
def build_prompt(version, row):
    if version not in PROMPTS:
        raise ValueError(f"Unknown prompt: {version}. Available: {list(PROMPTS)}")
    return PROMPTS[version](row)
