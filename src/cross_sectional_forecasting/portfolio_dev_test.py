
import numpy as np
import pandas as pd

p = pd.read_csv(
    'results/forecasting/xgboost_original/cross_sectional_dev_2015_2025.csv',
    parse_dates=["date"]
)

p = p.dropna(
    subset=["score_xgb", "future_5d"]
).copy()

p = p.sort_values(["date", "ticker"])

# Strict common-universe dates
daily_counts = p.groupby("date")["ticker"].nunique()
valid_dates = daily_counts[daily_counts == 25].index
p = p[p["date"].isin(valid_dates)].copy()

# Use every fifth evaluation date for non-overlapping
# five-trading-day holding-period cohorts.
dates = sorted(p["date"].unique())
selected_dates = dates[::5]

cohorts = []

for date in selected_dates:
    g = p[p["date"] == date].copy()

    if len(g) != 25:
        continue

    g = g.sort_values(
        ["score_xgb", "ticker"],
        ascending=[False, True]
    )

    # Top five long, bottom five short
    long_returns = g.head(5)["future_5d"]
    short_returns = g.tail(5)["future_5d"]

    gross = long_returns.mean() - short_returns.mean()

    # Same illustrative assumption as original experiment:
    # 10 bps per transaction side, both long and short legs.
    total_cost = 0.004
    net = gross - total_cost

    cohorts.append({
        "date": date,
        "gross_return": gross,
        "net_return": net
    })

result = pd.DataFrame(cohorts)

if result.empty:
    raise RuntimeError("No valid portfolio cohorts")

gross_mean = result["gross_return"].mean()
net_mean = result["net_return"].mean()
net_std = result["net_return"].std(ddof=1)

sharpe = (
    net_mean / net_std * np.sqrt(252 / 5)
    if net_std > 0 else np.nan
)

print("\n" + "=" * 60)
print("2015–2025 CROSS-SECTIONAL PORTFOLIO EVALUATION")
print("=" * 60)

print("Cohorts:", len(result))
print("Gross mean 5-day return:", round(gross_mean, 6))
print("Net mean 5-day return:", round(net_mean, 6))
print("Illustrative net Sharpe:", round(sharpe, 4))

print("\nFINAL STOPPING CRITERION:")
print(
    "PASS" if net_mean > 0 else "FAIL"
)

result.to_csv(
    'results/forecasting/xgboost_original/portfolio_dev_2015_2025.csv',
    index=False
)
