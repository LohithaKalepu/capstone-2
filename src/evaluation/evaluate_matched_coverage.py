
from pathlib import Path
import pandas as pd
import numpy as np

# Matched-coverage per-trade diagnostic; full portfolio evaluation is separate.
BASE = Path(__file__).resolve().parent

# Load forecasts scored by both reliability judges.
df = pd.read_csv(BASE / "evaluation_2025.csv")
df = df.sort_values(["date", "ticker"]).reset_index(drop=True)

# Retain half the forecasts in each date/direction group (rounded down).
COVERAGE = 0.50
COST_BPS = 5
RANDOM_REPS = 200

# Fixed seed makes ties and random controls repeatable.
rng = np.random.default_rng(42)

# Reproducible tie-breaking
df["tie_break"] = rng.random(len(df))

# Calculate net return per trade
df["net_return"] = (
    df["direction"] * df["excess_true"]
    - 2 * COST_BPS / 10000
)

# Match trading coverage and long/short direction
groups = ["date", "direction"]

df["keep_count"] = (
    df.groupby(groups)["ticker"].transform("size") * COVERAGE
).astype(int)

# Each strategy ranks the same forecasts using a different probability column.
models = {
    "Statistical Raw": "stat_prob_raw",
    "Statistical Calibrated": "stat_prob_iso",
    "Claude Raw": "claude_prob_raw",
    "Claude Calibrated": "claude_prob_iso"
}

results = []

# Keep the highest-reliability forecasts for each strategy.
for name, column in models.items():

    ranked = df.sort_values(
        [column, "tie_break"],
        ascending=[False, True]
    )

    selected = ranked[
        ranked.groupby(groups).cumcount()
        < ranked["keep_count"]
    ]

    results.append({
        "strategy": name,
        "trades": len(selected),
        "coverage": len(selected) / len(df),
        "mean_net_return_pct": selected["net_return"].mean() * 100
    })

# Random abstention baseline
samples = [
    (g["net_return"].to_numpy(), int(g["keep_count"].iloc[0]))
    for _, g in df.groupby(groups)
]

# Use the exact same number of trades for each random repetition.
n = sum(k for values, k in samples)

random_returns = np.array([
    sum(
        rng.choice(values, k, replace=False).sum()
        for values, k in samples
    ) / n * 100
    for _ in range(RANDOM_REPS)
])

results.append({
    "strategy": "Random Abstention",
    "trades": n,
    "coverage": n / len(df),
    "mean_net_return_pct": random_returns.mean()
})

# Export matched coverage and average net return for each strategy.
results = pd.DataFrame(results).set_index("strategy")

results.to_csv(BASE / "matched_coverage_2025.csv")

print("Matched-coverage evaluation successful!")
print()
print(results.round(6).to_string())
print()
# Quantiles of repeated random selections, not a bootstrap confidence interval.
print("Random baseline 95% simulation interval:")
print(np.quantile(random_returns, [0.025, 0.975]))
print()
print("Saved: matched_coverage_2025.csv")
