
from pathlib import Path
import sys
import pandas as pd

BASE = Path(__file__).resolve().parent

# Use the existing per-trade evaluator from the teammate's Phase 1 code.
sys.path.insert(0, str(BASE / "Phase 1"))
from Code.trading import per_trade

# Load the 2025 forecasts matched across the two reliability judges.
df = pd.read_csv(BASE / "evaluation_2025.csv")

# Set the fixed reliability cutoff and one-way transaction cost.
THRESHOLD = 0.50
COST_BPS = 5
cost = COST_BPS / 10000

# Trade-all uses no cutoff; other strategies require probability >= 0.50.
strategies = {
    "Trade Every Forecast": ("stat_prob_raw", float("-inf")),
    "Statistical Raw": ("stat_prob_raw", THRESHOLD),
    "Statistical Calibrated": ("stat_prob_iso", THRESHOLD),
    "Claude Raw": ("claude_prob_raw", THRESHOLD),
    "Claude Calibrated": ("claude_prob_iso", THRESHOLD)
}

results = []

# Score each strategy; per_trade accounts for both entry and exit costs.
for name, (column, threshold) in strategies.items():
    result = per_trade(df, column, threshold, cost)
    result["strategy"] = name
    results.append(result)

# Collect per-trade metrics into one table indexed by strategy.
results = pd.DataFrame(results).set_index("strategy")

# Convert mean net return from decimal units to percent.
results["mean_net_return_pct"] = (
    results["mean_net_return_per_trade"] * 100
)

# Save the per-trade metrics for downstream reporting.
results.to_csv(BASE / "trading_metrics_2025.csv")

print("Trading evaluation successful!")
print("Reliability threshold:", THRESHOLD)
print("One-way transaction cost:", COST_BPS, "bps")
print()
print(results.round(6).to_string())
print()
print("Saved: trading_metrics_2025.csv")
