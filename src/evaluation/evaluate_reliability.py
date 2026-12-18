
from pathlib import Path
import sys
import pandas as pd

BASE = Path(__file__).resolve().parent

# Reuse the existing metric calculations from Phase 1.
sys.path.insert(0, str(BASE / "Phase 1/Code"))
from metrics import summarize

# Load the 2025 stock-date rows matched across both judges.
df = pd.read_csv(BASE / "evaluation_2025.csv")

# Ground-truth label: whether the original LightGBM ranking call was correct.
y = df["judge_correct"]

# Compare the constant base rate with raw and calibrated judge probabilities.
models = {
    "Base Rate": "base_rate",
    "Statistical Raw": "stat_prob_raw",
    "Statistical Calibrated": "stat_prob_iso",
    "Claude Raw": "claude_prob_raw",
    "Claude Calibrated": "claude_prob_iso"
}

# Score each probability column against the same correctness labels.
results = []

for name, column in models.items():
    result = summarize(y, df[column])
    result["model"] = name
    results.append(result)

# Organize the scores by judge for easy comparison.
results = pd.DataFrame(results)
results = results.set_index("model")

# Write the summary CSV and print the same metrics to the console.
results.to_csv(BASE / "reliability_metrics_2025.csv")

print("Reliability evaluation successful!")
print()
print(results.round(6).to_string())
print()
print("Saved: reliability_metrics_2025.csv")
