
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent

# Read the statistical judge results produced in Phase 1.
phase1 = pd.read_csv(
    BASE / "Phase 1/Outputs/Other/phase1_reliability_merged.csv"
)

# Read Claude's saved 2025 forecast-level scores.
claude = pd.read_csv(
    BASE / "Updated Phase 1/evaluation_Y10_short_judge_v4_chosen_scored.csv"
)

# Keep only Phase 1 observations labeled as the test split.
phase1 = phase1[phase1["split_role"] == "test"]

# Give Claude probabilities unique names before merging.
claude = claude.rename(columns={
    "llm_raw": "claude_prob_raw",
    "llm_iso": "claude_prob_iso"
})

# Match the same stock, date, and forecast end date in both files.
merged = phase1.merge(
    claude,
    on=["ticker", "date", "target_end_date"],
    how="inner",
    validate="one_to_one"
)

# Ensure every Claude row matches once and correctness labels agree.
assert len(merged) == len(claude), "Unmatched rows!"
assert (merged["judge_correct"] == merged["y"]).all(), "Label mismatch!"

# Save the matched dataset used by downstream 2025 evaluations.
merged.to_csv(BASE / "evaluation_2025.csv", index=False)

print("Data integration successful!")
print("Phase 1 test rows:", len(phase1))
print("Claude test rows:", len(claude))
print("Merged rows:", len(merged))
print("Label mismatches: 0")
print("Saved: evaluation_2025.csv")
