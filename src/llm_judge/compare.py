"""Compare raw and calibrated LLM judges on matched observations."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from config import PROMPT_VERSION, RUN_TAG
from evaluate import load_labeled, metric_row

# Locate the project root for model result files.
HERE = Path(__file__).resolve().parent

# Add model folder names to exclude them.
EXCLUDED_MODELS = ["qwen35", "llama"]

# Identify the saved run using the selected prompt and optional tag.
RESULT_ID = PROMPT_VERSION + (f"_{RUN_TAG}" if RUN_TAG else "")

# Load available results for each included model.
frames = {}

for folder in sorted((HERE / "models").iterdir()):
    if folder.name in EXCLUDED_MODELS:
        continue

    path = folder / "results" / f"results_{RESULT_ID}.csv"

    if path.exists() and path.stat().st_size:
        frames[folder.name] = load_labeled(path)

if not frames:
    raise SystemExit("No model results found.")

# Use only rows shared by all included models.
def matched_rows(frames, period):
    subsets = {
        name: df[df["period"] == period].copy()
        for name, df in frames.items()
    }

    # Find the stock-date pairs present for every model.
    common = set.intersection(*[
        set(zip(df["ticker"], df["date"]))
        for df in subsets.values()
    ])

    return {
        name: df[
            [(t, d) in common for t, d in zip(df["ticker"], df["date"])]
        ].sort_values(["date", "ticker"]).reset_index(drop=True)
        for name, df in subsets.items()
    }


# Match calibration and validation sets separately.
h1 = matched_rows(frames, "Y9_H1")
h2 = matched_rows(frames, "Y9_H2")

n_cal = len(next(iter(h1.values())))
n_val = len(next(iter(h2.values())))

# Require enough shared calibration data for a fair comparison.
if n_cal < 50 or n_val == 0:
    raise SystemExit(
        "Need at least 50 shared H1 calibration rows "
        "and H2 validation observations."
    )

lines = []

# Print each result and collect it for the saved report.
def say(message=""):
    print(message)
    lines.append(str(message))


say(f"Prompt: {RESULT_ID}")
say(f"Included models: {list(frames)}")
say(f"Excluded models: {EXCLUDED_MODELS}")
say(f"Shared calibration rows: {n_cal}")
say(f"Shared validation rows: {n_val}")

results = {}
costs = {}

# Evaluate raw and calibrated probabilities on the same validation rows.
for name in frames:
    cal = h1[name]
    val = h2[name]

    if cal["y"].nunique() < 2:
        raise SystemExit(
            f"{name}: calibration data has only one outcome class."
        )

    # Raw predictions.
    results[f"{name} RAW"] = metric_row(
        val["y"], val["reliability_prob"]
    )

    # Fit calibration on H1, apply to H2.
    iso = IsotonicRegression(
        y_min=0,
        y_max=1,
        out_of_bounds="clip"
    )

    iso.fit(cal["reliability_prob"], cal["y"])
    calibrated = iso.predict(val["reliability_prob"])

    results[f"{name} ISOTONIC"] = metric_row(
        val["y"], calibrated
    )

    # Summarize recorded token use and latency for each model.
    costs[name] = {
        "avg_input_tokens": val["prompt_tokens"].mean(),
        "avg_output_tokens": val["output_tokens"].mean(),
        "avg_latency_s": val["latency_s"].mean(),
    }

# Base rate from the shared H1 calibration sample.
first = next(iter(h1))
base_rate = h1[first]["y"].mean()

results["BASE RATE"] = metric_row(
    h2[first]["y"],
    np.full(n_val, base_rate)
)

# Report validation metrics and API usage side by side.
say("\nLATE-2024 VALIDATION RESULTS")
say(
    pd.DataFrame(results).T[
        ["brier", "ece", "roc_auc", "log_loss", "acc@0.5"]
    ].round(4).to_string()
)

say("\nCOST / SPEED (validation observations)")
say(pd.DataFrame(costs).T.round(2).to_string())

say(f"\nCalibration base rate: {base_rate:.4f}")
say("Lower Brier/ECE/log loss is better; higher ROC-AUC is better.")
say("Isotonic calibration fitted on matched H1 rows, applied to matched H2 rows.")

# Save the printed comparison to a text file.
output = HERE / f"comparison_{RESULT_ID}.txt"
output.write_text("\n".join(lines) + "\n", encoding="utf-8")

print(f"\nComparison saved to: {output}")
