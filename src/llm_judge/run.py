"""MAIN SCRIPT. Set MODEL, PROMPT_VERSION and ROWS_PER_SPLIT in config.py, then press F5 here.

Rows are chosen here; the model-specific calling code lives in models/<MODEL>/model.py,
and results are saved in models/<MODEL>/results/.
"""

import csv
import importlib
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

# Locate the project folder so imports and file paths work from any directory.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Load experiment settings and the selected prompt template.
from config import (MODEL, PROMPT_VERSION, RUN_TAG, SPLITS, RUN_SPLITS, ROWS_PER_SPLIT,
                    RANDOM_SEED, DRY_RUN, MAX_ATTEMPTS, MAX_FAILED_ROWS)
from prompts import FEATURE_COLUMNS, PROMPTS, build_prompt

# Input files: forecast context and the corresponding LightGBM outcomes.
CONDITION = HERE / "lightgbm_condition_vector.csv"
TRUTH = HERE / "lightgbm_oos_predictions.csv"
RESULT_ID = PROMPT_VERSION + (f"_{RUN_TAG}" if RUN_TAG else "")

# Validate the requested model/prompt, then load its API adapter.
available = sorted(p.name for p in (HERE / "models").iterdir() if (p / "model.py").exists())
if MODEL not in available:
    raise ValueError(f"MODEL {MODEL!r} not found. Folders with a model.py: {available}")
if PROMPT_VERSION not in PROMPTS:
    raise ValueError(f"PROMPT_VERSION {PROMPT_VERSION!r} not found. Available: {list(PROMPTS)}")
model = importlib.import_module(f"models.{MODEL}.model")

# Save predictions and run summaries under the selected model folder.
RESULTS_DIR = model.RESULTS_DIR
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT = RESULTS_DIR / f"results_{RESULT_ID}.csv"
RUN_REPORT = RESULTS_DIR / f"run_summary_{RESULT_ID}.txt"
REQUESTS_PER_MINUTE = model.REQUESTS_PER_MINUTE
COLUMNS = ["ticker", "date", "split", "reliability_prob", "largest_risk_factor",
           "reasoning_summary", "model_version", "prompt_version", "prompt_tokens",
           "output_tokens", "latency_s"]

if ROWS_PER_SPLIT < 1 or REQUESTS_PER_MINUTE < 1:
    raise ValueError("ROWS_PER_SPLIT and REQUESTS_PER_MINUTE must be positive.")
if not set(RUN_SPLITS).issubset(SPLITS):
    raise ValueError("Unknown split in RUN_SPLITS.")


# Load and match input rows using ticker and date.
context = pd.read_csv(CONDITION)
pred = pd.read_csv(TRUTH)
for frame in (context, pred):
    frame["ticker"] = frame["ticker"].astype(str).str.strip()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.strftime("%Y-%m-%d")
required = ["ticker", "date", "pred_above_median", "actual_above_median", "judge_correct"]
missing = [c for c in required if c not in pred.columns]
if missing:
    raise ValueError(f"Missing outcome columns: {missing}")
# Ground-truth columns are joined for filtering only; never sent to the LLM.
pred = pred[required]
frame = context.merge(pred, on=["ticker", "date"], how="left", validate="one_to_one")
missing = [c for c in FEATURE_COLUMNS if c not in frame.columns]
if missing:
    raise ValueError(f"Missing feature columns: {missing}")
# Exclude rows missing required features or correctness labels.
before = len(frame)
frame = frame.dropna(subset=FEATURE_COLUMNS + ["pred_above_median", "actual_above_median", "judge_correct"]).copy()
print(f"Kept {len(frame)} usable labeled rows; dropped {before - len(frame)}.")
# Select a reproducible sample for each configured time split.
parts = []
for split in RUN_SPLITS:
    start, end = SPLITS[split]
    eligible = frame[frame["date"].between(start, end)]
    if eligible.empty:
        raise ValueError(f"No eligible rows for {split}")
    # Same seed for every model: all models see the SAME rows, so results are directly comparable.
    parts.append(eligible.sample(frac=1, random_state=RANDOM_SEED).head(ROWS_PER_SPLIT).assign(split=split))
sample = pd.concat(parts, ignore_index=True)
if sample.duplicated(["ticker", "date"]).any():
    raise ValueError("Duplicate ticker/date in sample")

# Skip rows already saved so interrupted runs can resume.
existing = set()
if OUTPUT.exists() and OUTPUT.stat().st_size:
    old = pd.read_csv(OUTPUT, dtype={"ticker": str, "date": str})
    if old.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate ticker/date already in results CSV")
    existing = set(zip(old["ticker"], old["date"]))
todo = [row for _, row in sample.iterrows() if (row["ticker"], row["date"]) not in existing]
print(f"Model folder: {MODEL} ({model.MODEL_ID}) | Prompt: {RESULT_ID}")
print(sample["split"].value_counts().to_string())
print(f"Already saved: {len(existing)} | Calls needed: {len(todo)}")

# Preview a prompt and approximate run size without calling an API.
if DRY_RUN:
    example = build_prompt(PROMPT_VERSION, sample.iloc[0])
    print("\n----- EXAMPLE PROMPT -----\n" + example)
    print(f"\nApprox. input tokens per call: {len(example) // 4}")
    print(f"Approx. wall time at {REQUESTS_PER_MINUTE} requests/min: {len(todo) / REQUESTS_PER_MINUTE:.1f} minutes")
    print("\nDRY RUN: No API calls made.")
    RUN_REPORT.write_text(
        f"DRY RUN (no API calls)\nModel folder: {MODEL}\nModel ID: {model.MODEL_ID}\nPrompt: {RESULT_ID}\n"
        f"Sample rows: {len(sample)}\nAlready saved: {len(existing)}\n"
        f"Rows remaining: {len(todo)}\n\nEXAMPLE PROMPT:\n{example}\n",
        encoding="utf-8",
    )
    print(f"Dry-run text saved: {RUN_REPORT}")
    raise SystemExit(0)

# Create the provider-specific API function for live runs.
call_model = model.make_caller()


# Extract and validate the probability and explanation from the model reply.
def parse_result(text):
    """Pull the {...} block out of the reply (some models add fences or a sentence) and validate it."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("No JSON object in response")
    result = json.loads(text[start:end + 1])
    probability = result.get("reliability_prob")
    if (isinstance(probability, bool) or not isinstance(probability, (int, float))
            or not math.isfinite(probability) or not 0 <= probability <= 1):
        raise ValueError("Invalid reliability_prob")
    for col in ("largest_risk_factor", "reasoning_summary"):
        if not isinstance(result.get(col), str) or not result[col].strip():
            raise ValueError(f"Missing/invalid {col}")
    return result


# Track per-run usage and enforce the provider request limit.
next_call = time.monotonic()
new_file = not OUTPUT.exists() or OUTPUT.stat().st_size == 0
completed = 0
failed_rows = 0
run_input_tokens = 0
run_output_tokens = 0
run_latencies = []
started = time.monotonic()
# Append each successful result immediately to avoid losing completed calls.
with OUTPUT.open("a", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=COLUMNS)
    if new_file:
        writer.writeheader()
        handle.flush()
    for row in todo:
        prompt = build_prompt(PROMPT_VERSION, row)
        # Retry failed calls up to the configured attempt limit.
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                sleep_seconds = max(0, next_call - time.monotonic())
                if sleep_seconds:
                    time.sleep(sleep_seconds)
                next_call = time.monotonic() + 60.0 / REQUESTS_PER_MINUTE
                begin = time.monotonic()
                reply = call_model(prompt)
                duration = time.monotonic() - begin
                result = parse_result(reply["text"])
                writer.writerow({
                    "ticker": row["ticker"], "date": row["date"], "split": row["split"],
                    "reliability_prob": result["reliability_prob"],
                    "largest_risk_factor": result["largest_risk_factor"],
                    "reasoning_summary": result["reasoning_summary"],
                    "model_version": reply["model_version"],
                    "prompt_version": RESULT_ID,
                    "prompt_tokens": reply["input_tokens"],
                    "output_tokens": reply["output_tokens"],
                    "latency_s": round(duration, 2),
                })
                handle.flush()
                completed += 1
                run_input_tokens += reply["input_tokens"]
                run_output_tokens += reply["output_tokens"]
                run_latencies.append(duration)
                print(f"Completed {completed}/{len(todo)}: {row['ticker']} {row['date']}")
                break
            except Exception as exc:
                print(f"Failed attempt {attempt}/{MAX_ATTEMPTS} on {row['ticker']} {row['date']}: {type(exc).__name__}: {exc}")
                if attempt == MAX_ATTEMPTS:
                    failed_rows += 1
                    print(f"Row skipped ({failed_rows}/{MAX_FAILED_ROWS} failures allowed).")
                else:
                    time.sleep(min(60, 5 * 2 ** (attempt - 1)))
        # Stop after too many failed rows; saved rows remain available.
        if failed_rows >= MAX_FAILED_ROWS:
            print("Too many failed rows. Stopping; saved rows are kept. Run again to resume.")
            break
# Summarize completed calls, failures, token usage, and elapsed time.
elapsed = time.monotonic() - started
summary = (
    f"Run timestamp: {datetime.now().isoformat(timespec='seconds')}\n"
    f"Model folder: {MODEL}\nModel ID: {model.MODEL_ID}\nPrompt: {RESULT_ID}\n"
    f"Selected rows: {len(sample)}\nAlready saved before run: {len(existing)}\n"
    f"Newly completed: {completed}\nFailed rows (skipped): {failed_rows}\n"
    f"Remaining selected rows: {len(todo) - completed}\n"
    f"Input tokens (new calls): {run_input_tokens:,}\n"
    f"Output tokens (new calls): {run_output_tokens:,}\n"
)
if run_latencies:
    summary += f"Average API latency (new calls): {sum(run_latencies)/len(run_latencies):.2f} seconds\n"
summary += f"Elapsed minutes: {elapsed / 60:.2f}\nCSV: {OUTPUT}\n"
RUN_REPORT.write_text(summary, encoding="utf-8")
print("\n" + summary)
print(f"Run summary saved: {RUN_REPORT}")

# Write quantitative evaluation statistics to a second TXT file (no additional API calls).
# Score saved results locally; this does not make new API calls.
from evaluate import evaluate
evaluate()
