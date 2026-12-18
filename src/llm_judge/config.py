"""
Configuration for the LLM reliability judge experiments.
Select the model, prompt, data splits, and API settings here.
Run run.py to execute the experiment.
"""

# ----- WHICH MODEL (name of a folder inside models/) -----
MODEL = "gemini_flash_lite"      # "gemini_flash_lite" | "claude_sonnet" | "gpt_luna" | "qwen35" | any folder you add

# ----- WHICH PROMPT (a name registered in prompts.py) -----
PROMPT_VERSION = "short_judge_v3"
RUN_TAG = ""    # optional label to differentiate experiments

# ----- HOW MANY ROWS -----
ROWS_PER_SPLIT = 500        # per split
# Evaluation needs BOTH halves of 2024 (and >= 50 early-2024 rows with both outcomes).
RUN_SPLITS = ["Y9_H1", "Y9_H2"]
RANDOM_SEED = 42
DRY_RUN = False              # True = print a sample prompt, make NO API calls (costs nothing)

# Only use 2024 development periods for prompt experiments.
SPLITS = {
    "Y9_H1": ("2024-01-02", "2024-06-21"),   # calibration
    "Y9_H2": ("2024-07-01", "2024-12-23"),   # validation / prompt selection
    "Y10": ("2025-01-01", "2025-12-31"),     # locked test
}

# ----- RETRIES (rate limits are set per model, in models/<name>/model.py) -----
MAX_ATTEMPTS = 3             # tries per row
MAX_FAILED_ROWS = 5          # stop the run after this many rows fail all attempts
