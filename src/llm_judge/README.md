
LLM JUDGE EXPERIMENTS
=====================

This project evaluates how well different LLMs can estimate
the reliability of LightGBM stock-ranking predictions.

We tested three models (Gemini, Claude, and GPT) with four
prompt versions (V1-V4). The experiments used 2024 data
for calibration and validation, followed by a final
evaluation of Claude V4 on 5,000 forecasts from 2025.


PROJECT STRUCTURE
=================

LLMJudge/
    config.py
        Experiment settings: model, prompt, sample size,
        data splits, and dry-run mode.

    prompts.py
        The four prompt versions (V1-V4) and their
        feature formatting.

    run.py
        Main experiment runner. Samples forecasts,
        sends prompts to the selected LLM, and saves
        predictions and API usage.

    evaluate.py
        Evaluates saved predictions using Brier score,
        ROC-AUC, log loss, ECE, and accuracy.
        Fits calibration on early-2024 data.

    evaluate_y10_full.py
        Final 2025 evaluation using saved predictions.
        Includes calibration, baseline comparisons,
        bootstrap confidence intervals, and optional
        statistical judge comparisons.

    compare.py
        Compares different LLMs on matched observations
        for the selected prompt version.

    lightgbm_condition_vector.csv
        Market conditions, stock features, and forecast
        features used to construct the LLM prompts.

    lightgbm_oos_predictions.csv
        LightGBM out-of-sample predictions and their
        observed correctness labels.

    models/
        gemini_flash_lite/
            model.py
            results/

        claude_sonnet/
            model.py
            results/

        gpt_luna/
            model.py
            results/


MODEL FOLDERS
=============

Each model folder contains:

    model.py
        Provider-specific API connection, model ID,
        request limits, and response handling.

    results/
        Saved LLM predictions and evaluation reports.

API keys can be provided through environment variables
or a local key.txt file.

Never upload or commit real API keys.


RUNNING AN EXPERIMENT
=====================

1. Open config.py.

2. Select the MODEL and PROMPT_VERSION.

3. Set ROWS_PER_SPLIT and RUN_SPLITS.

4. Set DRY_RUN = True to preview a sample prompt
   without making API calls.

5. Run:

       python run.py

6. To make real API calls, provide the appropriate
   API key and set DRY_RUN = False.

7. Use a very small sample first to verify the setup.

8. Completed predictions are saved automatically
   in the selected model's results/ folder.

9. To evaluate the saved predictions, run:

       python evaluate.py

10. To compare models using the selected prompt, run:

       python compare.py

Running evaluate.py or compare.py does not make
additional LLM API calls.


DATA SPLITS
===========

Y9_H1:
    January-June 2024
    Used for calibration.

Y9_H2:
    July-December 2024
    Used for validation and prompt selection.

Y10:
    January-December 2025
    Used for the final evaluation.

The main experiment runner blocks live Y10 runs.
The final evaluation uses previously saved predictions.

FINAL 2025 EVALUATION
=====================

The final evaluation uses evaluate_y10_full.py.

This script:
    - Loads previously saved Claude predictions.
    - Fits isotonic calibration using Y9_H1.
    - Evaluates predictions on Y10 (2025).
    - Calculates Brier score, ROC-AUC, ECE,
      log loss, and accuracy.
    - Calculates 95% bootstrap confidence intervals.
    - Resamples blocks of five consecutive dates
      to account for overlapping forecast horizons.
    - Optionally compares Claude against the
      statistical judge on matched forecasts.
    - Makes no new LLM API calls.

Run from the main LLMJudge folder:

    python evaluate_y10_full.py --model claude_sonnet --test-id short_judge_v4_chosen

If the calibration predictions are in a different
results file, specify --cal-id as well:

    python evaluate_y10_full.py --model claude_sonnet --test-id short_judge_v4_chosen --cal-id short_judge_v4

A statistical judge comparison requires an additional
CSV file and its probability column names, supplied
using --stat-file, --stat-prob-col, and optionally
--stat-iso-col.

The script saves its reports in:

    models/claude_sonnet/results/


SAVED RESULTS
=============

Each model's results/ folder contains the experiment
outputs. These files should be preserved.

results_*.csv
    Saved predictions, model responses, token usage,
    and response times.

evaluation_*.txt
    Evaluation metrics and summaries.

evaluation_*_metrics.csv
    Detailed evaluation metric tables.

evaluation_*_scored.csv
    Scored observations used in evaluation.

run_summary_*.txt
    Summaries of experiment execution and API usage.

Do not edit the saved CSV files, since they contain
the original experimental results.


IMPORTANT NOTES
===============

- Ground-truth correctness labels are never sent
  to the LLM.

- Completed rows are skipped when resuming a run.

- Use a new prompt version or RUN_TAG when changing
  a prompt or model settings.

- The final 2025 evaluation uses saved results;
  it does not need to make new API calls.
