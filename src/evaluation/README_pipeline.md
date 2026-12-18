
TEAM 7 | 2025 EVALUATION PIPELINE
=================================

PURPOSE
-------
This pipeline evaluates statistical and LLM-based
forecast reliability, routing, trading performance,
and estimated LLM inference costs.

The evaluation uses saved 2025 predictions.
No new LLM API calls are made.


PROJECT STRUCTURE
-----------------
The main folder contains 11 Python scripts:

run_pipeline.py
    Runs the complete evaluation pipeline.

prepare_data.py
    Combines statistical and Claude predictions.

evaluate_reliability.py
    Calculates reliability evaluation metrics.

evaluate_trading.py
    Evaluates trading with a fixed probability cutoff.

evaluate_matched_coverage.py
    Compares top-50% trade selection with random selection.

evaluate_router.py
    Evaluates saved router decisions and LLM usage.

evaluate_portfolio.py
    Evaluates five-day portfolios and transaction costs.

evaluate_cost.py
    Estimates LLM inference costs from recorded usage.

validate_universe.py
    Checks full-universe coverage and statistical portfolios.

router_validation.py
    Validates router outputs and forecast matching.

test_router_validation.py
    Tests the router validation functions.


DEPENDENCIES
------------
Python dependencies include pandas, numpy,
scikit-learn, and dependencies used by Phase 1.


RUNNING THE PIPELINE
--------------------
Open Command Prompt in the Evaluation Pipeline folder.

For the mock evaluation:

    python run_pipeline.py --mode mock

For the real saved-router evaluation:

    python run_pipeline.py --mode real

The default mode is mock if no mode is specified.

Mock mode generates random router decisions to test
the pipeline. It does not evaluate the trained router.

Real mode uses the existing router_output.csv file.


MAIN INPUT FILES
----------------
evaluation_2025.csv
    Contains 5,000 matched forecasts from 2025.

router_output.csv
    Contains the saved Router V2 decisions.

phase2_reference.csv
    Contains the Phase 2 statistical and Claude
    probability estimates.

Other required source CSV files remain inside
the Phase 1 and Updated Phase 1 folders.


SAVED EVALUATION RESULTS
------------------------
reliability_metrics_2025.csv
trading_metrics_2025.csv
matched_coverage_2025.csv

router_evaluation_real.csv
portfolio_metrics_real.csv
portfolio_cost_sensitivity_real.csv
inference_cost_real.csv

full_universe_2025.csv
full_universe_stat_portfolio_2025.csv
