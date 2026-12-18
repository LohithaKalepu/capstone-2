
TEAM 7 | PHASE 2 ROUTER INTEGRATION
==================================

PURPOSE
-------
This file explains how the saved Phase 2 router
decisions are used in the 2025 evaluation pipeline.


ROUTER OUTPUT
-------------
router_output.csv contains the primary Router V2
decisions for the 5,000 matched forecasts from 2025.

Router V2 ranks forecasts by predicted disagreement
between the statistical and Claude judges.

The primary policy escalates 30% of forecasts
to Claude using a retrospective whole-year ranking.

The saved file contains:
    ticker
    date
    target_end_date
    routed_probability
    llm_called

llm_called:
    1 = use Claude's probability
    0 = use the statistical judge's probability

The primary saved policy escalates 1,500 of the
5,000 matched forecasts.

Its recorded Brier score is approximately 0.249923.


PHASE 2 REFERENCE FILE
----------------------
phase2_reference.csv contains the Phase 2
statistical and Claude reliability probabilities.

These probabilities use a different calibration
from the earlier Phase 1 judge outputs.

The evaluation scripts preserve both sets of
probabilities so they can be compared separately.

This file must remain in the main folder to
include the Phase 2 reference comparisons.


ROUTER VALIDATION
-----------------
router_validation.py checks that router decisions
match the evaluation forecasts using:

    ticker
    date
    target_end_date

It also checks for missing or duplicate rows,
invalid probabilities, and invalid call flags.

The saved router output must cover the same
5,000 matched observations as evaluation_2025.csv.


RUNNING THE EVALUATION
----------------------
Open Command Prompt in the main folder.

Run:

    python run_pipeline.py --mode real

This reads the existing router_output.csv and
evaluates reliability, portfolios, and LLM usage.


RELATED FILES
-------------
router_output.csv
phase2_reference.csv
evaluate_router.py
evaluate_portfolio.py
evaluate_cost.py
router_validation.py
router_evaluation_real.csv
portfolio_metrics_real.csv
portfolio_cost_sensitivity_real.csv
inference_cost_real.csv