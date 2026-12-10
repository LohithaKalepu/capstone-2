# Context-Aware Forecast Reliability Assessment and Hierarchical LLM Routing

DS493 Capstone II — New Jersey Institute of Technology, Team 7.

## Research question
Can context-aware reliability estimates and selective LLM escalation improve cross-sectional equity forecasting reliability and downstream portfolio outcomes relative to statistical-only baselines?

## Pipeline
1. Collect, clean and engineer historical equity data.
2. Generate five-day cross-sectional forecasts using walk-forward models; compare LightGBM, ridge, XGBoost and factor baselines.
3. Construct correctness labels and market/forecast context features.
4. Estimate correctness probabilities using statistical and LLM judges.
5. Compare judges and evaluate selective escalation under routing budgets.
6. Evaluate predictive reliability, portfolio performance and inference cost.

## Repository layout
- `src/data_preprocessing/`: historical data notebooks (original paths may require adjustment).
- `src/cross_sectional_forecasting/`: model training, baseline comparisons and audits.
- `src/context_features/`: context construction and label alignment.
- `src/statistical_judge/`: judge selection, training/export and evaluation.
- `src/llm_judge/`, `src/phase1_comparison/`, `src/hierarchical_router/updated/`, `src/evaluation/`: pending final team implementations.
- `src/hierarchical_router/original/`: original router experiments, not the confirmed updated pipeline.
- `results/`: saved experiment outputs, including negative results.
- `data/`: input manifests and selected intermediate data.
- `docs/`: file provenance and path relocation records.
- `paper/`: final report pending.

## Setup
Use a Python virtual environment and install `pip install -r requirements.txt`. Dependencies are preliminary, not a verified lockfile. Run scripts from the repository root; consult each script's `--help` and supply input/output paths explicitly. Historical notebooks may require path edits. Large inputs and outputs are stored in the [reproducibility data folder](https://drive.google.com/drive/folders/1YqDj7nHgyIarGxqiDSDIYo5HaUTR-HNc); restore paths using `data/artifact_manifest.csv`. Access may require team permissions. Original raw data is in the [project Drive](https://drive.google.com/drive/folders/1NpIex78SkcmpiniAJnWDpoltwk3wPOyg).

## Interpretation and status
The project investigates weak forecasting signals and whether reliability estimation or selective escalation improves them. Statistical detectability does not imply profitability after costs. Earlier and later evaluation cohorts and calibration variants must not be conflated. The saved statistical prediction CSVs include raw and calibrated variants; verify the final paper's chosen probability column before evaluating. Original router results are retained for provenance. The final LLM implementation, integrated comparison, updated router, portfolio evaluation and paper are pending. End-to-end reproduction has not yet been verified.

The previous repository layout is preserved in the `archive/pre-submission` branch.
