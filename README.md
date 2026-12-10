# Context-Aware Forecast Reliability Assessment and Hierarchical LLM Routing

DS493 Capstone II — New Jersey Institute of Technology, Team 7.

## Research question
Can context-aware reliability estimates and selective LLM escalation improve cross-sectional equity forecasting reliability and downstream portfolio outcomes relative to statistical-only baselines?

## Project Problem and Results Summary (REPLACE WITH ABSTRACT LATER)

Financial forecasting models often exhibit weak and inconsistent predictive signals due to changing market conditions, noise, and uncertainty. This project investigates whether context-aware reliability assessment can identify when cross-sectional forecasts are trustworthy, and whether selectively escalating predictions from a computationally inexpensive statistical judge to an LLM judge can improve forecast reliability while minimizing inference costs. Our experiments demonstrate that LightGBM produces statistically detectable cross-sectional forecasting signals, although these signals do not consistently translate into profitability after transaction costs. Both statistical and LLM-based reliability judges exhibit limited predictive power. The original hierarchical router also fails to demonstrate statistically significant improvements over matched-budget random escalation. These findings highlight the difficulty of estimating forecast reliability in financial markets and demonstrate that introducing more complex models and additional computational resources does not necessarily improve predictive reliability or economic performance.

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
Use a Python virtual environment and install `pip install -r requirements.txt`. Dependencies are preliminary, not a verified lockfile. Run scripts from the repository root; consult each script's `--help` and supply input/output paths explicitly. Historical notebooks may require path edits.

## Data availability
The primary forecasting input is `data/processed/engineered_stock_long.csv` (88.4 MB). Download it and other large artifacts from the [reproducibility archive](https://drive.google.com/drive/folders/1YqDj7nHgyIarGxqiDSDIYo5HaUTR-HNc). Original raw and cleaned stock data are available in the [project data folder](https://drive.google.com/drive/folders/1zHGbrk-7FY4u6yrknMZO8teCzatAj2JA). See [data/README.md](data/README.md) for the exact filenames, restoration paths and checksums. Data access requires appropriate Drive permissions; market-data redistribution rights have not been verified.
