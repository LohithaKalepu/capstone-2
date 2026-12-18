
"""Estimate LLM inference cost from the router evaluation CSV; no API calls."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
USE_MOCK_ROUTER = os.environ.get('EVALUATION_MODE', 'mock') == 'mock'

# Illustrative rates only, NOT verified billing rates for the recorded model.
# Replace these with the actual USD rates per million tokens from your team.
INPUT_USD_PER_MILLION = 3.0
OUTPUT_USD_PER_MILLION = 15.0
RATE_LABEL = 'illustrative_not_verified'


def main():
    # Load the router summary for the selected evaluation mode.
    suffix = 'mock' if USE_MOCK_ROUTER else 'real'
    df = pd.read_csv(BASE / f'router_evaluation_{suffix}.csv')
    # Check that the usage columns needed for pricing are present.
    required = ['strategy', 'llm_calls', 'call_pct', 'prompt_tokens',
                'output_tokens', 'total_latency_s']
    if not set(required).issubset(df.columns):
        raise ValueError(f'Missing required columns: {required}')
    if df['strategy'].duplicated().any():
        raise ValueError('Duplicate strategies')
    # Validate the illustrative per-token prices before calculating costs.
    rates = [INPUT_USD_PER_MILLION, OUTPUT_USD_PER_MILLION]
    if not np.isfinite(rates).all() or min(rates) < 0:
        raise ValueError('Rates must be finite and nonnegative')
    # Copy usage fields and reject missing, negative, or nonnumeric values.
    result = df[required].copy()
    for c in required[1:]:
        result[c] = pd.to_numeric(result[c], errors='raise')
        if not np.isfinite(result[c]).all() or (result[c] < 0).any():
            raise ValueError(f'Invalid usage: {c}')
    # Estimate input, output, and total costs from logged token counts.
    result['input_usd_per_million'] = rates[0]
    result['output_usd_per_million'] = rates[1]
    result['rate_status'] = RATE_LABEL
    result['estimated_input_usd'] = result['prompt_tokens'] * rates[0] / 1e6
    result['estimated_output_usd'] = result['output_tokens'] * rates[1] / 1e6
    result['estimated_total_usd'] = result['estimated_input_usd'] + result['estimated_output_usd']
    # Use Claude-only inference as the cost and savings baseline.
    reference = result.loc[result['strategy'].eq('Claude Raw')]
    if len(reference) != 1:
        raise ValueError('Expected one Claude Raw baseline')
    baseline = float(reference['estimated_total_usd'].iloc[0])
    result['estimated_savings_usd_vs_claude'] = baseline - result['estimated_total_usd']
    result['estimated_savings_pct_vs_claude'] = (100 * result['estimated_savings_usd_vs_claude'] / baseline if baseline > 0 else np.nan)
    # Sum recorded API latencies; this is not pipeline wall-clock time.
    result['summed_llm_latency_min'] = result['total_latency_s'] / 60
    # Save the estimated costs separately for mock and real routing.
    path = BASE / f'inference_cost_{suffix}.csv'
    result.to_csv(path, index=False)
    print('Inference cost evaluation successful!')
    print('Mode:', suffix.upper())
    print('Rates (USD per million tokens):', rates, RATE_LABEL)
    print('Estimated costs only; not actual invoices or end-to-end latency.')
    print(result.set_index('strategy')[['llm_calls', 'estimated_total_usd', 'estimated_savings_pct_vs_claude', 'summed_llm_latency_min']].round(4).to_string())
    print('Saved:', path.name)


if __name__ == '__main__':
    main()
