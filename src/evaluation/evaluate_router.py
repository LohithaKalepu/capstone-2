
"""Evaluate a router CSV against matched 2025 observations; no API calls."""
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / 'Phase 1/Code'))
from metrics import summarize
from router_validation import validate_router, attach_phase2_reference

# Select mock or real router evaluation through EVALUATION_MODE.
USE_MOCK_ROUTER = os.environ.get('EVALUATION_MODE', 'mock') == 'mock'
KEYS = ['ticker', 'date', 'target_end_date']

# All strategies must use exactly the same observations.
df = pd.read_csv(BASE / 'evaluation_2025.csv')
if df.duplicated(KEYS).any():
    raise ValueError('Duplicate evaluation keys')

# Join existing Claude API usage logs; no additional calls.
logs = pd.read_csv(BASE / 'Updated Phase 1/results_short_judge_v4_chosen.csv')
logs = logs.loc[logs['split'].eq('Y10'), ['ticker', 'date', 'prompt_tokens', 'output_tokens', 'latency_s']]
df = df.merge(logs, on=['ticker', 'date'], how='left', validate='one_to_one')
usage = ['prompt_tokens', 'output_tokens', 'latency_s']
# Require token and latency data for every matched forecast.
if df[usage].isna().any().any():
    raise ValueError('Missing Claude usage records')

if USE_MOCK_ROUTER:
    # A random 30% escalation policy, for testing the interface only.
    rng = np.random.default_rng(42)
    calls = np.zeros(len(df), dtype=int)
    calls[rng.choice(len(df), size=int(0.30 * len(df)), replace=False)] = 1
    router = df[KEYS].copy()
    router['llm_called'] = calls
    router['routed_probability'] = np.where(calls == 1, df['claude_prob_raw'], df['stat_prob_raw'])
    router.to_csv(BASE / 'mock_router_output.csv', index=False)
    router_path = BASE / 'mock_router_output.csv'
    suffix = 'mock'
else:
    # Read previously saved decisions in real mode.
    router_path = BASE / 'router_output.csv'
    suffix = 'real'

# Both mock and real router files go through identical validation.
router = pd.read_csv(router_path)
df = validate_router(df, router)

# Compare statistical-only, Claude-only, and routed predictions.
rows = []
strategies = [
    ('Statistical Raw', df['stat_prob_raw'], np.zeros(len(df), dtype=bool)),
    ('Claude Raw', df['claude_prob_raw'], np.ones(len(df), dtype=bool)),
    ('Mock Router' if USE_MOCK_ROUTER else 'Router', df['routed_probability'], df['llm_called'].eq(1).to_numpy()),
]
# Add Phase 2 baseline probabilities if a reference file is available.
if not USE_MOCK_ROUTER and (BASE / 'phase2_reference.csv').is_file():
    df = attach_phase2_reference(df, BASE / 'phase2_reference.csv')
    strategies.extend([
        ('Phase 2 Statistical', df['phase2_stat_probability'], np.zeros(len(df), dtype=bool)),
        ('Phase 2 Claude', df['phase2_claude_probability'], np.ones(len(df), dtype=bool)),
    ])
# Calculate reliability metrics and total logged usage per strategy.
for name, probs, calls in strategies:
    result = summarize(df['judge_correct'], probs)
    result.update(strategy=name, llm_calls=int(calls.sum()),
                  call_pct=100 * calls.mean(),
                  prompt_tokens=int(df.loc[calls, 'prompt_tokens'].sum()),
                  output_tokens=int(df.loc[calls, 'output_tokens'].sum()),
                  total_latency_s=float(df.loc[calls, 'latency_s'].sum()))
    rows.append(result)
results = pd.DataFrame(rows).set_index('strategy')
# Save mock and real evaluations under separate filenames.
output = BASE / f'router_evaluation_{suffix}.csv'
results.to_csv(output)
print('Router evaluation successful!')
print('Mode:', 'MOCK (random, not final router)' if USE_MOCK_ROUTER else 'REAL')
print(results[['brier', 'auc', 'ece', 'llm_calls', 'call_pct', 'prompt_tokens', 'output_tokens', 'total_latency_s']].round(6).to_string())
print('Saved:', output.name)
