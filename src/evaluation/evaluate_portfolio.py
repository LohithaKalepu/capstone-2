
"""Matched-sample, five-day portfolio diagnostics using Phase 1 backtesting.
No model training, API calls, or changes to original files.
"""
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / 'Phase 1'))
from Code.trading import Panel, backtest, random_abstention
from router_validation import validate_router, attach_phase2_reference

# Select mock or real routing and define shared backtest settings.
USE_MOCK_ROUTER = os.environ.get('EVALUATION_MODE', 'mock') == 'mock'
COVERAGE = 0.50
HOLDING_DAYS = 5
COST_BPS = 5
COST_GRID = (0, 5, 10, 20)
RANDOM_REPS = 200
KEYS = ['ticker', 'date', 'target_end_date']


def main():
    # Load the matched 2025 forecasts and the selected router decisions.
    df = pd.read_csv(BASE / 'evaluation_2025.csv')
    suffix = 'mock' if USE_MOCK_ROUTER else 'real'
    router_path = BASE / ('mock_router_output.csv' if USE_MOCK_ROUTER else 'router_output.csv')
    router = pd.read_csv(router_path)
    # Check that routed probabilities and LLM decisions match the evaluation rows.
    df = validate_router(df, router)
    # Compare each reliability judge and the routed probabilities on the same sample.
    models = {'Statistical Raw': 'stat_prob_raw',
              'Statistical Calibrated': 'stat_prob_iso',
              'Claude Raw': 'claude_prob_raw',
              'Claude Calibrated': 'claude_prob_iso',
              'Mock Router' if USE_MOCK_ROUTER else 'Router': 'routed_probability'}
    # Include additional Phase 2 judges when their saved predictions are available.
    if not USE_MOCK_ROUTER and (BASE / 'phase2_reference.csv').is_file():
        df = attach_phase2_reference(df, BASE / 'phase2_reference.csv')
        models.update({'Phase 2 Statistical': 'phase2_stat_probability',
                       'Phase 2 Claude': 'phase2_claude_probability'})
    # Stop if probabilities, trade directions, or returns are invalid.
    for col in models.values():
        if not df[col].between(0, 1).all():
            raise ValueError(f'Invalid or missing probabilities in {col}')
    if not df['direction'].isin([-1, 1]).all() or not np.isfinite(df['excess_true']).all():
        raise ValueError('Invalid direction or return')
    if not df['year'].eq(2025).all():
        raise ValueError('This diagnostic expects the 2025 sample')
    # Sort observations and ensure every five-day position ends in 2025.
    df = df.sort_values(['date', 'ticker']).reset_index(drop=True)
    df['date'] = pd.to_datetime(df['date'])
    df['target_end_date'] = pd.to_datetime(df['target_end_date'])
    if not (df['target_end_date'] < pd.Timestamp('2026-01-01')).all():
        raise ValueError('A holding period extends beyond the test year')
    df['has_direction'] = df['direction'].ne(0)

    # Same date/direction matched-coverage rule as Step 7.
    rng = np.random.default_rng(42)
    df['tie_break'] = rng.random(len(df))
    groups = ['date', 'direction']
    df['keep_count'] = (df.groupby(groups)['ticker'].transform('size') * COVERAGE).astype(int)
    # Convert stock-date rows to a date-by-stock panel for portfolio backtesting.
    P = Panel(df, 2025, pd.Timestamp('2026-01-01'), list(models.values()))
    # Trade-all keeps every valid forecast; gated masks keep the highest-ranked half.
    masks = {'Trade Every Forecast': P.valid.copy()}
    for name, col in models.items():
        ranked = df.sort_values([col, 'tie_break'], ascending=[False, True])
        selected = ranked[ranked.groupby(groups).cumcount() < ranked['keep_count']]
        flag = df.assign(selected=df.index.isin(selected.index)).pivot(index='date', columns='ticker', values='selected')
        masks[name] = flag.reindex(index=P.dates, columns=P.tickers).eq(True).to_numpy(dtype=bool)

    rows, sensitivity = [], []
    cost = COST_BPS / 10000
    # All gated masks have identical per-date, per-direction counts.
    # Generate a matched random-abstention Sharpe benchmark (200 repetitions).
    random_sharpes = random_abstention(P, masks['Statistical Raw'], RANDOM_REPS,
                                      HOLDING_DAYS, cost, np.random.default_rng(42))
    # Backtest each strategy at the base cost, then repeat for sensitivity costs.
    for name, mask in masks.items():
        result = backtest(P, mask, HOLDING_DAYS, cost)
        row = {'strategy': name, 'selected_forecasts': int(mask.sum()), **result}
        if name != 'Trade Every Forecast':
            row.update(random_sharpe_mean=float(random_sharpes.mean()),
                       random_sharpe_p025=float(np.quantile(random_sharpes, .025)),
                       random_sharpe_p975=float(np.quantile(random_sharpes, .975)))
        rows.append(row)
        for bps in COST_GRID:
            r = backtest(P, mask, HOLDING_DAYS, bps / 10000)
            sensitivity.append({'strategy': name, 'cost_bps_one_way': bps, **r})

    # Save portfolio metrics and one-way transaction-cost sensitivity separately.
    results = pd.DataFrame(rows).set_index('strategy')
    out = BASE / f'portfolio_metrics_{suffix}.csv'
    costs = BASE / f'portfolio_cost_sensitivity_{suffix}.csv'
    results.to_csv(out)
    pd.DataFrame(sensitivity).to_csv(costs, index=False)
    print('Portfolio evaluation successful!')
    print('Mode:', 'MOCK' if USE_MOCK_ROUTER else 'REAL')
    print('Matched-sample diagnostic; not an executable full-universe backtest.')
    print('One-way transaction cost:', COST_BPS, 'bps')
    # Convert the return and drawdown columns to percentages for console output.
    display = results[['selected_forecasts', 'sharpe_net', 'cum_return_net', 'ann_return_net', 'max_drawdown']].copy()
    for col in ['cum_return_net', 'ann_return_net', 'max_drawdown']:
        display[col] *= 100
    display = display.rename(columns={'cum_return_net': 'cumulative_pct', 'ann_return_net': 'annualized_pct', 'max_drawdown': 'drawdown_pct'})
    print(display.round(4).to_string())
    print('Matched random Sharpe mean:', round(float(random_sharpes.mean()), 4))
    print('Saved:', out.name)
    print('Saved:', costs.name)


if __name__ == '__main__':
    main()
