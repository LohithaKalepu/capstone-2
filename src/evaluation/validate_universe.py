
"""Audit 2025 forecast coverage and run full-eligible statistical diagnostics.
No API calls, training, or future correctness filters.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / 'Phase 1'))
from Code.trading import Panel, backtest, random_abstention

KEYS = ['ticker', 'date', 'target_end_date']
COVERAGE = 0.50
COST_BPS = 5
H = 5


def main():
    # Load the complete 2025 forecast universe and the matched evaluation subset.
    original = pd.read_csv(BASE / 'Phase 1/Code/lightgbm_oos_predictions.csv')
    original = original[pd.to_datetime(original['date']).dt.year.eq(2025)].copy()
    routing = pd.read_csv(BASE / 'Phase 1/Outputs/Other/phase1_routing_input_2025.csv')
    matched = pd.read_csv(BASE / 'evaluation_2025.csv')
    # Reject missing or duplicate forecast identifiers in any input.
    for df in [original, routing, matched]:
        if df[KEYS].isna().any().any() or df.duplicated(KEYS).any():
            raise ValueError('Missing or duplicate keys')
    if not routing['predicted_median_tie'].eq(False).all() or not routing['direction'].isin([-1, 1]).all():
        raise ValueError('Unexpected actionable direction')
    # Validate the available statistical-judge probabilities.
    cols = ['stat_prob_raw', 'stat_prob_iso']
    for col in cols:
        if not routing[col].between(0, 1).all():
            raise ValueError('Invalid statistical probability')
    # The routing input is the pre-outcome universe; add realized returns only after defining eligibility.
    full = routing[KEYS + ['direction'] + cols].merge(
        original[KEYS + ['future_5d', 'excess_true', 'judge_correct']],
        on=KEYS, how='left', validate='one_to_one', indicator=True)
    if not full['_merge'].eq('both').all() or not np.isfinite(full['excess_true']).all():
        raise ValueError('Missing realized returns')
    # Mark which full-universe forecasts also have a matched Claude prediction.
    full = full.drop(columns='_merge').merge(matched[KEYS].assign(claude_available=True),
        on=KEYS, how='left', validate='one_to_one')
    full['claude_available'] = full['claude_available'].eq(True)
    if full['claude_available'].sum() != len(matched):
        raise ValueError('Matched data contains unknown keys')
    # Track undefined correctness labels without dropping otherwise tradable forecasts.
    full['label_defined'] = full['judge_correct'].notna()
    full['date'] = pd.to_datetime(full['date'])
    full['target_end_date'] = pd.to_datetime(full['target_end_date'])
    full['year'] = full['date'].dt.year
    full['has_direction'] = full['direction'].ne(0)
    if not full['year'].eq(2025).all() or not full['target_end_date'].lt(pd.Timestamp('2026-01-01')).all():
        raise ValueError('Unexpected test period')
    # Confirm that each five-day rebalancing offset has non-overlapping windows.
    windows = full[['date', 'target_end_date']].drop_duplicates().sort_values('date')
    if windows['date'].duplicated().any() or (windows['target_end_date'].iloc[:-H].to_numpy() > windows['date'].iloc[H:].to_numpy()).any():
        raise ValueError('Holding windows overlap within a five-day offset')
    full = full.sort_values(['date', 'ticker']).reset_index(drop=True)
    full.to_csv(BASE / 'full_universe_2025.csv', index=False)
    # No filter on label_defined or claude_available for the following portfolios.
    P = Panel(full, 2025, pd.Timestamp('2026-01-01'), cols)
    full['tie_break'] = np.random.default_rng(42).random(len(full))
    groups = ['date', 'direction']
    full['keep_count'] = (full.groupby(groups)['ticker'].transform('size') * COVERAGE).astype(int)
    # Build trade-all and top-half reliability selection masks.
    masks = {'Trade Every Forecast': P.valid.copy()}
    for name, col in [('Statistical Raw', cols[0]), ('Statistical Calibrated', cols[1])]:
        ranked = full.sort_values([col, 'tie_break'], ascending=[False, True])
        chosen = ranked[ranked.groupby(groups).cumcount() < ranked['keep_count']]
        flags = full.assign(selected=full.index.isin(chosen.index)).pivot(index='date', columns='ticker', values='selected')
        masks[name] = flags.reindex(index=P.dates, columns=P.tickers).eq(True).to_numpy(dtype=bool)
    # Compare against 200 matched random selections at the same coverage.
    random = random_abstention(P, masks['Statistical Raw'], 200, H, COST_BPS / 10000, np.random.default_rng(42))
    rows = []
    for name, mask in masks.items():
        r = backtest(P, mask, H, COST_BPS / 10000)
        rows.append(dict(strategy=name, selected_forecasts=int(mask.sum()), **r))
    # Save full-universe portfolio diagnostics separately from matched-sample results.
    results = pd.DataFrame(rows).set_index('strategy')
    results.to_csv(BASE / 'full_universe_stat_portfolio_2025.csv')
    print('Full-universe audit successful!')
    print('Original forecasts:', len(original))
    print('Actionable forecasts:', len(full))
    print('Defined correctness labels:', int(full['label_defined'].sum()))
    print('Undefined labels retained for trading:', int((~full['label_defined']).sum()))
    print('Matched Claude forecasts:', int(full['claude_available'].sum()))
    print('Missing matched Claude forecasts:', int((~full['claude_available']).sum()))
    print('Five-day holding windows: non-overlapping within each offset')
    print('\nFull-eligible statistical portfolio diagnostic (5 bps):')
    print(results[['selected_forecasts', 'sharpe_net', 'cum_return_net', 'max_drawdown']].round(6).to_string())
    print('Matched random Sharpe mean:', round(float(random.mean()), 6))
    print('Saved: full_universe_2025.csv')
    print('Saved: full_universe_stat_portfolio_2025.csv')
    print('Note: excess-return sleeve diagnostics, not executable daily P&L.')
    print('Full-universe Claude/router comparisons require additional valid prediction coverage.')

if __name__ == '__main__':
    main()
