
"""Run the complete 2025 evaluation pipeline in order, without any API calls.
"""

from pathlib import Path
import argparse
import os
import subprocess
import sys
import pandas as pd

BASE = Path(__file__).resolve().parent


# Coordinate all evaluation scripts and check their outputs.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['mock','real'], default='mock')
    args = parser.parse_args()
    mode = args.mode

    # Use the same Python environment as this script for child processes.
    python = Path(sys.executable)
    if python.name.lower() == 'pythonw.exe':
        python = python.with_name('python.exe')

    # Pass the selected evaluation mode to each script.
    env = dict(os.environ, EVALUATION_MODE=mode, PYTHONIOENCODING='utf-8')

    # Run each stage in order and list the CSVs it must produce.
    steps = [
        ('test_router_validation.py', []),
        ('prepare_data.py', ['evaluation_2025.csv']),
        ('evaluate_reliability.py', ['reliability_metrics_2025.csv']),
        ('evaluate_trading.py', ['trading_metrics_2025.csv']),
        ('evaluate_matched_coverage.py', ['matched_coverage_2025.csv']),
        ('evaluate_router.py', [f'router_evaluation_{mode}.csv'] + (['mock_router_output.csv'] if mode == 'mock' else [])),
        ('evaluate_portfolio.py', [f'portfolio_metrics_{mode}.csv', f'portfolio_cost_sensitivity_{mode}.csv']),
        ('evaluate_cost.py', [f'inference_cost_{mode}.csv']),
        ('validate_universe.py', ['full_universe_2025.csv', 'full_universe_stat_portfolio_2025.csv']),
    ]

    # Fail early if required scripts or real-router inputs are missing.
    missing = [name for name, _ in steps if not (BASE/name).is_file()]
    if mode == 'real' and not (BASE/'router_output.csv').is_file():
        missing.append('router_output.csv')
    if missing:
        raise FileNotFoundError('Missing files: ' + ', '.join(missing))
    print(f'2025 evaluation pipeline | Mode: {mode.upper()}', flush=True)

    # Execute each stage, stopping immediately if one fails.
    for i,(script, outputs) in enumerate(steps,1):
        print(f'\n[{i}/{len(steps)}] {script}',flush=True)
        # Remember output timestamps to detect stale files.
        previous = {name: (BASE/name).stat().st_mtime_ns if (BASE/name).exists() else None for name in outputs}
        result = subprocess.run([str(python),str(BASE/script)],cwd=BASE,env=env,
                                capture_output=True,encoding='utf-8',errors='replace')
        if result.stdout: print(result.stdout,end='',flush=True)
        if result.stderr: print(result.stderr,end='',flush=True)
        if result.returncode:
            raise RuntimeError(f'{script} failed. Pipeline stopped; later outputs may be from an earlier run.')

        # Require each expected CSV to be newly written and nonempty.
        for name in outputs:
            path=BASE/name
            if not path.is_file() or path.stat().st_mtime_ns == previous[name] or pd.read_csv(path).empty:
                raise RuntimeError(f'{script} did not refresh a nonempty {name}')

    # Compare counts across generated reports for consistency.
    data=pd.read_csv(BASE/'evaluation_2025.csv')
    router=pd.read_csv(BASE/f'router_evaluation_{mode}.csv').set_index('strategy')
    portfolio=pd.read_csv(BASE/f'portfolio_metrics_{mode}.csv').set_index('strategy')
    cost=pd.read_csv(BASE/f'inference_cost_{mode}.csv').set_index('strategy')
    matched=pd.read_csv(BASE/'matched_coverage_2025.csv').set_index('strategy')
    full=pd.read_csv(BASE/'full_universe_2025.csv')
    name='Mock Router' if mode=='mock' else 'Router'

    # Verify sample counts, LLM usage, and portfolio coverage agree.
    checks=[len(data)==int(router.loc[name,'n']),
            int(router.loc['Claude Raw','llm_calls'])==len(data),
            int(router.loc['Statistical Raw','llm_calls'])==0,
            int(router.loc[name,'llm_calls'])==int(cost.loc[name,'llm_calls']),
            int(portfolio.loc['Trade Every Forecast','selected_forecasts'])==len(data),
            int(portfolio.loc[name,'selected_forecasts'])==int(matched.loc['Statistical Raw','trades']),
            int(full['claude_available'].sum())==len(data)]

    # Mock routing must use exactly the configured 30% call budget.
    if mode=='mock': checks.append(int(router.loc[name,'llm_calls'])==int(.30*len(data)))
    if not all(checks): raise RuntimeError('Cross-component consistency check failed')
    print(f'\nCross-component consistency checks: {len(checks)}/{len(checks)} passed.')
    print('PIPELINE COMPLETED SUCCESSFULLY',flush=True)
    print('2025 matched-sample diagnostics; full-universe Claude/router coverage remains incomplete.')

if __name__=='__main__':
    main()
