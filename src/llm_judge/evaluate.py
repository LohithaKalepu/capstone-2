"""Evaluate saved LLM probabilities for the model/prompt chosen in config.py (press F5)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, log_loss, accuracy_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from config import MODEL, PROMPT_VERSION, RUN_TAG, SPLITS

RESULT_ID = PROMPT_VERSION + (f"_{RUN_TAG}" if RUN_TAG else "")


# Calculate expected calibration error across equal-width probability bins.
def ece(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for i in range(bins):
        selected = (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= edges[i + 1]))
        if selected.any():
            out += selected.mean() * abs(y[selected].mean() - p[selected].mean())
    return out


# Calculate reliability metrics; clip probabilities only for log loss.
def metric_row(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        'brier': brier_score_loss(y, p),
        'ece': ece(y, p),
        'roc_auc': roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        'log_loss': log_loss(y, clipped, labels=[0, 1]),
        'acc@0.5': accuracy_score(y, p >= 0.5),
    }


# Match saved LLM predictions to LightGBM correctness labels.
def load_labeled(results_path):
    """Read a results CSV, attach the correctness label y and a date-based 'period'. Used by compare.py too."""
    results = pd.read_csv(results_path, dtype={'ticker': str, 'date': str})
    required = {'ticker', 'date', 'reliability_prob'}
    if not required.issubset(results):
        raise ValueError(f'Results CSV missing columns: {required - set(results)}')
    if results.duplicated(['ticker', 'date']).any():
        raise ValueError('Duplicate ticker/date in predictions; fix before evaluation')

    # Load the original forecast outcomes for matching stock/date pairs.
    truth = pd.read_csv(HERE / 'lightgbm_oos_predictions.csv', dtype={'ticker': str})
    truth_cols = ['ticker', 'date', 'pred_above_median', 'actual_above_median', 'judge_correct']
    if not set(truth_cols).issubset(truth):
        raise ValueError('Truth CSV is missing required outcome columns')
    for frame in (results, truth):
        frame['ticker'] = frame['ticker'].astype(str).str.strip()
        frame['date'] = pd.to_datetime(frame['date']).dt.strftime('%Y-%m-%d')
    if truth.duplicated(['ticker', 'date']).any():
        raise ValueError('Duplicate ticker/date in truth data')
    df = results.merge(truth[truth_cols], on=['ticker', 'date'], how='left', validate='one_to_one')
    df = df.dropna(subset=['reliability_prob', 'pred_above_median', 'actual_above_median', 'judge_correct']).copy()
    # Verify that each saved correctness label matches the forecast outcome.
    if ((df['pred_above_median'] == df['actual_above_median']).astype(int) != df['judge_correct'].astype(int)).any():
        raise ValueError('Inconsistent correctness labels')
    df['y'] = df['judge_correct'].astype(int)
    if not df['reliability_prob'].between(0, 1).all():
        raise ValueError('Probabilities outside 0..1')
    # Assign rows to calibration, validation, or test periods by date.
    df['period'] = 'other'
    for key in ('Y9_H1', 'Y9_H2', 'Y10'):
        if key in SPLITS:
            lo, hi = SPLITS[key]
            df.loc[df['date'].between(lo, hi), 'period'] = key
    return df


# Read one selected experiment and write its evaluation report.
def evaluate():
    results_dir = HERE / 'models' / MODEL / 'results'
    results_dir.mkdir(parents=True, exist_ok=True)
    input_path = results_dir / f'results_{RESULT_ID}.csv'
    report_path = results_dir / f'evaluation_{RESULT_ID}.txt'
    lines = []

    # Print each report line and also save it for the text report.
    def say(message=''):
        message = str(message)
        print(message)
        lines.append(message)

    say(f'Model folder: {MODEL} | Prompt: {RESULT_ID}')
    # Exit cleanly if the selected experiment has no saved predictions.
    if not input_path.exists() or input_path.stat().st_size == 0:
        say('No saved predictions yet.')
        report_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        return

    df = load_labeled(input_path)

    say('\n' + '=' * 48)
    say('SANITY CHECKS')
    say('=' * 48)
    say(df.groupby('period').agg(rows=('y', 'size'), hit_rate=('y', 'mean')).round(4).to_string())
    p = df['reliability_prob']
    say(f'Probability min={p.min():.3f}, max={p.max():.3f}, mean={p.mean():.3f}, distinct={p.nunique()}')

    # Fit calibration on early 2024 and evaluate on late 2024 only.
    calibration = df.loc[df['period'] == 'Y9_H1']
    validation = df.loc[df['period'] == 'Y9_H2']
    if calibration.empty or validation.empty:
        say('\nNeed both early-2024 (Y9_H1) and late-2024 (Y9_H2) observations to evaluate.')
    elif calibration['y'].nunique() < 2 or len(calibration) < 50:
        say('\nInsufficient early-2024 observations for isotonic calibration (>=50, both outcomes).')
    else:
        # Compare raw LLM scores, isotonic-calibrated scores, and the H1 base rate.
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
        iso.fit(calibration['reliability_prob'], calibration['y'])
        predicted_cal = iso.predict(validation['reliability_prob'])
        rate = calibration['y'].mean()
        table = pd.DataFrame({
            'LLM raw': metric_row(validation['y'], validation['reliability_prob']),
            'LLM isotonic (H1)': metric_row(validation['y'], predicted_cal),
            'Base rate (H1)': metric_row(validation['y'], np.full(len(validation), rate)),
        }).T
        say('\n' + '=' * 48)
        say(f'LATE-2024 VALIDATION (n={len(validation)})')
        say('=' * 48)
        say(f'Early-2024 calibration rows: {len(calibration)}; hit rate: {rate:.4f}')
        say(table.round(4).to_string())
        say('Brier/ECE/log loss: lower is better; ROC-AUC: higher is better (0.5 = chance).')
        say('These are validation results, not a fresh 2025 test.')

    # Save the completed 2024 validation report beside the predictions.
    report_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'\nEvaluation text saved: {report_path}')


if __name__ == '__main__':
    evaluate()
