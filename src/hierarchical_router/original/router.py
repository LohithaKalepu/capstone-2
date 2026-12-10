"""Phase 2: leakage-aware statistical-first reliability routing.

Input: observation-level aligned probabilities and features, with columns
  ticker,date,target_end_date,y,p_stat,p_llm,split
Optional: regime/context columns, and p_constant.

The p_llm column is used ONLY to score offline policies and construct
training labels; it is never used as a pre-call routing feature.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

KEYS = ["ticker", "date", "target_end_date"]
REQUIRED = KEYS + ["y", "p_stat", "p_llm", "split"]
REGIMES = ["trend_regime", "volatility_regime", "correlation_regime", "drawdown_regime"]
NUMERIC = ["market_return_1d", "market_return_5d", "market_return_20d",
           "market_volatility_20d", "market_breadth", "stock_return_1d",
           "stock_return_5d", "stock_return_20d", "stock_volatility_20d",
           "score_lightgbm", "prediction_distance", "rank_extremity"]

def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = sorted(set(REQUIRED) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}. See README for mapping.")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    df["target_end_date"] = pd.to_datetime(df["target_end_date"], errors="raise")
    df["split"] = df["split"].astype(str).str.lower()
    if df[KEYS].isna().any().any() or df.duplicated(KEYS).any():
        raise ValueError("Null or duplicate ticker/date/target_end_date keys")
    if not df["y"].isin([0, 1]).all():
        raise ValueError("y must be binary 0/1; exclude undefined/tied correctness labels")
    for col in ["p_stat", "p_llm"]:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if not df[col].between(0, 1).all():
            raise ValueError(f"{col} contains probabilities outside [0,1]")
    if not (df["target_end_date"] > df["date"]).all():
        raise ValueError("target_end_date must follow prediction date")
    allowed = {"train", "val", "test"}
    if not set(df.split).issubset(allowed):
        raise ValueError("split must contain only train/val/test")
    # Exclude non-feature fields from the model, including future labels and LLM scores.
    return df.sort_values(KEYS).reset_index(drop=True)

def brier(y, p):
    return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))

def metrics(df, probs, escalated):
    y = df.y.to_numpy()
    p = np.asarray(probs)
    return {"n": len(df), "brier": brier(y, p),
            "log_loss": float(-np.mean(y*np.log(np.clip(p, 1e-12, 1-1e-12)) +
                                       (1-y)*np.log(np.clip(1-p, 1e-12, 1-1e-12)))),
            "escalation_rate": float(np.mean(escalated)),
            "llm_calls": int(np.sum(escalated))}

def features(df):
    numeric = [x for x in NUMERIC if x in df.columns]
    categorical = [x for x in REGIMES if x in df.columns]
    # p_stat and its distance to 0.5 are available before calling the LLM.
    out = df[numeric + categorical + ["p_stat"]].copy()
    out["stat_uncertainty"] = 1 - 2*np.abs(df.p_stat - 0.5)
    return out, numeric + ["p_stat", "stat_uncertainty"], categorical

def fit_gain_model(train):
    x, num, cat = features(train)
    if not num:
        raise ValueError("No numeric features")
    # Positive gain means using the LLM would lower squared error on this row.
    target = (train.y - train.p_stat)**2 - (train.y - train.p_llm)**2
    transformers = [("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                       ("scale", StandardScaler())]), num)]
    if cat:
        transformers.append(("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                                ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat))
    model = Pipeline([("pre", ColumnTransformer(transformers)), ("ridge", Ridge(alpha=10.0))])
    model.fit(x, target)
    return model, num, cat

def score_gain(model, df, num, cat):
    x, _, _ = features(df)
    for col in num + cat:
        if col not in x.columns:
            x[col] = np.nan
    return model.predict(x[num + cat])

def route_by_budget(df, scores, budget):
    # Fixed count, deterministic tie-breaking by sorted row order.
    n = len(df)
    k = int(np.floor(n * budget + 1e-9))
    chosen = np.zeros(n, dtype=bool)
    if k:
        order = np.argsort(-np.asarray(scores), kind="stable")
        chosen[order[:k]] = True
    return chosen

def evaluate_policy(df, name, mask):
    p = np.where(mask, df.p_llm.to_numpy(), df.p_stat.to_numpy())
    result = {"policy": name, **metrics(df, p, mask)}
    return result, pd.DataFrame({"ticker": df.ticker, "date": df.date.dt.strftime('%Y-%m-%d'),
                                "target_end_date": df.target_end_date.dt.strftime('%Y-%m-%d'),
                                "y": df.y, "policy": name, "p_routed": p,
                                "escalated": mask.astype(int)})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path('results/hierarchical_router/original'))
    ap.add_argument("--budgets", nargs="+", type=float, default=[0.1, 0.2, 0.3])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-exploratory-2025", action="store_true")
    ap.add_argument("--baseline-only", action="store_true", help="Evaluate stat/LLM/random/uncertainty without training a learned router")
    args = ap.parse_args()
    if any(not (0 <= b <= 1) for b in args.budgets):
        ap.error("Budgets must be between 0 and 1")
    df = load(args.input)
    if args.baseline_only:
        # Test-only offline policy evaluation; no learned gain model is fitted.
        if df.date.min().year == 2025 and not args.allow_exploratory_2025:
            ap.error("2025 was inspected in Phase 1; add --allow-exploratory-2025")
        out = args.output
        out.mkdir(parents=True, exist_ok=True)
        results, rows = [], []
        uncertainty = 1 - 2*np.abs(df.p_stat.to_numpy() - 0.5)
        random_scores = np.random.default_rng(args.seed).random(len(df))
        masks = {"stat_only": np.zeros(len(df), dtype=bool),
                 "llm_only": np.ones(len(df), dtype=bool)}
        for budget in args.budgets:
            for name, score in [("random", random_scores), ("uncertainty", uncertainty)]:
                masks[f"{name}_{budget:g}"] = route_by_budget(df, score, budget)
        if "p_constant" in df.columns:
            constant = pd.to_numeric(df.p_constant, errors="raise").to_numpy()
            if not np.isfinite(constant).all() or np.any((constant < 0) | (constant > 1)):
                raise ValueError("Invalid p_constant")
            results.append({"split": "exploratory", "policy": "constant", **metrics(df, constant, np.zeros(len(df), dtype=bool))})
        for name, mask in masks.items():
            result, predictions = evaluate_policy(df, name, mask)
            result["split"] = "exploratory"
            results.append(result)
            predictions["split"] = "exploratory"
            rows.append(predictions)
        pd.DataFrame(results).to_csv(out / "policy_metrics.csv", index=False)
        pd.concat(rows, ignore_index=True).to_csv(out / "routed_predictions.csv", index=False)
        (out / "run_manifest.json").write_text(json.dumps({
            "mode": "baseline_only", "input": str(args.input), "n": len(df),
            "budgets": args.budgets, "seed": args.seed,
            "warning": "2025 results are exploratory; no learned policy was trained. Random and uncertainty are offline comparisons; budgets are global, not online causal thresholds."
        }, indent=2))
        print(pd.DataFrame(results).to_string(index=False))
        print(f"\nSaved outputs in {out.resolve()}")
        return
    if not {"train", "val", "test"}.issubset(set(df.split)):
        ap.error("Need train, val, test splits in input")
    train, val, test = (df[df.split == s].copy().reset_index(drop=True) for s in ["train", "val", "test"])
    if train.date.max() >= val.date.min() or val.date.max() >= test.date.min():
        ap.error("Require strictly chronological train < val < test")
    if train.target_end_date.max() >= val.date.min() or val.target_end_date.max() >= test.date.min():
        ap.error("Purging required: prior split target_end_date must precede next split's first date")
    if test.date.min().year == 2025 and not args.allow_exploratory_2025:
        ap.error("2025 already inspected in Phase 1; pass --allow-exploratory-2025 for diagnostic-only evaluation")
    model, num, cat = fit_gain_model(train)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    results = []
    rows = []
    selection = []
    for split_name, cohort in [("val", val), ("test", test)]:
        gain = score_gain(model, cohort, num, cat)
        uncertainty = 1 - 2*np.abs(cohort.p_stat.to_numpy() - 0.5)
        random_scores = np.random.default_rng(args.seed).random(len(cohort))
        masks = {"stat_only": np.zeros(len(cohort), dtype=bool),
                 "llm_only": np.ones(len(cohort), dtype=bool)}
        if "p_constant" in cohort.columns:
            constant = pd.to_numeric(cohort.p_constant, errors="raise").to_numpy()
            if not np.isfinite(constant).all() or np.any((constant < 0) | (constant > 1)):
                raise ValueError("Invalid p_constant")
            results.append({"split": split_name, "policy": "constant", **metrics(cohort, constant, np.zeros(len(cohort), dtype=bool))})
        for budget in args.budgets:
            for name, score in [("random", random_scores), ("uncertainty", uncertainty), ("learned_gain", gain)]:
                masks[f"{name}_{budget:g}"] = route_by_budget(cohort, score, budget)
        for name, mask in masks.items():
            result, predictions = evaluate_policy(cohort, name, mask)
            result["split"] = split_name
            results.append(result)
            predictions["split"] = split_name
            rows.append(predictions)
    pd.DataFrame(results).to_csv(out / "policy_metrics.csv", index=False)
    pd.concat(rows, ignore_index=True).to_csv(out / "routed_predictions.csv", index=False)
    metadata = {"input": str(args.input), "train_n": len(train), "val_n": len(val),
                "test_n": len(test), "train_range": [str(train.date.min().date()), str(train.date.max().date())],
                "val_range": [str(val.date.min().date()), str(val.date.max().date())],
                "test_range": [str(test.date.min().date()), str(test.date.max().date())],
                "features_numeric": num, "features_categorical": cat, "budgets": args.budgets,
                "seed": args.seed, "test_is_exploratory": test.date.min().year == 2025,
                "warning": "Gain model is fitted on train labels and both judges' offline outputs. LLM is not queried online. Train/val must be truly out-of-sample judge predictions; 2025 may not be reused as final held-out test."}
    (out / "run_manifest.json").write_text(json.dumps(metadata, indent=2))
    print(pd.DataFrame(results).to_string(index=False))
    print(f"\nSaved outputs in {out.resolve()}")

if __name__ == "__main__":
    main()
