"""Walk-forward (expanding-window) backtest for temperature +24h, with a fixed promotion rule.

Each fold trains on everything BEFORE its test window (minus a 24 h purge gap) and tests on the next
two months, so every season is tested once and no fold ever sees the future. Records:
  - per-fold MAE/RMSE/R2 for the naive baseline and every model,
  - training MAE next to test MAE (the overfitting gap),
  - a day-of-year ablation (models with and without doy_sin/doy_cos).
Promotion rule (fixed in advance, not tuned on results): a model is eligible only if its mean MAE across
folds beats the baseline AND it beats the baseline in at least 2/3 of the folds. The eligible model with
the lowest mean MAE is selected; if none qualifies, the baseline stays. The final period (Nov 2026 onward)
is scored once, after selection.

  python -m training.backtest              # reads from Hopsworks (and caches)
  python -m training.backtest --use-cache  # local cache, no login
"""
import argparse
import json
import math
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from training.dataset import FEATURE_VERSION, HORIZON, assemble
from training.train_temperature import EVAL_DIR, MODEL_DIR, git_commit, load_data, metrics

FOLD_STARTS = ["2025-11-01", "2026-01-01", "2026-03-01", "2026-05-01", "2026-07-01", "2026-09-01"]
HOLDOUT_START = "2026-11-01"
DOY = ["doy_sin", "doy_cos"]
MIN_WIN_FRACTION = 2 / 3
BASELINE = "baseline_naive"


def fold_windows(starts=FOLD_STARTS, holdout=HOLDOUT_START):
    ends = list(starts[1:]) + [holdout]
    return [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in zip(starts, ends)]


def make_models(seed: int = 42, fast: bool = False) -> dict:
    """name -> (factory, features to drop). A fresh model is built for every fold."""
    n = 30 if fast else 100

    def rf():
        return RandomForestRegressor(n_estimators=n, max_depth=10, min_samples_leaf=10,
                                     n_jobs=-1, random_state=seed)

    def ridge(a):
        return lambda: make_pipeline(StandardScaler(), Ridge(alpha=a))
    return {"ridge_alpha_10": (ridge(10), []), "ridge_alpha_100": (ridge(100), []),
            "ridge_alpha_100_no_doy": (ridge(100), DOY),
            "random_forest": (rf, []), "random_forest_no_doy": (rf, DOY)}


def summarize(per_fold: dict) -> dict:
    base = [f["mae"] for f in per_fold[BASELINE]]
    out = {}
    for name, folds in per_fold.items():
        mae = [f["mae"] for f in folds]
        out[name] = {
            "mean_test_mae": float(np.mean(mae)), "mean_train_mae": float(np.mean([f["train_mae"] for f in folds])),
            "mean_improvement_pct": float(np.mean([100 * (1 - m / b) for m, b in zip(mae, base)])),
            "folds_won": int(sum(m < b for m, b in zip(mae, base))) if name != BASELINE else 0,
            "n_folds": len(folds)}
    return out


def promotion_decision(summary: dict, min_win_fraction: float = MIN_WIN_FRACTION):
    n = summary[BASELINE]["n_folds"]
    need = math.ceil(min_win_fraction * n)
    eligible = {k: v for k, v in summary.items()
                if k != BASELINE and v["mean_improvement_pct"] > 0 and v["folds_won"] >= need}
    best = min(eligible, key=lambda k: eligible[k]["mean_test_mae"]) if eligible else None
    return best, need


def _score(model, X, y, cols, mask):
    pred = X.loc[mask, "temp_now"] + model.predict(X.loc[mask, cols])
    return pred


def run_backtest(df, seed=42, fast=False, starts=FOLD_STARTS, holdout=HOLDOUT_START,
                 model_dir=MODEL_DIR, eval_dir=EVAL_DIR, save=True) -> dict:
    X, y, _ = assemble(df)
    delta = y - X["temp_now"]
    gap = pd.Timedelta(hours=HORIZON)
    models = make_models(seed, fast)
    windows = fold_windows(starts, holdout)
    per_fold = {name: [] for name in [BASELINE, *models]}
    fold_info = []

    for k, (s, e) in enumerate(windows, 1):
        tr = X.index < s - gap          # purge: no training label reaches into the test window
        te = (X.index >= s) & (X.index < e)
        if not tr.any() or not te.any():
            raise ValueError(f"fold {k} has no train or test rows")
        fold_info.append({"fold": k, "train_end": str(X.index[tr].max()), "test_start": str(s), "test_end": str(e),
                          "n_train": int(tr.sum()), "n_test": int(te.sum())})
        row = {"fold": k, "test_start": str(s.date())}
        per_fold[BASELINE].append({**row, **metrics(y[te], X.loc[te, "temp_now"]),
                                   "train_mae": float((y[tr] - X.loc[tr, "temp_now"]).abs().mean())})
        for name, (factory, drop) in models.items():
            cols = [c for c in X.columns if c not in drop]
            m = factory().fit(X.loc[tr, cols], delta[tr])
            res = metrics(y[te], _score(m, X, y, cols, te))
            res["train_mae"] = float((y[tr] - _score(m, X, y, cols, tr)).abs().mean())
            per_fold[name].append({**row, **res})

    summary = summarize(per_fold)
    best, need = promotion_decision(summary)
    info = {"target": f"temperature_c at t+{HORIZON}h", "feature_version": FEATURE_VERSION, "seed": seed,
            "trained_at": datetime.now(timezone.utc).isoformat(), "code_commit": git_commit(),
            "promotion_rule": f"mean MAE below baseline AND beats baseline in >= {need} of {len(windows)} folds",
            "folds": fold_info, "per_fold": per_fold, "summary": summary, "selected_model": best, "holdout": None}

    if best:  # score once on the final period, after selection
        factory, drop = models[best]
        cols = [c for c in X.columns if c not in drop]
        h_start = pd.Timestamp(holdout)
        tr, te = X.index < h_start - gap, X.index >= h_start
        if te.any():
            m = factory().fit(X.loc[tr, cols], delta[tr])
            info["holdout"] = {"start": str(h_start), "n_rows": int(te.sum()),
                               "baseline": metrics(y[te], X.loc[te, "temp_now"]),
                               best: metrics(y[te], _score(m, X, y, cols, te))}
            if save:
                model_dir.mkdir(parents=True, exist_ok=True)
                joblib.dump({"model": m, "features": cols, "feature_version": FEATURE_VERSION, "horizon": HORIZON,
                             "predicts": "delta_from_temp_now", "name": best},
                            model_dir / f"temperature_h24_{best}_{datetime.now(timezone.utc):%Y%m%d_%H%M}.joblib")
    if save:
        eval_dir.mkdir(parents=True, exist_ok=True)
        (eval_dir / f"temperature_h24_backtest_{datetime.now(timezone.utc):%Y%m%d_%H%M}.json").write_text(
            json.dumps(info, indent=2, default=str))
    return info


def format_report(info: dict) -> str:
    s = info["summary"]
    lines = ["## Summary across folds (test MAE in degC)", "",
             "| model | mean test MAE | mean train MAE | gap | improvement vs baseline | folds won |", "|---|---|---|---|---|---|"]
    for name, v in s.items():
        lines.append(f"| {name} | {v['mean_test_mae']:.3f} | {v['mean_train_mae']:.3f} | "
                     f"{v['mean_test_mae'] - v['mean_train_mae']:+.3f} | {v['mean_improvement_pct']:+.1f}% | "
                     f"{v['folds_won']}/{v['n_folds']} |")
    heads = [f["test_start"] for f in info["per_fold"][BASELINE]]
    lines += ["", "## Test MAE per fold (test window start)", "", "| model | " + " | ".join(heads) + " |",
              "|---|" + "---|" * len(heads)]
    for name, folds in info["per_fold"].items():
        lines.append(f"| {name} | " + " | ".join(f"{f['mae']:.3f}" for f in folds) + " |")
    lines += ["", "Training rows per fold: " + ", ".join(str(f["n_train"]) for f in info["folds"]), "",
              f"Rule: {info['promotion_rule']}."]
    sel = info["selected_model"]
    lines.append(f"Selected: {sel}" if sel else "Selected: none (no model qualified, the baseline stays)")
    h = info["holdout"]
    if h:
        lines += ["", f"## Final holdout from {h['start'][:10]} ({h['n_rows']} rows, scored once)", "",
                  "| model | MAE | RMSE | R2 |", "|---|---|---|---|"]
        for name in ("baseline", sel):
            m = h[name]
            lines.append(f"| {name} | {m['mae']:.3f} | {m['rmse']:.3f} | {m['r2']:.3f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-cache", action="store_true")
    ap.add_argument("--fast", action="store_true", help="fewer trees (quick check)")
    args = ap.parse_args()
    df = load_data(args.use_cache)
    print(f"Loaded {len(df)} rows")
    info = run_backtest(df, fast=args.fast)
    text = format_report(info)
    print(text)
    (EVAL_DIR / "latest_backtest.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
