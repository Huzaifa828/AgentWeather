"""Phase 2c: train and evaluate temperature +24h models against the naive baseline.

  python -m training.train_temperature              # reads observations_hourly from Hopsworks (and caches it)
  python -m training.train_temperature --use-cache  # reuse the local cache, no Hopsworks login
Naive baseline (the brief): the value from 24 hours before the target, i.e. the temperature now.
Models predict the change from now (target - temp_now). Selection uses VALIDATION MAE only; the test
period is reported, never used to choose. Registry and promotion against production come in Phase 2d.
"""
import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import settings
from training.dataset import FEATURE_VERSION, HORIZON, assemble, chrono_split

CACHE = settings.ROOT / "data" / "cache" / "observations_hourly.csv"
MODEL_DIR = settings.ROOT / "models"
EVAL_DIR = settings.ROOT / "reports" / "model_evaluation"


def metrics(y, p) -> dict:
    return {"mae": float(mean_absolute_error(y, p)), "rmse": float(np.sqrt(mean_squared_error(y, p))),
            "r2": float(r2_score(y, p))}


def candidates(seed: int, fast: bool = False) -> dict:
    c = {f"ridge_alpha_{a}": make_pipeline(StandardScaler(), Ridge(alpha=a)) for a in (0.1, 1, 10, 100)}
    c["random_forest"] = RandomForestRegressor(n_estimators=30 if fast else 200, max_depth=12, min_samples_leaf=5,
                                               n_jobs=-1, random_state=seed)
    return c


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL,
                                       cwd=settings.ROOT).decode().strip()
    except Exception:
        return "unknown"


def run_training(df: pd.DataFrame, model_dir: Path = MODEL_DIR, eval_dir: Path = EVAL_DIR, seed: int = 42,
                 fast: bool = False) -> dict:
    X, y, X_forecast = assemble(df)
    tr, va, te = chrono_split(X.index)
    delta = y - X["temp_now"]
    parts = {"train": tr, "val": va, "test": te}

    res = {"baseline_naive": {s: metrics(y[m], X.loc[m, "temp_now"]) for s, m in parts.items()}}
    fitted = {}
    for name, model in candidates(seed, fast).items():
        model.fit(X[tr], delta[tr])
        fitted[name] = model
        res[name] = {s: metrics(y[m], X.loc[m, "temp_now"] + model.predict(X[m]))
                     for s, m in parts.items() if s != "train"}
    best = min(fitted, key=lambda n: res[n]["val"]["mae"])  # validation only
    base_val = res["baseline_naive"]["val"]["mae"]
    info = {
        "target": f"temperature_c at t+{HORIZON}h", "feature_version": FEATURE_VERSION, "seed": seed,
        "trained_at": datetime.now(timezone.utc).isoformat(), "code_commit": git_commit(),
        "rows": {s: int(m.sum()) for s, m in parts.items()}, "forecast_only_rows": int(len(X_forecast)),
        "intervals": {s: [str(X.index[m].min()), str(X.index[m].max())] for s, m in parts.items()},
        "selected_model": best, "selected_params": fitted[best].get_params(deep=False) if best == "random_forest"
        else {"alpha": float(fitted[best][-1].alpha)},
        "beats_baseline_on_validation": bool(res[best]["val"]["mae"] < base_val),
        "val_mae_improvement_pct": round(100 * (1 - res[best]["val"]["mae"] / base_val), 2),
        "metrics": res,
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    model_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": fitted[best], "features": list(X.columns), "feature_version": FEATURE_VERSION,
                 "horizon": HORIZON, "predicts": "delta_from_temp_now"}, model_dir / f"temperature_h24_{stamp}.joblib")
    (eval_dir / f"temperature_h24_{stamp}.json").write_text(json.dumps(info, indent=2, default=str))
    return info


def format_table(info: dict) -> str:
    rows = ["| model | val MAE | val RMSE | val R2 | test MAE | test RMSE | test R2 |", "|---|---|---|---|---|---|---|"]
    for name, m in info["metrics"].items():
        v, t = m["val"], m["test"]
        rows.append(f"| {name} | {v['mae']:.3f} | {v['rmse']:.3f} | {v['r2']:.3f} | "
                    f"{t['mae']:.3f} | {t['rmse']:.3f} | {t['r2']:.3f} |")
    return "\n".join(rows)


def load_data(use_cache: bool) -> pd.DataFrame:
    if use_cache:
        return pd.read_csv(CACHE)
    from feature_store import hopsworks_io as hio
    fs = hio.connect()
    df = fs.get_feature_group(hio.FG_NAME, hio.FG_VERSION).read()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-cache", action="store_true")
    args = ap.parse_args()
    df = load_data(args.use_cache)
    print(f"Loaded {len(df)} rows")
    info = run_training(df)
    print(f"Rows: {info['rows']}; forecast-only rows: {info['forecast_only_rows']}")
    for s, (a, b) in info["intervals"].items():
        print(f"  {s}: {a} to {b}")
    print(format_table(info))
    print(f"Selected on validation: {info['selected_model']}; beats naive baseline: "
          f"{info['beats_baseline_on_validation']} (val MAE {info['val_mae_improvement_pct']}% better)")


if __name__ == "__main__":
    main()
