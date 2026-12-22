"""Produce the 24-hour-ahead temperature forecast from the latest stored hour and log it to the ledger.

  python -m forecasting.inference --dry-run                      # forecast with the production model, print only
  python -m forecasting.inference                                # also write to the Hopsworks forecast_ledger
  python -m forecasting.inference --use-cache --model-file models\\temperature_h24_....joblib --dry-run
"""
import argparse
import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from training.dataset import FEATURE_VERSION, HORIZON, build_features, prepare_index
from training.train_temperature import load_data

STALE_AFTER_HOURS = 3
EPOCH = pd.Timestamp("1970-01-01")


def utc_now() -> pd.Timestamp:
    return pd.Timestamp.now("UTC").tz_localize(None)


def forecast_id(origin, model_version) -> str:
    hours = int((origin - EPOCH) // pd.Timedelta(hours=1))
    return f"temperature_c_h{HORIZON}_o{hours}_v{model_version}"


def make_record(origin, pred, baseline, model_name, model_version, feature_version, now, status) -> dict:
    return {"forecast_id": forecast_id(origin, model_version),
            "location": "Karachi", "forecast_created_at": now, "forecast_origin_at": origin,
            "forecast_target_at": origin + pd.Timedelta(hours=HORIZON), "horizon_hours": HORIZON,
            "metric": "temperature_c", "predicted_value": float(pred), "baseline_value": float(baseline),
            "unit": "degC", "model_name": model_name, "model_version": int(model_version),
            "feature_version": feature_version,
            "source_context": json.dumps(["open_meteo_ecmwf_ifs"]), "status": status}


def forecast_from_artifact(df: pd.DataFrame, artifact: dict, model_version: int, now: pd.Timestamp | None = None) -> dict:
    now = now if now is not None else utc_now()
    X = build_features(prepare_index(df)).dropna()
    if X.empty:
        raise ValueError("no complete feature row available")
    cols = artifact["features"]
    missing = set(cols) - set(X.columns)
    if missing:
        raise ValueError(f"features missing for this model: {sorted(missing)}")
    row = X.iloc[[-1]]
    origin = row.index[0]
    pred = float(row["temp_now"].iloc[0] + artifact["model"].predict(row[cols])[0])
    if not np.isfinite(pred) or not -60 <= pred <= 60:
        raise ValueError(f"implausible prediction: {pred}")
    age_h = (now - origin) / pd.Timedelta(hours=1)
    status = "success" if age_h <= STALE_AFTER_HOURS else "stale_input"
    return make_record(origin, pred, row["temp_now"].iloc[0], artifact.get("name", "ridge_alpha_100"),
                       model_version, artifact.get("feature_version", FEATURE_VERSION), now, status)


def catch_up_records(df: pd.DataFrame, artifact: dict, model_version: int, existing_ids: set,
                     now: pd.Timestamp | None = None) -> list[dict]:
    """Forecasts for recent hours that a skipped run never made, computed by the model from stored data.

    Only origins whose target time is still in the future are filled (origin > now - 24h), so these are
    genuine forecasts, not hindcasts. Each row is labelled `late_backfill` and keeps its real created-at
    time. Features at an origin use only data up to that origin, exactly as an on-time run would have."""
    now = now if now is not None else utc_now()
    X = build_features(prepare_index(df)).dropna()
    if X.empty:
        return []
    cols = artifact["features"]
    missing = set(cols) - set(X.columns)
    if missing:
        raise ValueError(f"features missing for this model: {sorted(missing)}")
    cand = X[(X.index > now - pd.Timedelta(hours=HORIZON)) & (X.index < X.index.max())]
    todo = [o for o in cand.index if forecast_id(o, model_version) not in existing_ids]
    if not todo:
        return []
    sub = cand.loc[todo]
    preds = sub["temp_now"] + artifact["model"].predict(sub[cols])
    name, fv = artifact.get("name", "ridge_alpha_100"), artifact.get("feature_version", FEATURE_VERSION)
    return [make_record(o, p, b, name, model_version, fv, now, "late_backfill")
            for o, p, b in zip(sub.index, preds, sub["temp_now"]) if np.isfinite(p) and -60 <= p <= 60]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-cache", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model-file", help="local joblib instead of the registry (testing only)")
    args = ap.parse_args()

    project = fs = None
    if not args.use_cache or not (args.dry_run and args.model_file):
        from feature_store import hopsworks_io as hio
        project = hio.connect_project()
        fs = project.get_feature_store()
    if args.use_cache:
        df = load_data(True)
    else:
        df = fs.get_feature_group(hio.FG_NAME, hio.FG_VERSION).read()

    if args.model_file:
        artifact, version = joblib.load(args.model_file), 0
    else:
        from training.registry import load_production
        artifact, version = load_production(project.get_model_registry(), os.getenv("PRODUCTION_VERSION"))
        if artifact is None:
            raise SystemExit("No production model registered yet. Run training.daily_train first.")
    rec = forecast_from_artifact(df, artifact, version)
    print(json.dumps(rec, indent=2, default=str))
    if rec["status"] != "success":
        print(f"WARNING: status={rec['status']} (latest input hour is older than {STALE_AFTER_HOURS} h)")
    if args.dry_run:
        print("Dry run: ledger not written.")
        return
    from feature_store import hopsworks_io as hio
    hio.write(hio.get_ledger_fg(fs), pd.DataFrame([rec]))
    print("Ledger written.")


if __name__ == "__main__":
    main()
