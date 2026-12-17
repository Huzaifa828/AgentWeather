"""Hourly job: ingest the latest hours into Hopsworks, then forecast 24 h ahead and log to the ledger.

  python -m pipelines.hourly --dry-run   # fetch, validate, forecast; write nothing
  python -m pipelines.hourly             # the real run (what GitHub Actions calls)
The forecast is computed from the freshly fetched 3-day window (features need only 24 h of history),
so no extra Hopsworks read is needed. Each step is isolated: a failed observation write does not stop
the forecast, and the job exits non-zero if anything failed so the workflow run shows red.
"""
import argparse
import json
import os
import sys

import pandas as pd


def run_once(df: pd.DataFrame, write_observations, make_and_write_forecast) -> list[str]:
    errors = []
    for label, step in (("observations", write_observations), ("forecast", make_and_write_forecast)):
        try:
            step(df)
            print(f"{label}: ok")
        except Exception as exc:  # isolate steps; report all failures at the end
            errors.append(f"{label}: {type(exc).__name__}: {str(exc)[:300]}")
            print(f"{label}: FAILED")
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--past-days", type=int, default=3)
    args = ap.parse_args()

    from feature_store import hopsworks_io as hio
    from forecasting.inference import forecast_from_artifact
    from pipelines.ingest import build_frame, get_recent, summarize
    from training.registry import load_production

    weather, aq = get_recent(args.past_days)
    df = build_frame(weather, aq)
    print(summarize(df))

    project = hio.connect_project()
    fs, mr = project.get_feature_store(), project.get_model_registry()

    def write_obs(d):
        if args.dry_run:
            print("dry run: observations not written")
        else:
            hio.write(hio.get_observations_fg(fs), d)

    def forecast(d):
        art, ver = load_production(mr, os.getenv("PRODUCTION_VERSION"))
        if art is None:
            raise RuntimeError("no production model registered")
        rec = forecast_from_artifact(d, art, ver)
        print(json.dumps(rec, indent=2, default=str))
        if not args.dry_run:
            hio.write(hio.get_ledger_fg(fs), pd.DataFrame([rec]))

    errors = run_once(df, write_obs, forecast)
    if errors:
        print("\n".join(errors))
        sys.exit(1)


if __name__ == "__main__":
    main()
