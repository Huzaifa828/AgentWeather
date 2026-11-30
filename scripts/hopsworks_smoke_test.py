"""Phase 2, step 1: prove we can write to and read from the Hopsworks free plan.

Reads the API key from the environment (.env file); the key is never printed.
Writes a small feature group from your real downloaded data, reads it back, records timings.
Usage (PowerShell):  python -m scripts.hopsworks_smoke_test            # run the test
                     python -m scripts.hopsworks_smoke_test --cleanup  # also delete the test group
"""
import argparse
import os
import time
from importlib import metadata
from pathlib import Path

import pandas as pd

from config import settings
from ingestion.schemas import to_canonical

FG_NAME = "aw_smoke_test"


def latest_archive_csv() -> Path:
    files = sorted((settings.RAW_DIR / "openmeteo_archive").glob("*.csv"))
    if not files:
        raise FileNotFoundError("No archive CSV found. Run scripts.probe_coverage first.")
    return files[-1]


def build_sample(csv_path: Path, n: int = 2000) -> pd.DataFrame:
    """Last n real rows, canonical names, naive-UTC event time, integer primary key."""
    raw = pd.read_csv(csv_path)
    raw["time"] = pd.to_datetime(raw["time"], utc=True)
    df = to_canonical(raw, "openmeteo_archive").dropna(axis=1, how="all").tail(n).reset_index(drop=True)
    df["timestamp_utc"] = df["timestamp_utc"].dt.tz_convert("UTC").dt.tz_localize(None)
    df["ts_hour"] = (df["timestamp_utc"] - pd.Timestamp("1970-01-01")) // pd.Timedelta(hours=1)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cleanup", action="store_true")
    ap.add_argument("--format", default="DELTA", choices=["DELTA", "HUDI"],
                    help="Hopsworks time-travel format (DELTA needs the hops-deltalake package)")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv()
    key = os.getenv("HOPSWORKS_API_KEY")
    if not key or key == "replace_me":
        raise SystemExit("HOPSWORKS_API_KEY is not set. Put it in the .env file (never in code or chat).")

    import hopsworks  # imported late so unit tests do not need the package

    df = build_sample(latest_archive_csv())
    print(f"Sample: {len(df)} rows, {df['timestamp_utc'].min()} to {df['timestamp_utc'].max()} (UTC)")

    kwargs = {"api_key_value": key}
    if os.getenv("HOPSWORKS_PROJECT"):
        kwargs["project"] = os.getenv("HOPSWORKS_PROJECT")
    t0 = time.time()
    project = hopsworks.login(**kwargs)
    fs = project.get_feature_store()
    t_login = time.time() - t0
    print(f"Connected to project '{project.name}' in {t_login:.1f}s")

    fg = fs.get_or_create_feature_group(
        name=FG_NAME, version=1, primary_key=["ts_hour"], event_time="timestamp_utc",
        description="AgentWeather smoke test (real Open-Meteo rows)", online_enabled=False,
        time_travel_format=args.format)
    t0 = time.time()
    fg.insert(df, wait=True)
    t_insert = time.time() - t0
    print(f"Insert finished in {t_insert:.1f}s")

    t0 = time.time()
    back = fg.read()
    t_read = time.time() - t0
    ok = len(back) == len(df) and back["ts_hour"].nunique() == len(df)
    print(f"Read back {len(back)} rows in {t_read:.1f}s -> {'MATCH' if ok else 'MISMATCH'}")

    # Idempotence check: inserting the same rows again must not create duplicates
    fg.insert(df, wait=True)
    again = fg.read()
    print(f"After re-insert: {len(again)} rows, {again['ts_hour'].nunique()} unique keys")

    report = [
        "# Hopsworks smoke test", "",
        f"- Python {os.sys.version.split()[0]}, hopsworks {metadata.version('hopsworks')}",
        f"- Project: {project.name}; time-travel format: {args.format}",
        f"- Rows written: {len(df)}; read back: {len(back)}; match: {ok}",
        f"- After re-insert: {len(again)} rows, {again['ts_hour'].nunique()} unique keys",
        f"- Timings (s): login {t_login:.1f}, insert {t_insert:.1f}, read {t_read:.1f}",
    ]
    out = settings.REPORT_DIR / "hopsworks_smoke_test.md"
    out.write_text("\n".join(report), encoding="utf-8")
    print(f"Saved {out}")

    if args.cleanup:
        fg.delete()
        print("Test feature group deleted.")


if __name__ == "__main__":
    main()
