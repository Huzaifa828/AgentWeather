"""Phase 2b: fetch Karachi weather + air quality and upsert into Hopsworks `observations_hourly`.

  python -m pipelines.ingest --mode backfill --dry-run     # build + inspect, no write
  python -m pipelines.ingest --mode backfill               # one-time history (default 2024-11-19 .. yesterday)
  python -m pipelines.ingest --mode hourly                 # latest hours; re-fetches 3 days so missed runs self-heal
Same transformation code serves backfill and live data, so training and serving see identical features.
"""
import argparse
import logging
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from ingestion.schemas import CANONICAL, to_canonical, validate
from ingestion.sources import openmeteo as om

log = logging.getLogger("ingest")
WEATHER_COLS = [v[0] for v in CANONICAL["openmeteo_archive"].values()]
AQ_COLS = [v[0] for v in CANONICAL["openmeteo_air_quality"].values()]
VALUE_COLS = WEATHER_COLS + AQ_COLS
BACKFILL_START = date(2024, 11, 19)


class DataQualityError(RuntimeError):
    """Raised when fetched data fails validation; nothing is written."""


def build_frame(weather: pd.DataFrame, aq: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """Join weather and air quality on UTC hour. Missing stays NaN; future hours are dropped."""
    now = now or datetime.now(timezone.utc)
    cutoff = pd.Timestamp(now).tz_convert("UTC").floor("h")

    src = str(weather["source"].iloc[0])
    w = to_canonical(weather, src)
    w = w[["timestamp_utc"] + [c for c in WEATHER_COLS if c in w.columns]]

    a = to_canonical(om.flag_native_step(aq, om.AIR_QUALITY), "openmeteo_air_quality")
    a = a[["timestamp_utc", "is_native_step"] + [c for c in AQ_COLS if c in a.columns]]
    a = a.rename(columns={"is_native_step": "aq_is_native"})

    df = w.merge(a, on="timestamp_utc", how="outer").sort_values("timestamp_utc")
    df = df[df["timestamp_utc"] <= cutoff]
    df = df.dropna(subset=[c for c in VALUE_COLS if c in df.columns], how="all")
    df = df.drop_duplicates("timestamp_utc", keep="last").reset_index(drop=True)
    df["aq_is_native"] = df["aq_is_native"].eq(True)
    df["weather_source"] = src

    problems = validate(df)
    if problems:
        raise DataQualityError("; ".join(problems))

    df["timestamp_utc"] = df["timestamp_utc"].dt.tz_convert("UTC").dt.tz_localize(None)
    df["ts_hour"] = (df["timestamp_utc"] - pd.Timestamp("1970-01-01")) // pd.Timedelta(hours=1)
    df["ingested_at"] = pd.Timestamp(now).tz_convert("UTC").tz_localize(None)
    return df


def get_backfill(start: date, end: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    w, _ = om.fetch_hourly(om.ARCHIVE, om.WEATHER_VARS, start, end)
    a, _ = om.fetch_hourly(om.AIR_QUALITY, om.AIR_VARS, start, end)
    return w, a


def get_recent(past_days: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    w, _ = om.fetch_recent(om.FORECAST, om.WEATHER_VARS, past_days=past_days, forecast_days=1)
    a, _ = om.fetch_recent(om.AIR_QUALITY, om.AIR_VARS, past_days=past_days, forecast_days=1)
    return w, a


def summarize(df: pd.DataFrame) -> str:
    miss = df[[c for c in VALUE_COLS if c in df.columns]].isna().mean().mul(100).round(2)
    return (f"rows={len(df)}, {df['timestamp_utc'].min()} to {df['timestamp_utc'].max()} UTC, "
            f"native AQ rows={int(df['aq_is_native'].sum())}\nmissing % per column:\n{miss.to_string()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["backfill", "hourly"], required=True)
    ap.add_argument("--start", help="backfill start YYYY-MM-DD")
    ap.add_argument("--end", help="backfill end YYYY-MM-DD (default: yesterday UTC)")
    ap.add_argument("--past-days", type=int, default=3, help="hourly mode lookback")
    ap.add_argument("--dry-run", action="store_true", help="fetch and validate, do not write")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.mode == "backfill":
        end = date.fromisoformat(args.end) if args.end else datetime.now(timezone.utc).date() - timedelta(days=1)
        start = date.fromisoformat(args.start) if args.start else BACKFILL_START
        log.info("Backfill %s to %s", start, end)
        weather, aq = get_backfill(start, end)
    else:
        log.info("Hourly run, lookback %d days", args.past_days)
        weather, aq = get_recent(args.past_days)

    df = build_frame(weather, aq)
    print(summarize(df))
    if args.dry_run:
        print("Dry run: nothing written.")
        return

    from feature_store import hopsworks_io as hio
    fs = hio.connect()
    fg = hio.get_observations_fg(fs)
    hio.write(fg, df)
    print("Verification:", hio.verify(fg, df))


if __name__ == "__main__":
    main()
