"""Thin Hopsworks wrapper. HUDI format is used because DELTA needs a package with no Windows build."""
import logging
import os
import time

import pandas as pd

log = logging.getLogger(__name__)
FG_NAME = "observations_hourly"
FG_VERSION = 1
LEDGER_NAME = "forecast_ledger"


def connect_project():
    """Log in with the API key from the environment (.env). The key is never printed."""
    from dotenv import load_dotenv
    load_dotenv()
    key = os.getenv("HOPSWORKS_API_KEY")
    if not key or key == "replace_me":
        raise SystemExit("HOPSWORKS_API_KEY is not set (put it in .env or a GitHub secret).")
    import hopsworks
    kwargs = {"api_key_value": key}
    if os.getenv("HOPSWORKS_PROJECT"):
        kwargs["project"] = os.getenv("HOPSWORKS_PROJECT")
    return hopsworks.login(**kwargs)


def connect():
    return connect_project().get_feature_store()


def get_observations_fg(fs):
    return fs.get_or_create_feature_group(
        name=FG_NAME, version=FG_VERSION, primary_key=["ts_hour"], event_time="timestamp_utc",
        online_enabled=False, time_travel_format="HUDI",
        description=("Hourly Karachi weather (ECMWF IFS via Open-Meteo, source in weather_source) joined "
                     "with CAMS air quality (3-hourly native, interpolated to hourly; use only rows with "
                     "aq_is_native=True as labels). All values are modelled, not station readings. UTC."))


def get_ledger_fg(fs):
    """Append-only forecast ledger. The key includes the model version, so forecasts made by different
    models never overwrite each other; re-running the same forecast just upserts an identical row."""
    return fs.get_or_create_feature_group(
        name=LEDGER_NAME, version=1, primary_key=["forecast_id"], event_time="forecast_origin_at",
        online_enabled=False, time_travel_format="HUDI",
        description=("Every forecast made: one row per metric, horizon, forecast origin and model version. "
                     "Times are UTC. Used later to match forecasts to actuals for drift monitoring."))


def _default_retry_exceptions() -> tuple:
    """Errors worth retrying: network drops/timeouts, and Hopsworks failing to start its job."""
    import requests
    excs = [requests.exceptions.ConnectionError, requests.exceptions.Timeout]
    try:
        from hopsworks_common.client.exceptions import RestAPIError
        excs.append(RestAPIError)
    except ImportError:
        pass
    return tuple(excs)


def write(fg, df: pd.DataFrame, retries: int = 3, wait_s: int = 60, retry_on: tuple | None = None,
          wait: bool | None = None) -> None:
    """Upsert by primary key, so a retry can never create duplicates.
    wait=True (default) blocks until Hopsworks has stored the rows (about 2-3 minutes). Set the environment
    variable HOPSWORKS_WAIT=false to return as soon as the job is started: far fewer CI minutes, but a
    failed storage job is then not noticed by this run (the next hourly run rewrites the last 3 days)."""
    if wait is None:
        wait = os.getenv("HOPSWORKS_WAIT", "true").strip().lower() != "false"
    retry_on = retry_on or _default_retry_exceptions()
    log.info("Writing %d rows to %s", len(df), getattr(fg, "name", FG_NAME))
    for attempt in range(1, retries + 1):
        try:
            fg.insert(df, wait=wait)
            return
        except retry_on as exc:
            log.warning("Hopsworks write failed (attempt %d/%d): %s", attempt, retries, str(exc)[:200])
            if attempt == retries:
                raise
            time.sleep(wait_s * attempt)


def verify(fg, written: pd.DataFrame) -> dict:
    back = fg.read()
    stats = {"rows_in_store": len(back), "unique_keys": int(back["ts_hour"].nunique()),
             "all_written_present": set(written["ts_hour"]) <= set(back["ts_hour"]),
             "first": str(back["timestamp_utc"].min()), "last": str(back["timestamp_utc"].max())}
    return stats
