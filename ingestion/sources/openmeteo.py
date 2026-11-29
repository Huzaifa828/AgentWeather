"""Open-Meteo clients (weather archive, air quality, historical forecast).

Data-type labels are kept per dataset so sources are never blended unlabelled.
Attribution: "Weather data by Open-Meteo.com" (CC BY 4.0); air quality is CAMS-based.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from config import settings
from ingestion.http_client import ApiError, get_json

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Dataset:
    name: str
    url: str
    data_type: str  # reanalysis | modelled | forecast  (to be confirmed by probe)
    attribution: str
    extra_params: dict = field(default_factory=dict)
    native_step_hours: int = 1  # native temporal resolution of the underlying model
    model: str = ""            # pinned provider model, so a changed default cannot silently change our data


ARCHIVE = Dataset(
    "openmeteo_archive", "https://archive-api.open-meteo.com/v1/archive",
    "modelled", "Weather data by Open-Meteo.com (CC BY 4.0)",
    {"wind_speed_unit": "ms", "models": "ecmwf_ifs"}, model="ecmwf_ifs")
# Probe result (2026-11-26): the archive default is identical to ecmwf_ifs / best_match and differs from
# era5, era5_land and era5_ensemble, so it is operational ECMWF IFS model output, not ERA5 reanalysis.
AIR_QUALITY = Dataset(
    "openmeteo_air_quality", "https://air-quality-api.open-meteo.com/v1/air-quality",
    "modelled", "Contains CAMS ENSEMBLE data (Copernicus Atmosphere Monitoring Service), via Open-Meteo.com (CC BY 4.0)",
    {"domains": "cams_global"}, native_step_hours=3, model="cams_global")  # CAMS global: ~0.4 deg, 3-hourly, interpolated to hourly by the API
HISTORICAL_FORECAST = Dataset(
    "openmeteo_historical_forecast", "https://historical-forecast-api.open-meteo.com/v1/forecast",
    "forecast", "Weather data by Open-Meteo.com (CC BY 4.0)", {"wind_speed_unit": "ms"})
# Live/recent weather (forecast API with past_days). Used at inference time.
FORECAST = Dataset(
    "openmeteo_forecast", "https://api.open-meteo.com/v1/forecast",
    "forecast", "Weather data by Open-Meteo.com (CC BY 4.0)",
    {"wind_speed_unit": "ms", "models": "ecmwf_ifs"}, model="ecmwf_ifs")
DATASETS = {d.name: d for d in (ARCHIVE, AIR_QUALITY, HISTORICAL_FORECAST, FORECAST)}

ARCHIVE_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m",
                "wind_direction_10m", "surface_pressure", "cloud_cover", "uv_index"]
AIR_VARS = ["us_aqi", "pm2_5", "pm10", "nitrogen_dioxide", "sulphur_dioxide",
            "carbon_monoxide", "ozone", "uv_index"]
HIST_FORECAST_VARS = ["temperature_2m", "precipitation_probability", "uv_index"]
# Weather variables shared by archive (training) and forecast API (live inference).
WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m",
                "wind_direction_10m", "surface_pressure", "cloud_cover"]


def date_chunks(start: date, end: date, days: int = settings.CHUNK_DAYS):
    """Yield inclusive (start, end) windows of at most `days` days."""
    cur = start
    while cur <= end:
        stop = min(cur + timedelta(days=days - 1), end)
        yield cur, stop
        cur = stop + timedelta(days=1)


def parse_hourly(payload: dict, variables: list[str], model: str = "") -> tuple[pd.DataFrame, dict]:
    """Turn an API payload into a DataFrame with a UTC time column. Nulls stay NaN."""
    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        raise ApiError("response has no hourly/time block")
    n = len(hourly["time"])
    data = {}
    for var in variables:
        values = hourly.get(var)
        if values is None and model:  # some responses suffix the variable with the model name
            values = hourly.get(f"{var}_{model}")
        if values is None:
            continue
        if len(values) != n:
            raise ApiError(f"length mismatch for {var}: {len(values)} vs {n}")
        data[var] = values
    df = pd.DataFrame(data)
    df.insert(0, "time", pd.to_datetime(hourly["time"], utc=True))
    meta = {
        "grid_latitude": payload.get("latitude"),
        "grid_longitude": payload.get("longitude"),
        "elevation": payload.get("elevation"),
        "units": payload.get("hourly_units", {}),
    }
    return df, meta


def fetch_hourly(dataset: Dataset, variables: list[str], start: date, end: date,
                 lat: float = settings.LATITUDE, lon: float = settings.LONGITUDE):
    """Fetch [start, end] in chunks. Re-running the same range yields identical rows (idempotent)."""
    frames, meta = [], {}
    for lo, hi in date_chunks(start, end):
        params = {
            "latitude": lat, "longitude": lon, "hourly": ",".join(variables),
            "start_date": lo.isoformat(), "end_date": hi.isoformat(),
            "timezone": settings.TIMEZONE, **dataset.extra_params,
        }
        payload = get_json(dataset.url, params, timeout=settings.HTTP_TIMEOUT_S,
                           max_retries=settings.HTTP_MAX_RETRIES)
        df, meta = parse_hourly(payload, variables, dataset.model)
        frames.append(df)
        time.sleep(settings.PAUSE_BETWEEN_CALLS_S)
    if not frames:
        return pd.DataFrame(columns=["time", *variables]), meta
    out = (pd.concat(frames).drop_duplicates("time", keep="last")
           .sort_values("time").reset_index(drop=True))
    out["source"] = dataset.name
    out["data_type"] = dataset.data_type
    out["model"] = dataset.model
    out["retrieved_at"] = datetime.now(timezone.utc).isoformat()
    meta["attribution"] = dataset.attribution
    return out, meta


def flag_native_step(df: pd.DataFrame, dataset: Dataset) -> pd.DataFrame:
    """Mark rows that sit on the model's native time grid (UTC hour divisible by the native step).
    Rows off the grid are interpolated by the provider and must not be used as ground-truth labels."""
    out = df.copy()
    out["is_native_step"] = (out["time"].dt.hour % dataset.native_step_hours == 0)
    return out


def fetch_recent(dataset: Dataset, variables: list[str], past_days: int = 3, forecast_days: int = 1,
                 lat: float = settings.LATITUDE, lon: float = settings.LONGITUDE):
    """Latest data window (past_days + forecast_days) for live ingestion."""
    params = {"latitude": lat, "longitude": lon, "hourly": ",".join(variables),
              "past_days": past_days, "forecast_days": forecast_days,
              "timezone": settings.TIMEZONE, **dataset.extra_params}
    payload = get_json(dataset.url, params, timeout=settings.HTTP_TIMEOUT_S,
                       max_retries=settings.HTTP_MAX_RETRIES)
    df, meta = parse_hourly(payload, variables, dataset.model)
    df = df.drop_duplicates("time", keep="last").sort_values("time").reset_index(drop=True)
    df["source"] = dataset.name
    df["data_type"] = dataset.data_type
    df["model"] = dataset.model
    df["retrieved_at"] = datetime.now(timezone.utc).isoformat()
    meta["attribution"] = dataset.attribution
    return df, meta
