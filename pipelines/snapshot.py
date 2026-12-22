"""Small JSON snapshot for the dashboard: recent observations, forecasts and run status.
The hourly job publishes it to the `data` branch; the dashboard reads it, so the dashboard needs no secrets."""
import json
from pathlib import Path

import pandas as pd

OBS_COLS = ["temperature_c", "relative_humidity_pct", "precipitation_mm", "wind_speed_ms", "wind_direction_deg",
            "surface_pressure_hpa", "cloud_cover_pct", "aqi", "pm25", "pm10", "uv_index"]
LEDGER_TIME_COLS = ["forecast_origin_at", "forecast_target_at", "forecast_created_at"]
LEDGER_COLS = [*LEDGER_TIME_COLS, "predicted_value", "baseline_value", "status", "model_version"]
ATTRIBUTION = {
    "weather": "Weather data by Open-Meteo.com (CC BY 4.0). Values are ECMWF IFS model output, not station readings.",
    "air_quality": ("Contains CAMS ENSEMBLE data (Copernicus Atmosphere Monitoring Service), via Open-Meteo.com. "
                    "Modelled AQI on a ~45 km grid, native every 3 hours; other hours are interpolated."),
    "disclaimer": "Experimental student project. Not an official weather or air-quality warning."}


def normalize_ledger(df: pd.DataFrame) -> pd.DataFrame:
    """Ledger times as naive UTC, whether Hopsworks returned them tz-aware or not."""
    out = df.copy()
    for c in LEDGER_TIME_COLS:
        out[c] = pd.to_datetime(out[c], utc=True).dt.tz_localize(None)
    return out


def _records(df: pd.DataFrame) -> list:
    return json.loads(df.to_json(orient="records", date_format="iso"))  # NaN becomes null


def build_snapshot(df: pd.DataFrame, ledger: pd.DataFrame | None, errors: list[str],
                   model_version: int | None, now: pd.Timestamp | None = None) -> dict:
    now = now if now is not None else pd.Timestamp.now("UTC").tz_localize(None)
    d = df.sort_values("timestamp_utc")
    obs = d[["timestamp_utc", *[c for c in OBS_COLS if c in d.columns], "aq_is_native"]]
    forecasts = []
    if ledger is not None and len(ledger):
        l = normalize_ledger(ledger)
        l = l[l["forecast_target_at"] >= d["timestamp_utc"].min()]
        l = (l.sort_values(["forecast_target_at", "forecast_created_at"])
             .drop_duplicates("forecast_target_at", keep="last"))      # newest forecast per target hour
        forecasts = _records(l[LEDGER_COLS])
    return {"schema_version": 1, "generated_at": pd.Timestamp(now).isoformat(),
            "latest_observation_at": pd.Timestamp(d["timestamp_utc"].max()).isoformat(),
            "model_version": model_version, "errors": errors, "observations": _records(obs),
            "forecasts": forecasts, "attribution": ATTRIBUTION}


def write_snapshot(path: str, snap: dict) -> None:
    Path(path).write_text(json.dumps(snap), encoding="utf-8")
