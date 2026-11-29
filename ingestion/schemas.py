"""Canonical hourly schema: provider variable -> canonical name/unit, plus range validation.
Time is UTC everywhere internally; convert to Asia/Karachi only for display."""
from __future__ import annotations

import pandas as pd

# provider variable -> (canonical name, unit)
CANONICAL = {
    "openmeteo_archive": {
        "temperature_2m": ("temperature_c", "degC"),
        "relative_humidity_2m": ("relative_humidity_pct", "%"),
        "precipitation": ("precipitation_mm", "mm/h"),
        "wind_speed_10m": ("wind_speed_ms", "m/s"),
        "wind_direction_10m": ("wind_direction_deg", "deg"),
        "surface_pressure": ("surface_pressure_hpa", "hPa"),
        "cloud_cover": ("cloud_cover_pct", "%"),
    },
    "openmeteo_air_quality": {
        "us_aqi": ("aqi", "US AQI"),
        "pm2_5": ("pm25", "ug/m3"),
        "pm10": ("pm10", "ug/m3"),
        "nitrogen_dioxide": ("no2", "ug/m3"),
        "sulphur_dioxide": ("so2", "ug/m3"),
        "carbon_monoxide": ("co", "ug/m3"),
        "ozone": ("o3", "ug/m3"),
        "uv_index": ("uv_index", "index"),
    },
}
CANONICAL["openmeteo_forecast"] = CANONICAL["openmeteo_archive"]  # same variables, live source

# canonical name -> (min, max) plausible physical range (inclusive)
RANGES = {
    "temperature_c": (-60, 60), "relative_humidity_pct": (0, 100), "precipitation_mm": (0, 500),
    "wind_speed_ms": (0, 80), "wind_direction_deg": (0, 360), "surface_pressure_hpa": (800, 1100),
    "cloud_cover_pct": (0, 100), "aqi": (0, 500), "pm25": (0, 2000), "pm10": (0, 5000),
    "no2": (0, 2000), "so2": (0, 3000), "co": (0, 100000), "o3": (0, 1000), "uv_index": (0, 20),
}
META_COLS = ["source", "data_type", "model", "retrieved_at", "is_native_step"]


def to_canonical(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Rename provider columns to canonical names and time -> timestamp_utc. Unknown columns are kept."""
    mapping = CANONICAL[dataset_name]
    out = df.rename(columns={k: v[0] for k, v in mapping.items() if k in df.columns})
    out = out.rename(columns={"time": "timestamp_utc"})
    if str(out["timestamp_utc"].dt.tz) != "UTC":
        raise ValueError("timestamp_utc must be timezone-aware UTC")
    return out


def validate(df: pd.DataFrame) -> list[str]:
    """Return human-readable violations (empty list = clean). NaN is allowed (missing is not zero)."""
    problems = []
    if df["timestamp_utc"].duplicated().any():
        problems.append("duplicate timestamps")
    for col, (lo, hi) in RANGES.items():
        if col in df.columns:
            bad = int(((df[col] < lo) | (df[col] > hi)).sum())
            if bad:
                problems.append(f"{col}: {bad} values outside [{lo}, {hi}]")
    return problems
