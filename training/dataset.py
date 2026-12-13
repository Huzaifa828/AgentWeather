"""Features, 24-hour-ahead target and chronological split. Past information only (no leakage).

Row t describes conditions at hour t. Target = temperature at t+24h, found by timestamp (not by row
shift) so a gap in the data can never silently turn "24 rows ahead" into something other than 24 hours.
The newest 24 hours have no target yet: they are returned separately and used for forecasting only.
"""
import numpy as np
import pandas as pd

FEATURE_VERSION = "v1"
HORIZON = 24
PASS_THROUGH = ["relative_humidity_pct", "precipitation_mm", "wind_speed_ms",
                "surface_pressure_hpa", "cloud_cover_pct"]


def prepare_index(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["timestamp_utc"] = pd.to_datetime(d["timestamp_utc"], utc=True).dt.tz_localize(None)
    return (d.drop_duplicates("timestamp_utc", keep="last").sort_values("timestamp_utc")
            .set_index("timestamp_utc"))


def _lag(s: pd.Series, hours: int) -> np.ndarray:
    return s.reindex(s.index - pd.Timedelta(hours=hours)).to_numpy()


def build_features(d: pd.DataFrame) -> pd.DataFrame:
    idx = d.index
    t = d["temperature_c"]
    out = pd.DataFrame(index=idx)
    out["temp_now"] = t
    for col in PASS_THROUGH:
        out[col] = d[col]
    rad = np.deg2rad(d["wind_direction_deg"])
    out["wind_dir_sin"], out["wind_dir_cos"] = np.sin(rad), np.cos(rad)
    for h in (1, 3, 6, 12, 24):
        out[f"temp_lag_{h}h"] = _lag(t, h)
    r = t.rolling("24h", min_periods=20)  # window (t-24h, t]: current and past values only
    out["temp_mean_24h"], out["temp_min_24h"] = r.mean(), r.min()
    out["temp_max_24h"], out["temp_std_24h"] = r.max(), r.std()
    out["pressure_change_3h"] = d["surface_pressure_hpa"].to_numpy() - _lag(d["surface_pressure_hpa"], 3)
    out["precip_sum_6h"] = d["precipitation_mm"].rolling("6h", min_periods=5).sum()
    hour, doy = idx.hour + idx.minute / 60, idx.dayofyear
    out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    out["doy_sin"], out["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    return out


def make_target(d: pd.DataFrame, col: str = "temperature_c", horizon: int = HORIZON) -> pd.Series:
    vals = d[col].reindex(d.index + pd.Timedelta(hours=horizon)).to_numpy()
    return pd.Series(vals, index=d.index, name=f"target_{col}_h{horizon}")


def assemble(df: pd.DataFrame):
    """Return (X, y) for labelled rows and X_forecast for the newest unlabelled rows."""
    d = prepare_index(df)
    X, y = build_features(d), make_target(d)
    complete = X.notna().all(axis=1)
    return X[complete & y.notna()], y[complete & y.notna()], X[complete & y.isna()]


def chrono_split(index: pd.DatetimeIndex, train_frac=0.7, val_frac=0.2, horizon=HORIZON):
    """Chronological masks with a purge gap: no train/val label time reaches into the next period."""
    n = len(index)
    b1, b2 = index[int(n * train_frac)], index[int(n * (train_frac + val_frac))]
    gap = pd.Timedelta(hours=horizon)
    return (index < b1 - gap), ((index >= b1) & (index < b2 - gap)), (index >= b2)
