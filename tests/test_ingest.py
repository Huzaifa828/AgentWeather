from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from pipelines.ingest import DataQualityError, build_frame

NOW = datetime(2025, 1, 2, 3, 30, tzinfo=timezone.utc)


def frames(hours=6, start="2025-01-02T00:00", humidity=50.0):
    t = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    w = pd.DataFrame({"time": t, "temperature_2m": np.arange(hours) + 20.0,
                      "relative_humidity_2m": humidity, "source": "openmeteo_forecast"})
    a = pd.DataFrame({"time": t, "us_aqi": np.arange(hours) + 100.0, "pm2_5": 30.0,
                      "source": "openmeteo_air_quality"})
    return w, a


def test_future_hours_dropped_and_keys_unique():
    df = build_frame(*frames(hours=6), now=NOW)
    assert df["timestamp_utc"].max() == pd.Timestamp("2025-01-02 03:00")  # 04:00, 05:00 dropped
    assert df["ts_hour"].is_unique and df["ts_hour"].diff().dropna().eq(1).all()
    assert df["timestamp_utc"].dt.tz is None


def test_native_flag_on_three_hour_grid():
    df = build_frame(*frames(hours=4), now=NOW)
    assert df["aq_is_native"].tolist() == [True, False, False, True]


def test_missing_stays_nan_not_zero():
    w, a = frames(hours=4)
    w.loc[1, "temperature_2m"] = np.nan
    df = build_frame(w, a, now=NOW)
    assert np.isnan(df.loc[1, "temperature_c"])


def test_out_of_range_is_rejected():
    with pytest.raises(DataQualityError, match="relative_humidity_pct"):
        build_frame(*frames(humidity=120.0), now=NOW)


def test_hours_with_only_one_source_are_kept():
    w, a = frames(hours=4)
    a = a.iloc[:2]
    df = build_frame(w, a, now=NOW)
    assert len(df) == 4 and df["aqi"].isna().tolist() == [False, False, True, True]
    assert (df["weather_source"] == "openmeteo_forecast").all()
