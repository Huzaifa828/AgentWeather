import pandas as pd
import pytest

from ingestion.schemas import to_canonical, validate
from scripts.compare_live_vs_archive import compare


def frame(**cols):
    t = pd.date_range("2025-01-01", periods=len(next(iter(cols.values()))), freq="h", tz="UTC")
    return pd.DataFrame({"time": t, **cols})


def test_to_canonical_renames_and_keeps_utc():
    out = to_canonical(frame(temperature_2m=[20.0, 21.0], wind_speed_10m=[1.0, 2.0]), "openmeteo_archive")
    assert {"timestamp_utc", "temperature_c", "wind_speed_ms"} <= set(out.columns)


def test_to_canonical_rejects_naive_time():
    df = frame(temperature_2m=[1.0, 2.0])
    df["time"] = df["time"].dt.tz_localize(None)
    with pytest.raises(Exception):
        to_canonical(df, "openmeteo_archive")


def test_validate_flags_out_of_range_but_allows_nan():
    out = to_canonical(frame(relative_humidity_2m=[50.0, 120.0, None]), "openmeteo_archive")
    problems = validate(out)
    assert len(problems) == 1 and "relative_humidity_pct" in problems[0]


def test_validate_flags_duplicates():
    out = to_canonical(frame(temperature_2m=[1.0, 2.0]), "openmeteo_archive")
    out.loc[1, "timestamp_utc"] = out.loc[0, "timestamp_utc"]
    assert "duplicate timestamps" in validate(out)


def test_compare_circular_wind_direction():
    live = frame(wind_direction_10m=[359.0, 1.0])
    arch = frame(wind_direction_10m=[1.0, 359.0])
    r = compare(live, arch, ["wind_direction_10m"])
    assert r.loc[0, "mae"] == 2.0
