import pandas as pd

from scripts.probe_archive_models import compare


def frame(vals):
    t = pd.date_range("2025-01-01", periods=len(vals), freq="h", tz="UTC")
    return pd.DataFrame({"time": t, "temperature_2m": vals, "precipitation": vals, "wind_speed_10m": vals})


def test_compare_identical_and_different():
    same = compare(frame([1.0, 2.0]), frame([1.0, 2.0]))
    assert same["temperature_2m"].startswith("100% identical")
    diff = compare(frame([1.0, 2.0]), frame([1.0, 4.0]))
    assert diff["temperature_2m"].startswith("50% identical")
