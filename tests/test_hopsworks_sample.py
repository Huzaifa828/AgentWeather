import pandas as pd

from scripts.hopsworks_smoke_test import build_sample


def test_build_sample_shape_and_keys(tmp_path):
    t = pd.date_range("2025-01-01", periods=50, freq="h", tz="UTC")
    raw = pd.DataFrame({"time": t.strftime("%Y-%m-%d %H:%M:%S+00:00"),
                        "temperature_2m": range(50), "uv_index": [None] * 50})
    p = tmp_path / "a.csv"
    raw.to_csv(p, index=False)
    df = build_sample(p, n=20)
    assert len(df) == 20 and "uv_index" not in df.columns  # all-null column dropped
    assert df["timestamp_utc"].dt.tz is None               # naive UTC for Hopsworks
    assert df["ts_hour"].is_unique and df["ts_hour"].diff().dropna().eq(1).all()
