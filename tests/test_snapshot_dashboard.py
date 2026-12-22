import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecasting.inference import catch_up_records, forecast_from_artifact, forecast_id
from pipelines.snapshot import build_snapshot, normalize_ledger, write_snapshot
from tests.test_phase2d import fitted_artifact
from tests.test_training import synth

APP = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


def test_catch_up_fills_only_missing_recent_origins_with_past_information_only():
    df = synth(hours=24 * 60)
    art = fitted_artifact(df)
    last = pd.Timestamp(df["timestamp_utc"].iloc[-1])
    now = last + pd.Timedelta(hours=1)
    already = {forecast_id(last - pd.Timedelta(hours=5), 1)}
    recs = catch_up_records(df, art, 1, already, now=now)
    origins = sorted(r["forecast_origin_at"] for r in recs)
    assert len(recs) == 21 and origins[-1] == last - pd.Timedelta(hours=1)    # latest origin left to the on-time forecast
    assert min(origins) > now - pd.Timedelta(hours=24)                         # targets still in the future
    assert {r["status"] for r in recs} == {"late_backfill"} and len({r["forecast_id"] for r in recs}) == 21
    pick = recs[7]                                                             # same answer as an on-time run at that hour
    truncated = df[pd.to_datetime(df["timestamp_utc"]) <= pick["forecast_origin_at"]]
    on_time = forecast_from_artifact(truncated, art, 1, now=pick["forecast_origin_at"])
    assert pick["predicted_value"] == pytest.approx(on_time["predicted_value"])


def test_catch_up_nothing_to_do_when_ledger_complete():
    df = synth(hours=24 * 60)
    art = fitted_artifact(df)
    now = pd.Timestamp(df["timestamp_utc"].iloc[-1]) + pd.Timedelta(hours=1)
    first = catch_up_records(df, art, 1, set(), now=now)
    assert catch_up_records(df, art, 1, {r["forecast_id"] for r in first}, now=now) == []


def obs_frame(hours=72):
    t = pd.date_range("2026-12-11", periods=hours, freq="h")
    d = pd.DataFrame({"timestamp_utc": t, "temperature_c": 20 + np.arange(hours) * .1, "relative_humidity_pct": 50.0,
                      "precipitation_mm": 0.0, "wind_speed_ms": 3.0, "aqi": 100.0, "uv_index": 2.0})
    d["aq_is_native"] = (d["timestamp_utc"].dt.hour % 3 == 0)
    d.loc[5, "temperature_c"] = np.nan
    return d


def ledger_frame(d):
    rows = []
    for i, o in enumerate(d["timestamp_utc"].iloc[10:20]):
        rows.append({"forecast_origin_at": o, "forecast_target_at": o + pd.Timedelta(hours=24),
                     "forecast_created_at": o + pd.Timedelta(hours=1), "predicted_value": 21.0 + i, "baseline_value": 20.0,
                     "status": "late_backfill" if i % 2 else "success", "model_version": 1})
    return pd.DataFrame(rows)


def test_snapshot_is_json_with_nulls_and_one_forecast_per_target():
    d = obs_frame()
    led = ledger_frame(d)
    led = pd.concat([led, led.assign(predicted_value=99.0, forecast_created_at=led["forecast_created_at"] + pd.Timedelta(hours=2))])
    snap = build_snapshot(d, led, errors=[], model_version=1, now=pd.Timestamp("2026-12-14 09:30"))
    text = json.dumps(snap)
    assert "NaN" not in text and any(o["temperature_c"] is None for o in snap["observations"])
    assert len(snap["forecasts"]) == 10 and {f["predicted_value"] for f in snap["forecasts"]} >= {99.0}
    assert snap["latest_observation_at"].startswith("2026-12-13T23")


def test_normalize_ledger_handles_tz_aware_input():
    d = obs_frame()
    led = ledger_frame(d)
    for c in ["forecast_origin_at", "forecast_target_at", "forecast_created_at"]:
        led[c] = led[c].dt.tz_localize("UTC")
    assert normalize_ledger(led)["forecast_target_at"].dt.tz is None


def test_dashboard_renders_with_a_snapshot_and_without_forecasts(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")     # the dashboard has its own environment; skip where it is not installed
    from streamlit.testing.v1 import AppTest
    d = obs_frame()
    now = pd.Timestamp.now("UTC").tz_localize(None).floor("h")
    d["timestamp_utc"] = pd.date_range(end=now, periods=len(d), freq="h")
    led = ledger_frame(d).assign(forecast_target_at=lambda x: d["timestamp_utc"].iloc[-1] + pd.to_timedelta(range(len(x)), unit="h"))
    path = tmp_path / "snap.json"
    write_snapshot(str(path), build_snapshot(d, led, errors=[], model_version=1, now=now))
    monkeypatch.setenv("SNAPSHOT_PATH", str(path))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception and any("Temperature" in m.label for m in at.metric)

    path2 = tmp_path / "snap2.json"          # a new path: the app caches snapshots per source for 5 minutes
    write_snapshot(str(path2), build_snapshot(d, None, errors=["forecast: RuntimeError: x"], model_version=None, now=now))
    monkeypatch.setenv("SNAPSHOT_PATH", str(path2))
    at2 = AppTest.from_file(APP, default_timeout=60).run()
    assert not at2.exception and any("problems" in e.value for e in at2.error)
