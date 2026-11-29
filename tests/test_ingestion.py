from datetime import date

import pandas as pd
import pytest

from ingestion import http_client
from ingestion.coverage import coverage_for
from ingestion.sources import openmeteo as om


def payload(times, **vars_):
    return {"latitude": 24.9, "longitude": 67.0, "elevation": 10,
            "hourly": {"time": times, **vars_}, "hourly_units": {k: "u" for k in vars_}}


def test_date_chunks_cover_range_without_overlap():
    chunks = list(om.date_chunks(date(2025, 1, 1), date(2025, 4, 10), 90))
    assert chunks[0][0] == date(2025, 1, 1) and chunks[-1][1] == date(2025, 4, 10)
    for (_, a_end), (b_start, _) in zip(chunks, chunks[1:]):
        assert (b_start - a_end).days == 1


def test_parse_keeps_nulls_and_utc():
    df, meta = om.parse_hourly(payload(["2025-01-01T00:00", "2025-01-01T01:00"],
                                       temperature_2m=[20.0, None]), ["temperature_2m"])
    assert str(df["time"].dt.tz) == "UTC"
    assert df["temperature_2m"].isna().tolist() == [False, True]
    assert meta["grid_latitude"] == 24.9


def test_parse_rejects_length_mismatch():
    with pytest.raises(http_client.ApiError):
        om.parse_hourly(payload(["2025-01-01T00:00"], temperature_2m=[1, 2]), ["temperature_2m"])


def test_fetch_is_idempotent_and_dedups(monkeypatch):
    monkeypatch.setattr(om.time, "sleep", lambda s: None)
    t = ["2025-01-01T00:00", "2025-01-01T01:00"]
    monkeypatch.setattr(om, "get_json", lambda *a, **k: payload(t, temperature_2m=[1.0, 2.0]))
    a, _ = om.fetch_hourly(om.ARCHIVE, ["temperature_2m"], date(2025, 1, 1), date(2025, 1, 1))
    b, _ = om.fetch_hourly(om.ARCHIVE, ["temperature_2m"], date(2025, 1, 1), date(2025, 1, 1))
    assert len(a) == 2 and a["time"].is_unique
    assert a["temperature_2m"].tolist() == b["temperature_2m"].tolist()
    assert (a["data_type"] == "modelled").all() and (a["model"] == "ecmwf_ifs").all()


def test_coverage_counts_missing_and_gaps():
    df = pd.DataFrame({"time": pd.to_datetime(["2025-01-01T00:00", "2025-01-01T01:00",
                                               "2025-01-01T04:00"], utc=True),
                       "x": [1.0, None, 3.0]})
    r = coverage_for(df, ["x", "y"])
    assert r[0]["missing_pct"] == pytest.approx(33.33, abs=0.01)
    assert r[0]["expected_hourly_rows"] == 5 and r[0]["irregular_steps"] == 1
    assert r[1]["status"] == "not returned"


def _count_calls(monkeypatch, response_cls):
    calls = {"n": 0}

    def fake(*a, **k):
        calls["n"] += 1
        return response_cls()
    monkeypatch.setattr(http_client.requests, "get", fake)
    monkeypatch.setattr(http_client.time, "sleep", lambda s: None)
    return calls


def test_http_retries_then_gives_up(monkeypatch):
    class R:
        status_code = 503
    calls = _count_calls(monkeypatch, R)
    with pytest.raises(http_client.ApiError):
        http_client.get_json("http://x", {}, max_retries=3)
    assert calls["n"] == 3


def test_http_400_is_not_retried(monkeypatch):
    class R:
        status_code = 400
        text = ""

        def json(self):
            return {"reason": "bad variable"}
    calls = _count_calls(monkeypatch, R)
    with pytest.raises(http_client.ApiError, match="bad variable"):
        http_client.get_json("http://x", {})
    assert calls["n"] == 1


def test_flag_native_step_marks_3h_grid():
    t = pd.date_range("2025-01-01", periods=6, freq="h", tz="UTC")
    out = om.flag_native_step(pd.DataFrame({"time": t}), om.AIR_QUALITY)
    assert out["is_native_step"].tolist() == [True, False, False, True, False, False]


def test_fetch_recent_labels_source(monkeypatch):
    t = ["2025-01-01T00:00", "2025-01-01T01:00"]
    monkeypatch.setattr(om, "get_json", lambda *a, **k: payload(t, temperature_2m=[1.0, 2.0]))
    df, meta = om.fetch_recent(om.FORECAST, ["temperature_2m"], past_days=1)
    assert (df["source"] == "openmeteo_forecast").all() and (df["data_type"] == "forecast").all()


def test_models_are_pinned_in_requests(monkeypatch):
    seen = []
    monkeypatch.setattr(om.time, "sleep", lambda s: None)

    def fake(url, params, **k):
        seen.append(params)
        return payload(["2025-01-01T00:00"], temperature_2m=[1.0])
    monkeypatch.setattr(om, "get_json", fake)
    om.fetch_hourly(om.ARCHIVE, ["temperature_2m"], date(2025, 1, 1), date(2025, 1, 1))
    om.fetch_recent(om.FORECAST, ["temperature_2m"])
    om.fetch_hourly(om.AIR_QUALITY, ["us_aqi"], date(2025, 1, 1), date(2025, 1, 1))
    assert seen[0]["models"] == "ecmwf_ifs" and seen[1]["models"] == "ecmwf_ifs"
    assert seen[2]["domains"] == "cams_global"


def test_parse_accepts_model_suffixed_variable():
    p = payload(["2025-01-01T00:00"], temperature_2m_ecmwf_ifs=[3.0])
    df, _ = om.parse_hourly(p, ["temperature_2m"], "ecmwf_ifs")
    assert df["temperature_2m"].tolist() == [3.0]
