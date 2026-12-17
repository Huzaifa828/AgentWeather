import pandas as pd

from pipelines.hourly import run_once


def test_failed_observation_write_does_not_stop_the_forecast():
    calls = []

    def bad_write(df):
        calls.append("obs")
        raise RuntimeError("hopsworks job could not start")

    def forecast(df):
        calls.append("forecast")
    errors = run_once(pd.DataFrame({"a": [1]}), bad_write, forecast)
    assert calls == ["obs", "forecast"]
    assert len(errors) == 1 and errors[0].startswith("observations: RuntimeError")


def test_all_ok_returns_no_errors_and_forecast_failure_is_reported():
    assert run_once(pd.DataFrame(), lambda d: None, lambda d: None) == []

    def boom(df):
        raise ValueError("no production model")
    errs = run_once(pd.DataFrame(), lambda d: None, boom)
    assert len(errs) == 1 and errs[0].startswith("forecast: ValueError")
