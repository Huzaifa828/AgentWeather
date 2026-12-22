import pandas as pd
import pytest

from feature_store import hopsworks_io as hio


class JobExecutionException(Exception):
    """Same class name Hopsworks uses when its storage job fails."""


def test_failed_storage_job_is_retried_by_class_name(monkeypatch):
    monkeypatch.setattr(hio.time, "sleep", lambda s: None)

    class FG:
        calls = 0

        def insert(self, df, wait=True):
            FG.calls += 1
            if FG.calls < 3:
                raise JobExecutionException("The Hopsworks Job failed")
    hio.write(FG(), pd.DataFrame({"a": [1]}), retries=3, retry_on=(ValueError,))
    assert FG.calls == 3


def test_persistent_job_failure_is_raised_after_retries(monkeypatch):
    monkeypatch.setattr(hio.time, "sleep", lambda s: None)

    class FG:
        calls = 0

        def insert(self, df, wait=True):
            FG.calls += 1
            raise JobExecutionException("still failing")
    with pytest.raises(JobExecutionException):
        hio.write(FG(), pd.DataFrame({"a": [1]}), retries=3, retry_on=(ValueError,))
    assert FG.calls == 3


def test_unrelated_errors_are_still_not_retried(monkeypatch):
    monkeypatch.setattr(hio.time, "sleep", lambda s: None)

    class FG:
        calls = 0

        def insert(self, df, wait=True):
            FG.calls += 1
            raise KeyError("schema problem")
    with pytest.raises(KeyError):
        hio.write(FG(), pd.DataFrame({"a": [1]}), retry_on=(ValueError,))
    assert FG.calls == 1
