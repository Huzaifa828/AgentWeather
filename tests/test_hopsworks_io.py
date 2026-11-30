import pandas as pd
import pytest

from feature_store import hopsworks_io as hio


class FlakyFG:
    def __init__(self, failures):
        self.failures, self.calls = failures, 0

    def insert(self, df, wait=True):
        self.calls += 1
        if self.calls <= self.failures:
            raise ValueError("job could not be started")


def test_write_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr(hio.time, "sleep", lambda s: None)
    fg = FlakyFG(failures=2)
    hio.write(fg, pd.DataFrame({"a": [1]}), retries=3, retry_on=(ValueError,))
    assert fg.calls == 3


def test_write_gives_up_after_retries(monkeypatch):
    monkeypatch.setattr(hio.time, "sleep", lambda s: None)
    fg = FlakyFG(failures=5)
    with pytest.raises(ValueError):
        hio.write(fg, pd.DataFrame({"a": [1]}), retries=3, retry_on=(ValueError,))
    assert fg.calls == 3


def test_other_errors_are_not_retried(monkeypatch):
    monkeypatch.setattr(hio.time, "sleep", lambda s: None)

    class BadFG:
        calls = 0

        def insert(self, df, wait=True):
            BadFG.calls += 1
            raise KeyError("schema problem")
    with pytest.raises(KeyError):
        hio.write(BadFG(), pd.DataFrame({"a": [1]}), retry_on=(ValueError,))
    assert BadFG.calls == 1
