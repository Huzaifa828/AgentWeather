import numpy as np
import pandas as pd

from training.dataset import assemble, build_features, chrono_split, make_target, prepare_index
from training.train_temperature import run_training


def synth(hours=24 * 330, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2025-01-01", periods=hours, freq="h")
    h = np.arange(hours)
    temp = 27 + 5 * np.sin(2 * np.pi * (h % 24 - 8) / 24) + 3 * np.sin(2 * np.pi * h / (24 * 365)) + rng.normal(0, .8, hours)
    return pd.DataFrame({"timestamp_utc": t, "temperature_c": temp,
                         "relative_humidity_pct": rng.uniform(30, 90, hours), "precipitation_mm": rng.exponential(.05, hours),
                         "wind_speed_ms": rng.uniform(0, 6, hours), "wind_direction_deg": rng.uniform(0, 360, hours),
                         "surface_pressure_hpa": 1010 + rng.normal(0, 2, hours), "cloud_cover_pct": rng.uniform(0, 100, hours)})


def test_features_use_only_past_information():
    df = synth(hours=200)
    base = build_features(prepare_index(df))
    k = 120
    altered = df.copy()
    altered.loc[k + 1:, ["temperature_c", "surface_pressure_hpa", "precipitation_mm"]] += 999  # change only the future
    after = build_features(prepare_index(altered))
    pd.testing.assert_frame_equal(base.iloc[:k + 1], after.iloc[:k + 1])


def test_target_is_found_by_timestamp_even_with_a_gap():
    df = synth(hours=100)
    d = prepare_index(df.drop(index=60))            # hour 60 missing
    y = make_target(d)
    assert y.loc[d.index[10]] == d["temperature_c"].loc[d.index[10] + pd.Timedelta(hours=24)]
    assert np.isnan(y.loc[pd.Timestamp("2025-01-01") + pd.Timedelta(hours=36)])  # target would be hour 60


def test_newest_24_hours_are_forecast_only():
    X, y, Xf = assemble(synth(hours=300))
    assert len(Xf) == 24 and Xf.index.min() > X.index.max()


def test_split_is_chronological_with_purge_gap():
    X, y, _ = assemble(synth())
    tr, va, te = chrono_split(X.index)
    assert not (tr & va).any() and not (va & te).any()
    assert X.index[tr].max() + pd.Timedelta(hours=24) < X.index[va].min()
    assert X.index[va].max() + pd.Timedelta(hours=24) < X.index[te].min()
    assert X.index[tr].max() < X.index[va].min() < X.index[te].min()


def test_run_training_end_to_end(tmp_path):
    info = run_training(synth(), model_dir=tmp_path / "m", eval_dir=tmp_path / "e", fast=True)
    assert info["selected_model"] in info["metrics"] and info["rows"]["test"] > 0
    assert list((tmp_path / "m").glob("*.joblib")) and list((tmp_path / "e").glob("*.json"))
    assert info["metrics"]["baseline_naive"]["val"]["mae"] > 0
