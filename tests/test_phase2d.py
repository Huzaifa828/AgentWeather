import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from forecasting.inference import forecast_from_artifact, make_record
from tests.test_training import synth
from training import registry
from training.dataset import assemble, build_features, prepare_index
from training.daily_train import candidate, decide_promotion, evaluate, trained_through


def test_promotion_rules():
    assert decide_promotion(1.0, 0.9, None, 2000)[0] is True
    assert decide_promotion(1.0, 1.0, None, 2000)[0] is False          # must beat naive
    assert decide_promotion(1.0, 0.9, 0.905, 2000)[0] is False          # under 1% gain
    assert decide_promotion(1.0, 0.9, 0.95, 2000)[0] is True
    assert decide_promotion(1.0, 0.5, None, 100)[0] is False            # too little evidence


def fitted_artifact(df, through=None):
    """Artifact trained on rows up to `through` (all rows if None), with its training cutoff stored."""
    X, y, _ = assemble(df)
    keep = X.index <= (pd.Timestamp(through) if through is not None else X.index.max())
    m = candidate().fit(X[keep], (y - X["temp_now"])[keep])
    return {"model": m, "features": list(X.columns), "feature_version": "v1", "name": "ridge_alpha_100",
            "trained_through": str(X.index[keep].max())}


def test_no_production_model():
    result, X, y = evaluate(synth(hours=24 * 300), champion=None)
    assert result["production"] == "none registered" and result["window_rows"] >= 600
    assert result["promote"] is True


def test_old_production_is_evaluated_on_unseen_window():
    df = synth(hours=24 * 300)
    champ = fitted_artifact(df, through="2025-04-10")        # trained months before the window
    result, _, _ = evaluate(df, champion=champ)
    assert result["production"] == "evaluated" and result["production_mae"] is not None


def test_recent_production_is_kept_without_comparison():
    df = synth(hours=24 * 300)
    champ = fitted_artifact(df)                               # trained on everything: has seen the window
    result, _, _ = evaluate(df, champion=champ)
    assert result["promote"] is False and result["production"] == "too recent for a fair comparison"
    assert result["production_mae"] is None


def test_legacy_artifact_cutoff_comes_from_promoted_at():
    df = synth(hours=24 * 300)
    legacy = fitted_artifact(df)
    legacy.pop("trained_through")
    assert trained_through(legacy) is None
    legacy["promoted_at"] = pd.Timestamp("2025-04-10").timestamp()
    assert trained_through(legacy) == pd.Timestamp("2025-04-09")


def test_unknown_cutoff_keeps_production():
    df = synth(hours=24 * 300)
    champ = fitted_artifact(df)
    champ.pop("trained_through")
    result, _, _ = evaluate(df, champion=champ)
    assert result["promote"] is False and result["production"] == "unknown training cutoff"


def test_incompatible_champion_is_ignored():
    df = synth(hours=24 * 300)
    champ = fitted_artifact(df, through="2025-04-10")
    champ["features"] = champ["features"] + ["no_such_feature"]
    result, _, _ = evaluate(df, champion=champ)
    assert result["production_mae"] is None and "incompatible" in result["production"]


def test_forecast_origin_target_and_prediction():
    df = synth(hours=24 * 60)
    art = fitted_artifact(df)
    last = pd.Timestamp(df["timestamp_utc"].iloc[-1])
    rec = forecast_from_artifact(df, art, model_version=3, now=last + pd.Timedelta(hours=1))
    assert rec["forecast_origin_at"] == last and rec["forecast_target_at"] == last + pd.Timedelta(hours=24)
    assert rec["status"] == "success" and rec["model_version"] == 3 and rec["horizon_hours"] == 24
    row = build_features(prepare_index(df)).dropna().iloc[[-1]]
    expected = row["temp_now"].iloc[0] + art["model"].predict(row[art["features"]])[0]
    assert rec["predicted_value"] == pytest.approx(expected)
    assert rec["baseline_value"] == pytest.approx(row["temp_now"].iloc[0])


def test_stale_input_is_flagged_and_id_is_deterministic():
    df = synth(hours=24 * 60)
    art = fitted_artifact(df)
    last = pd.Timestamp(df["timestamp_utc"].iloc[-1])
    stale = forecast_from_artifact(df, art, 1, now=last + pd.Timedelta(hours=10))
    again = forecast_from_artifact(df, art, 1, now=last + pd.Timedelta(hours=11))
    assert stale["status"] == "stale_input" and stale["forecast_id"] == again["forecast_id"]
    assert make_record(last, 1.0, 1.0, "m", 2, "v1", last, "success")["forecast_id"] != stale["forecast_id"]


class FakeEntry:
    def __init__(self, version, path=None, metrics=None):
        self.version, self._path, self.training_metrics = version, path, metrics or {}

    def save(self, folder):
        self.saved = folder

    def download(self):
        return self._path


class FakeMR:
    def __init__(self):
        self.created = []
        outer = self

        class SK:
            def create_model(self, name, metrics, description):
                entry = FakeEntry(len(outer.created) + 1)
                outer.created.append((name, metrics, entry))
                return entry
        self.sklearn = SK()


def test_register_adds_numeric_metrics_and_promoted_at():
    mr = FakeMR()
    v = registry.register(mr, make_pipeline(StandardScaler(), Ridge()), ["a"], {"mae": np.float64(0.5)}, "d", {})
    name, metrics, entry = mr.created[0]
    assert v == 1 and name == registry.MODEL_NAME and "promoted_at" in metrics and metrics["mae"] == 0.5


def test_load_production_handles_empty_registry():
    class Empty:
        def get_best_model(self, *a):
            raise RuntimeError("no model")
    assert registry.load_production(Empty()) == (None, None)


def test_load_production_injects_promoted_at(tmp_path):
    import joblib
    joblib.dump({"model": None, "features": ["a"]}, tmp_path / registry.ARTIFACT)

    class MR:
        def get_best_model(self, *a):
            return FakeEntry(4, str(tmp_path), {"promoted_at": 123.0})
    art, ver = registry.load_production(MR())
    assert ver == 4 and art["promoted_at"] == 123.0
