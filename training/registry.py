"""Hopsworks Model Registry helpers.

Only PROMOTED models are registered. Production = the most recently promoted version (highest
`promoted_at` metric), or an explicit version pinned for rollback. Tags are not used (they are
cluster-wide and may be unavailable on the free plan)."""
import tempfile
import time
from pathlib import Path

import joblib

MODEL_NAME = "temperature_h24"
ARTIFACT = "model.joblib"


def register(mr, model, columns: list[str], metrics: dict, description: str, meta: dict) -> int:
    """Save the artifact and register it. `metrics` must be numeric; promoted_at is added here."""
    metrics = {**{k: float(v) for k, v in metrics.items()}, "promoted_at": float(time.time())}
    with tempfile.TemporaryDirectory() as tmp:
        joblib.dump({"model": model, "features": columns, **meta}, Path(tmp) / ARTIFACT)
        entry = mr.sklearn.create_model(name=MODEL_NAME, metrics=metrics, description=description)
        entry.save(tmp)
    return int(entry.version)


def load_production(mr, version: int | None = None):
    """Return (artifact dict, version) for production, or (None, None) if nothing is registered.
    The registry's promoted_at metric is copied into the artifact, so models registered before
    `trained_through` was stored can still be given a training cutoff."""
    try:
        entry = mr.get_model(MODEL_NAME, version=int(version)) if version else \
            mr.get_best_model(MODEL_NAME, "promoted_at", "max")
    except Exception:  # no model registered yet (or version not found)
        return None, None
    if entry is None:
        return None, None
    artifact = joblib.load(Path(entry.download()) / ARTIFACT)
    metrics = getattr(entry, "training_metrics", None) or {}
    if "promoted_at" in metrics:
        artifact.setdefault("promoted_at", metrics["promoted_at"])
    return artifact, int(entry.version)
