"""Daily training with a promotion gate (temperature +24h).

  python -m training.daily_train --dry-run              # evaluate and report; never registers
  python -m training.daily_train                        # evaluate and, if the rule passes, register
  python -m training.daily_train --use-cache --dry-run  # no Hopsworks at all (compares to naive only)

The candidate (Ridge, alpha 100, chosen by the walk-forward backtest) is trained on data BEFORE a
30-day evaluation window and scored there against the naive baseline and the production model.
Fairness rule: production is only scored if it was trained before the window (its cutoff is stored in
the model). If production is too recent, nothing is compared and production stays.
Promotion rule (fixed): enough window rows, candidate beats the naive baseline, and beats production by
at least 1% MAE (or no usable production model exists). A promoted candidate is refitted on all labelled
data before registration.
"""
import argparse
import json
import os
from datetime import datetime, timezone

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from training.dataset import FEATURE_VERSION, HORIZON, assemble
from training.registry import MODEL_NAME, load_production, register
from training.train_temperature import EVAL_DIR, git_commit, load_data, metrics

WINDOW_DAYS = 30
MIN_WINDOW_ROWS = 600
MIN_GAIN_VS_PRODUCTION = 0.01
ALPHA = 100
GAP = pd.Timedelta(hours=HORIZON)


def candidate():
    return make_pipeline(StandardScaler(), Ridge(alpha=ALPHA))


def trained_through(artifact: dict) -> pd.Timestamp | None:
    """Last forecast origin used in training. Older models fall back to their registration time."""
    if artifact.get("trained_through"):
        return pd.Timestamp(artifact["trained_through"])
    if artifact.get("promoted_at"):
        return pd.Timestamp(float(artifact["promoted_at"]), unit="s") - GAP
    return None


def decide_promotion(base_mae: float, cand_mae: float, champ_mae: float | None, n_rows: int):
    if n_rows < MIN_WINDOW_ROWS:
        return False, f"only {n_rows} evaluation rows (need {MIN_WINDOW_ROWS})"
    if cand_mae >= base_mae:
        return False, f"does not beat the naive baseline ({cand_mae:.3f} vs {base_mae:.3f})"
    if champ_mae is None:
        return True, "beats the naive baseline and no valid production model exists"
    gain = 1 - cand_mae / champ_mae
    if gain >= MIN_GAIN_VS_PRODUCTION:
        return True, f"beats production by {gain:.1%}"
    return False, f"gain over production {gain:.1%} is below the required {MIN_GAIN_VS_PRODUCTION:.0%}"


def evaluate(df: pd.DataFrame, champion: dict | None = None, window_days: int = WINDOW_DAYS) -> tuple:
    X, y, _ = assemble(df)
    delta = y - X["temp_now"]
    win_start = (X.index.max() - pd.Timedelta(days=window_days)).floor("D")
    tr, te = X.index < win_start - GAP, X.index >= win_start   # purge gap: no label leaks into the window
    cand = candidate().fit(X[tr], delta[tr])
    base = metrics(y[te], X.loc[te, "temp_now"])
    cm = metrics(y[te], X.loc[te, "temp_now"] + cand.predict(X[te]))

    champ_mae, note, through = None, "none registered", None
    if champion is not None:
        cols, through = champion["features"], trained_through(champion)
        if not set(cols) <= set(X.columns):
            note = "incompatible features (ignored)"
        elif through is None:
            note = "unknown training cutoff"
        elif through + GAP >= win_start:
            note = "too recent for a fair comparison"
        else:
            pred = X.loc[te, "temp_now"] + champion["model"].predict(X.loc[te, cols])
            champ_mae, note = metrics(y[te], pred)["mae"], "evaluated"

    if note in ("unknown training cutoff", "too recent for a fair comparison"):
        promote, reason = False, f"production kept: {note} (trained through {through}, window starts {win_start})"
    else:
        promote, reason = decide_promotion(base["mae"], cm["mae"], champ_mae, int(te.sum()))
    return {"window_start": str(win_start), "window_rows": int(te.sum()), "train_rows": int(tr.sum()),
            "baseline": base, "candidate": cm, "production_mae": champ_mae, "production": note,
            "production_trained_through": str(through) if through is not None else None,
            "promote": promote, "reason": reason}, X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-cache", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="never register a model")
    args = ap.parse_args()

    mr, champion, champ_ver = None, None, None
    if args.use_cache and args.dry_run:
        df = load_data(True)
    else:
        from feature_store import hopsworks_io as hio
        project = hio.connect_project()
        fs, mr = project.get_feature_store(), project.get_model_registry()
        df = fs.get_feature_group(hio.FG_NAME, hio.FG_VERSION).read()
        champion, champ_ver = load_production(mr, os.getenv("PRODUCTION_VERSION"))
    result, X, y = evaluate(df, champion)
    result["production_version"] = champ_ver
    print(json.dumps(result, indent=2, default=str))

    new_version = None
    if result["promote"] and not args.dry_run:
        final = candidate().fit(X, y - X["temp_now"])        # refit on all labelled data
        m = {"window_mae_candidate": result["candidate"]["mae"], "window_mae_baseline": result["baseline"]["mae"],
             "window_rows": result["window_rows"], "train_rows": len(X)}
        if result["production_mae"] is not None:
            m["window_mae_production"] = result["production_mae"]
        new_version = register(mr, final, list(X.columns), m,
                               f"Ridge alpha {ALPHA}, temperature +24h; {result['reason']}",
                               {"feature_version": FEATURE_VERSION, "horizon": HORIZON, "predicts": "delta_from_temp_now",
                                "code_commit": git_commit(), "name": f"ridge_alpha_{ALPHA}",
                                "trained_through": str(X.index.max())})
        print(f"Registered {MODEL_NAME} version {new_version}")
    elif result["promote"]:
        print("Dry run: would register a new version.")
    else:
        print(f"Not promoted: {result['reason']}")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    (EVAL_DIR / f"promotion_{stamp}.json").write_text(json.dumps({**result, "registered_version": new_version,
                                                                   "dry_run": args.dry_run}, indent=2, default=str))


if __name__ == "__main__":
    main()
