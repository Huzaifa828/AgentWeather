import pandas as pd

from tests.test_training import synth
from training.backtest import (BASELINE, DOY, fold_windows, promotion_decision, run_backtest, summarize)


def test_windows_are_contiguous_and_end_at_holdout():
    w = fold_windows()
    assert all(a_end == b_start for (_, a_end), (b_start, _) in zip(w, w[1:]))
    assert w[-1][1] == pd.Timestamp("2026-11-01")


def fake_summary(improvement, won, n=6):
    base = {"mean_test_mae": 1.0, "mean_train_mae": 1.0, "mean_improvement_pct": 0.0, "folds_won": 0, "n_folds": n}
    return {BASELINE: base, "m": {"mean_test_mae": 0.9, "mean_train_mae": 0.5,
                                  "mean_improvement_pct": improvement, "folds_won": won, "n_folds": n}}


def test_promotion_needs_both_average_gain_and_enough_wins():
    assert promotion_decision(fake_summary(5.0, 4))[0] == "m"
    assert promotion_decision(fake_summary(5.0, 3))[0] is None      # wins only half the folds
    assert promotion_decision(fake_summary(-1.0, 6))[0] is None     # loses on average
    assert promotion_decision(fake_summary(5.0, 4))[1] == 4         # 2/3 of 6 folds


def test_backtest_end_to_end_no_leakage_and_expanding_window(tmp_path):
    info = run_backtest(synth(hours=24 * 700), fast=True, model_dir=tmp_path / "m", eval_dir=tmp_path / "e")
    folds = info["folds"]
    assert len(folds) == 6
    for f in folds:  # every training label is strictly before the test window
        assert pd.Timestamp(f["train_end"]) + pd.Timedelta(hours=24) < pd.Timestamp(f["test_start"])
    sizes = [f["n_train"] for f in folds]
    assert sizes == sorted(sizes) and len(set(sizes)) == len(sizes)   # window expands
    assert set(info["per_fold"]) >= {BASELINE, "random_forest", "random_forest_no_doy"}
    assert all("train_mae" in f for f in info["per_fold"]["ridge_alpha_100"])
    assert list((tmp_path / "e").glob("*backtest*.json"))
