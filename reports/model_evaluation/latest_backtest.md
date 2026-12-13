## Summary across folds (test MAE in degC)

| model | mean test MAE | mean train MAE | gap | improvement vs baseline | folds won |
|---|---|---|---|---|---|
| baseline_naive | 0.752 | 0.778 | -0.025 | +0.0% | 0/6 |
| ridge_alpha_10 | 0.729 | 0.734 | -0.005 | +2.3% | 4/6 |
| ridge_alpha_100 | 0.724 | 0.733 | -0.009 | +3.1% | 5/6 |
| ridge_alpha_100_no_doy | 0.740 | 0.740 | -0.001 | +1.4% | 3/6 |
| random_forest | 0.739 | 0.590 | +0.149 | +1.4% | 4/6 |
| random_forest_no_doy | 0.750 | 0.611 | +0.139 | +0.1% | 3/6 |

## Test MAE per fold (test window start)

| model | 2025-11-01 | 2026-01-01 | 2026-03-01 | 2026-05-01 | 2026-07-01 | 2026-09-01 |
|---|---|---|---|---|---|---|
| baseline_naive | 0.810 | 1.067 | 1.034 | 0.557 | 0.386 | 0.660 |
| ridge_alpha_10 | 0.818 | 1.057 | 0.926 | 0.557 | 0.393 | 0.624 |
| ridge_alpha_100 | 0.810 | 1.049 | 0.925 | 0.549 | 0.390 | 0.622 |
| ridge_alpha_100_no_doy | 0.812 | 1.082 | 0.964 | 0.556 | 0.388 | 0.635 |
| random_forest | 0.863 | 0.986 | 0.996 | 0.527 | 0.383 | 0.679 |
| random_forest_no_doy | 0.911 | 0.991 | 1.018 | 0.522 | 0.390 | 0.665 |

Training rows per fold: 8280, 9744, 11160, 12624, 14088, 15576

Rule: mean MAE below baseline AND beats baseline in >= 4 of 6 folds.
Selected: ridge_alpha_100

## Final holdout from 2026-11-01 (695 rows, scored once)

| model | MAE | RMSE | R2 |
|---|---|---|---|
| baseline | 0.965 | 1.229 | 0.898 |
| ridge_alpha_100 | 0.915 | 1.143 | 0.912 |