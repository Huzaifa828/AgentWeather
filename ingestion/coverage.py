"""Per-variable coverage and quality summary (no imputation, no fabrication)."""
import pandas as pd


def coverage_for(df: pd.DataFrame, variables: list[str]) -> list[dict]:
    rows = []
    n_rows = len(df)
    dup = int(df["time"].duplicated().sum()) if n_rows else 0
    if n_rows:
        expected = int((df["time"].max() - df["time"].min()) / pd.Timedelta(hours=1)) + 1
        step = df["time"].sort_values().diff().dropna()
        irregular = int((step != pd.Timedelta(hours=1)).sum())
    else:
        expected, irregular = 0, 0
    for var in variables:
        if var not in df.columns:
            rows.append({"variable": var, "status": "not returned"})
            continue
        s = df[var]
        valid = df.loc[s.notna(), "time"]
        rows.append({
            "variable": var, "status": "ok" if len(valid) else "all null",
            "first_valid": valid.min().isoformat() if len(valid) else None,
            "last_valid": valid.max().isoformat() if len(valid) else None,
            "rows": n_rows, "expected_hourly_rows": expected,
            "non_null": int(s.notna().sum()),
            "missing_pct": round(100 * float(s.isna().mean()), 2) if n_rows else None,
            "duplicates": dup, "irregular_steps": irregular,
            "min": None if s.dropna().empty else float(s.min()),
            "max": None if s.dropna().empty else float(s.max()),
        })
    return rows
