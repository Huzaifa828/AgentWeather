"""Measure the offset between live weather (forecast API, past days) and the archive used for training.
Addresses train/serve skew. Needs network. Usage (PowerShell): python -m scripts.compare_live_vs_archive
"""
import logging
from datetime import date, timedelta

import numpy as np
import pandas as pd

from config import settings
from ingestion.sources import openmeteo as om


def compare(live: pd.DataFrame, arch: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    j = live.merge(arch, on="time", suffixes=("_live", "_arch"))
    rows = []
    for v in variables:
        a, b = j[f"{v}_live"], j[f"{v}_arch"]
        ok = a.notna() & b.notna()
        diff = (a - b)[ok]
        if v == "wind_direction_10m":  # circular difference in degrees
            diff = ((diff + 180) % 360) - 180
        rows.append({"variable": v, "n": int(ok.sum()), "bias_live_minus_arch": round(float(diff.mean()), 3),
                     "mae": round(float(diff.abs().mean()), 3),
                     "corr": round(float(np.corrcoef(a[ok], b[ok])[0, 1]), 3) if ok.sum() > 2 else None})
    return pd.DataFrame(rows)


def main():
    logging.basicConfig(level=logging.INFO)
    end = date.today() - timedelta(days=7)
    start = end - timedelta(days=7)
    arch, _ = om.fetch_hourly(om.ARCHIVE, om.WEATHER_VARS, start, end)
    live, _ = om.fetch_recent(om.FORECAST, om.WEATHER_VARS, past_days=16, forecast_days=1)
    res = compare(live, arch, om.WEATHER_VARS)
    lines = [f"# Live (forecast API past days) vs archive, {start} to {end}", "",
             "| " + " | ".join(res.columns) + " |", "|" + "---|" * len(res.columns)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in res.itertuples(index=False)]
    text = "\n".join(lines)
    out = settings.REPORT_DIR / f"live_vs_archive_{end}.md"
    out.write_text(text, encoding="utf-8")
    print(text, f"\nSaved {out}")


if __name__ == "__main__":
    main()
