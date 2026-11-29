"""Which underlying model does the archive default to? Compares the default response with explicit
`models=` choices over a recent window and an older window. Needs network.
Usage (PowerShell): python -m scripts.probe_archive_models
"""
import logging
from datetime import date, timedelta

import pandas as pd

from config import settings
from ingestion.http_client import ApiError, get_json
from ingestion.sources import openmeteo as om

MODELS = ["era5", "era5_land", "era5_ensemble", "ecmwf_ifs", "best_match"]
VARS = ["temperature_2m", "precipitation", "wind_speed_10m"]


def fetch(model, start: date, end: date) -> pd.DataFrame:
    params = {"latitude": settings.LATITUDE, "longitude": settings.LONGITUDE, "hourly": ",".join(VARS),
              "start_date": start.isoformat(), "end_date": end.isoformat(),
              "timezone": settings.TIMEZONE, "wind_speed_unit": "ms"}
    if model:
        params["models"] = model
    payload = get_json(om.ARCHIVE.url, params, timeout=settings.HTTP_TIMEOUT_S,
                       max_retries=settings.HTTP_MAX_RETRIES)
    hourly = payload["hourly"]
    for v in VARS:  # some responses suffix the variable with the model name
        if v not in hourly and f"{v}_{model}" in hourly:
            hourly[v] = hourly.pop(f"{v}_{model}")
    df, _ = om.parse_hourly(payload, VARS)
    return df


def compare(default: pd.DataFrame, other: pd.DataFrame) -> dict:
    j = default.merge(other, on="time", suffixes=("_d", "_o"))
    out = {}
    for v in VARS:
        if f"{v}_o" not in j:
            out[v] = "not returned"
            continue
        d = (j[f"{v}_d"] - j[f"{v}_o"]).abs().dropna()
        out[v] = f"{100 * (d < 1e-9).mean():.0f}% identical, MAE {d.mean():.3f}"
    return out


def main():
    logging.basicConfig(level=logging.WARNING)
    recent_end = date.today() - timedelta(days=7)
    windows = {"recent": (recent_end - timedelta(days=13), recent_end),
               "older (Jul 2025)": (date(2025, 7, 1), date(2025, 7, 14))}
    lines = ["# Archive default vs explicit models", ""]
    for label, (a, b) in windows.items():
        lines += [f"## {label}: {a} to {b}", "", "| model | " + " | ".join(VARS) + " |",
                  "|---|" + "---|" * len(VARS)]
        default = fetch(None, a, b)
        for m in MODELS:
            try:
                res = compare(default, fetch(m, a, b))
                lines.append(f"| {m} | " + " | ".join(res[v] for v in VARS) + " |")
            except ApiError as exc:
                lines.append(f"| {m} | error: {exc} | | |")
        lines.append("")
    text = "\n".join(lines)
    out = settings.REPORT_DIR / "archive_models.md"
    out.write_text(text, encoding="utf-8")
    print(text, f"\nSaved {out}")


if __name__ == "__main__":
    main()
