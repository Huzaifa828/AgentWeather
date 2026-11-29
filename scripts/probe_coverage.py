"""Phase 1 probe: fetch Karachi data per dataset and variable, write raw CSVs + coverage report.

Each variable is requested on its own so an unsupported variable is recorded, not fatal.
Usage (PowerShell):  python -m scripts.probe_coverage            # ~30-day sample
                     python -m scripts.probe_coverage --full     # last ~2 years
"""
import argparse
import json
import logging
from datetime import date, datetime, timedelta, timezone

from config import settings
from ingestion.coverage import coverage_for
from ingestion.http_client import ApiError
from ingestion.sources import openmeteo as om

# historical-forecast dropped: its temperature is identical to the archive and its UV is capped (see report).
PLAN = [(om.ARCHIVE, om.ARCHIVE_VARS), (om.AIR_QUALITY, om.AIR_VARS)]
COLS = ["variable", "status", "first_valid", "last_valid", "missing_pct",
        "duplicates", "irregular_steps", "min", "max"]


def run(start: date, end: date) -> dict:
    report = {"location": settings.LOCATION, "lat": settings.LATITUDE, "lon": settings.LONGITUDE,
              "requested": [start.isoformat(), end.isoformat()],
              "generated_at": datetime.now(timezone.utc).isoformat(), "datasets": {}}
    for ds, variables in PLAN:
        merged, rows, meta = None, [], {}
        for var in variables:
            try:
                df, meta = om.fetch_hourly(ds, [var], start, end)
            except ApiError as exc:
                rows.append({"variable": var, "status": f"error: {exc}"})
                logging.warning("%s/%s: %s", ds.name, var, exc)
                continue
            keep = df[["time", var]]
            merged = keep if merged is None else merged.merge(keep, on="time", how="outer")
        if merged is not None:
            merged = merged.sort_values("time").reset_index(drop=True)
            out = settings.RAW_DIR / ds.name
            out.mkdir(parents=True, exist_ok=True)
            merged.to_csv(out / f"{start}_{end}.csv", index=False)
            rows += coverage_for(merged, [v for v in variables if v in merged.columns])
        report["datasets"][ds.name] = {"data_type": ds.data_type, "attribution": ds.attribution,
                                       "meta": meta, "variables": rows}
    return report


def to_markdown(report: dict) -> str:
    lines = [f"# Coverage probe: {report['location']}", "",
             f"Requested {report['requested'][0]} to {report['requested'][1]}; "
             f"generated {report['generated_at']}", ""]
    for name, d in report["datasets"].items():
        m = d["meta"]
        lines += [f"## {name} ({d['data_type']})", "",
                  f"Grid cell: {m.get('grid_latitude')}, {m.get('grid_longitude')}; "
                  f"elevation {m.get('elevation')} m. {d['attribution']}", "",
                  "| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
        for r in d["variables"]:
            lines.append("| " + " | ".join(str(r.get(c, "")) for c in COLS) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--full", action="store_true", help="last ~730 days")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    end = date.fromisoformat(a.end) if a.end else date.today() - timedelta(days=7)
    start = date.fromisoformat(a.start) if a.start else end - timedelta(days=730 if a.full else 30)
    report = run(start, end)
    settings.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{start}_{end}"
    (settings.REPORT_DIR / f"coverage_{tag}.json").write_text(json.dumps(report, indent=2))
    (settings.REPORT_DIR / f"coverage_{tag}.md").write_text(to_markdown(report), encoding="utf-8")
    print(f"Wrote reports/data_quality/coverage_{tag}.md and .json")


if __name__ == "__main__":
    main()
