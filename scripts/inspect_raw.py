"""Inspect the raw CSVs written by probe_coverage. No network calls.
Usage (PowerShell): python -m scripts.inspect_raw --tag 2024-11-19_2026-11-19
"""
import argparse
import numpy as np
import pandas as pd
from config import settings


def load(name: str, tag: str) -> pd.DataFrame:
    df = pd.read_csv(settings.RAW_DIR / name / f"{tag}.csv", parse_dates=["time"])
    return df.set_index("time").sort_index()


def rain_summary(arch: pd.DataFrame) -> list[str]:
    p = arch["precipitation"]
    wet = p >= 0.1
    daily = p.resample("D").sum()
    out = ["## Rain (archive precipitation)", "",
           f"- Rainy hours (>= 0.1 mm): {int(wet.sum())} of {len(p)} ({100*wet.mean():.2f}%)",
           f"- Heavy hours (>= 2.5 mm): {int((p >= 2.5).sum())}",
           f"- Days with >= 1 mm: {int((daily >= 1).sum())} of {len(daily)}",
           f"- Rainy hours by month: {wet.groupby(wet.index.strftime('%Y-%m')).sum().astype(int).to_dict()}", ""]
    return out


def aq_native_frequency(aq: pd.DataFrame) -> list[str]:
    out = ["## Air quality: is hourly data interpolated?", "",
           "Share of hours where the value lies exactly on a straight line between its neighbours "
           "(second difference ~ 0), grouped by hour-of-day mod 3. If one group is ~0% and the others "
           "~100%, the hourly series is a linear interpolation of 3-hourly values.", "",
           "| variable | hour%3=0 | hour%3=1 | hour%3=2 | all hours |", "|---|---|---|---|---|"]
    for v in [c for c in ["us_aqi", "pm2_5", "pm10", "ozone", "uv_index"] if c in aq]:
        x = aq[v].astype(float)
        lin = (x.diff().diff().abs() < 1e-6) & x.notna()
        g = lin.groupby(aq.index.hour % 3).mean()
        out.append(f"| {v} | {100*g.get(0,np.nan):.1f}% | {100*g.get(1,np.nan):.1f}% | "
                   f"{100*g.get(2,np.nan):.1f}% | {100*lin.mean():.1f}% |")
    out.append("")
    return out


def native_phase(aq: pd.DataFrame) -> list[str]:
    """Interpolated series show a pattern in |second difference| that repeats every 3 hours."""
    out = ["## Air quality: native-grid phase test", "",
           "Mean |second difference| by UTC hour mod 3. Native hourly data shows no pattern; "
           "a series interpolated from 3-hourly knots shows one phase clearly different.", "",
           "| variable | hour%3=0 | hour%3=1 | hour%3=2 | max/min |", "|---|---|---|---|---|"]
    for v in [c for c in ["pm2_5", "pm10", "nitrogen_dioxide", "sulphur_dioxide",
                          "carbon_monoxide", "ozone"] if c in aq]:
        x = aq[v].astype(float)
        d2 = x.diff().diff().abs().shift(-1)  # centred on the middle point
        g = d2.groupby(aq.index.hour % 3).mean()
        vals = [g.get(i, np.nan) for i in range(3)]
        out.append(f"| {v} | " + " | ".join(f"{a:.4g}" for a in vals) + f" | {max(vals)/min(vals):.2f} |")
    out.append("")
    return out


def compare_temp(arch, hf) -> list[str]:
    a, b = arch["temperature_2m"], hf["temperature_2m"]
    j = pd.concat([a, b], axis=1, keys=["archive", "hist_fc"]).dropna()
    d = (j.archive - j.hist_fc).abs()
    return ["## Archive vs historical-forecast temperature", "",
            f"- Overlapping hours: {len(j)}",
            f"- Exactly identical: {100*(d < 1e-9).mean():.1f}%",
            f"- Mean absolute difference: {d.mean():.3f} C; max {d.max():.2f} C",
            f"- Correlation: {j.corr().iloc[0,1]:.4f}", ""]


def compare_uv(aq, hf) -> list[str]:
    j = pd.concat([aq["uv_index"], hf["uv_index"]], axis=1, keys=["aq", "hist_fc"]).dropna()
    day = j[(j.aq > 0.5) | (j.hist_fc > 0.5)]
    peaks = j.resample("MS").max().round(2)
    return ["## UV index: air-quality API vs historical-forecast API", "",
            f"- Correlation (daylight hours): {day.corr().iloc[0,1]:.3f}",
            f"- Mean ratio hist_fc / aq in daylight: {(day.hist_fc.sum()/day.aq.sum()):.2f}",
            f"- Max: aq {j.aq.max():.2f}, hist_fc {j.hist_fc.max():.2f}",
            "- Monthly peaks:", "", "| month | aq | hist_fc |", "|---|---|---|",
            *[f"| {i.strftime('%Y-%m')} | {r.aq} | {r.hist_fc} |" for i, r in peaks.iterrows()], ""]


def gaps(hf: pd.DataFrame) -> list[str]:
    miss = hf["precipitation_probability"].isna()
    runs, start = [], None
    for t, m in miss.items():
        if m and start is None:
            start = t
        if not m and start is not None:
            runs.append((start, t)); start = None
    if start is not None:
        runs.append((start, miss.index[-1]))
    lines = ["## Historical-forecast precipitation_probability gaps", "",
             f"- Missing hours: {int(miss.sum())}; gap runs: {len(runs)}"]
    lines += [f"  - {a} to {b}" for a, b in runs[:15]]
    wet = pd.concat([hf["precipitation_probability"]], axis=1)
    return lines + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="e.g. 2024-11-19_2026-11-19")
    tag = ap.parse_args().tag
    arch, aq = load("openmeteo_archive", tag), load("openmeteo_air_quality", tag)
    hf = load("openmeteo_historical_forecast", tag)
    parts = [f"# Raw data inspection ({tag})", ""]
    for fn, args in [(rain_summary, (arch,)), (aq_native_frequency, (aq,)), (native_phase, (aq,)),
                     (compare_temp, (arch, hf)), (compare_uv, (aq, hf)), (gaps, (hf,))]:
        parts += fn(*args)
    text = "\n".join(parts)
    out = settings.REPORT_DIR / f"inspection_{tag}.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
