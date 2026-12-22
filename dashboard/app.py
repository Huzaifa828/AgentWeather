"""AgentWeather dashboard (Streamlit). Reads the small snapshot the hourly job publishes; no secrets needed.
Run locally:  streamlit run dashboard/app.py   (set SNAPSHOT_PATH to read a local file instead of the URL)"""
import json
import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

DEFAULT_URL = "https://raw.githubusercontent.com/Huzaifa828/AgentWeather/data/snapshot.json"
STALE_HOURS = 9          # GitHub's free scheduler often runs every 3-4 hours, so allow for gaps
TZ = "Asia/Karachi"
STATUS_LABEL = {"success": "on time", "late_backfill": "computed late", "stale_input": "stale input"}

st.set_page_config(page_title="AgentWeather Karachi", page_icon="🌤️", layout="wide")


@st.cache_data(ttl=300)
def load_snapshot(source: str) -> dict:
    if os.path.exists(source):
        with open(source, encoding="utf-8") as f:
            return json.load(f)
    resp = requests.get(source, timeout=15)
    resp.raise_for_status()
    return resp.json()


def utc(series) -> pd.Series:
    return pd.to_datetime(series, utc=True)


def local(ts) -> pd.Timestamp:
    return pd.Timestamp(ts).tz_convert(TZ)


def fmt(ts) -> str:
    return local(ts).strftime("%a %d %b, %H:%M")


def main():
    source = os.getenv("SNAPSHOT_PATH") or os.getenv("SNAPSHOT_URL") or DEFAULT_URL
    st.title("🌤️ AgentWeather: Karachi")
    st.caption("Temperature forecast 24 hours ahead. All values are **modelled** (ECMWF weather model, CAMS air-quality "
               "model), not readings from a Karachi station. Times are Karachi local time (UTC+5).")
    try:
        snap = load_snapshot(source)
    except Exception as exc:
        st.error(f"The data snapshot could not be loaded ({type(exc).__name__}). It is published by the hourly job; "
                 "try again later.")
        return

    obs, fc = pd.DataFrame(snap["observations"]), pd.DataFrame(snap["forecasts"])
    now = pd.Timestamp.now("UTC")
    obs["t"] = utc(obs["timestamp_utc"])
    generated, latest_obs = utc(pd.Series([snap["generated_at"]]))[0], obs["t"].max()
    age_h = (now - latest_obs) / pd.Timedelta(hours=1)
    if age_h > STALE_HOURS:
        st.warning(f"Data may be out of date: the newest observation is {age_h:.0f} hours old "
                   f"({fmt(latest_obs)}). The hourly job may have been delayed.")
    if snap.get("errors"):
        st.error("The last pipeline run reported problems: " + "; ".join(snap["errors"]))
    st.caption(f"Last update: {fmt(generated)} · newest observation: {fmt(latest_obs)} · "
               f"model version {snap.get('model_version')}")

    # --- current conditions
    cur = obs.sort_values("t").iloc[-1]
    c = st.columns(5)
    c[0].metric("Temperature", f"{cur['temperature_c']:.1f} °C")
    c[1].metric("Humidity", f"{cur['relative_humidity_pct']:.0f} %")
    c[2].metric("Wind", f"{cur['wind_speed_ms']:.1f} m/s")
    native = obs[obs["aq_is_native"].fillna(False) & obs["aqi"].notna()]
    if len(native):
        aq = native.sort_values("t").iloc[-1]
        c[3].metric("AQI (modelled)", f"{aq['aqi']:.0f}", help=f"US AQI from CAMS as of {fmt(aq['t'])}. "
                    "The model produces a new value every 3 hours; other hours are interpolated, so they are not shown.")
        c[4].metric("UV index", f"{aq['uv_index']:.1f}", help=f"As of {fmt(aq['t'])}")

    # --- forecast
    st.subheader("Temperature 24 hours ahead")
    if fc.empty:
        st.info("No forecasts are available yet.")
    else:
        fc["target"], fc["origin"] = utc(fc["forecast_target_at"]), utc(fc["forecast_origin_at"])
        newest = fc.sort_values("origin").iloc[-1]
        d = newest["predicted_value"] - newest["baseline_value"]
        st.metric(f"Forecast for {fmt(newest['target'])}", f"{newest['predicted_value']:.1f} °C",
                  delta=f"{d:+.1f} °C vs. 'same as now'", help="The comparison value is the naive forecast: "
                  "the temperature at the time the forecast was made.")
        fc["label"] = fc["status"].map(STATUS_LABEL).fillna(fc["status"])
        line = alt.Chart(obs).mark_line(color="#4c78a8").encode(
            x=alt.X("t:T", title="Time (UTC)"), y=alt.Y("temperature_c:Q", title="Temperature (°C)", scale=alt.Scale(zero=False)))
        pts = alt.Chart(fc).mark_point(size=60, filled=True).encode(
            x="target:T", y="predicted_value:Q", color=alt.Color("label:N", title="Forecast"),
            tooltip=["target:T", "predicted_value:Q", "label:N"])
        st.altair_chart((line + pts).properties(height=320))
        st.caption("Blue line: modelled temperature at each hour. Dots: forecasts, each plotted at the hour it was "
                   "made for (24 hours after it was issued). 'Computed late' means the hourly job skipped that hour "
                   "and the model produced the forecast afterwards, using only data from before that hour.")

        m = fc[fc["status"].isin(["success", "late_backfill"])].merge(
            obs[["t", "temperature_c"]], left_on="target", right_on="t", how="inner")
        if len(m) >= 6:
            st.markdown(f"**Recent accuracy** ({len(m)} forecasts whose hour has passed; small sample)")
            a = st.columns(2)
            a[0].metric("Model, average error", f"{(m['predicted_value'] - m['temperature_c']).abs().mean():.2f} °C")
            a[1].metric("'Same as now', average error", f"{(m['baseline_value'] - m['temperature_c']).abs().mean():.2f} °C")

        upcoming = fc[fc["target"] > now].sort_values("target")
        if len(upcoming):
            show = upcoming.assign(**{"Target time": upcoming["target"].map(fmt), "Forecast (°C)": upcoming["predicted_value"].round(1),
                                      "Status": upcoming["label"]})[["Target time", "Forecast (°C)", "Status"]]
            with st.expander("Upcoming forecasts"):
                st.dataframe(show, hide_index=True)

    with st.expander("About this data"):
        for k in ("weather", "air_quality", "disclaimer"):
            st.write(snap["attribution"][k])


main()
