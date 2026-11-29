# AgentWeather

Agentic multi-metric weather and air-quality forecasting for Karachi (educational project).
Stack: GitHub Actions + Python/Pandas + Hopsworks + LangGraph + Streamlit. Serverless, zero cost.

## Phase 1: data collection (current)
Sources: Open-Meteo archive and forecast (pinned to ECMWF IFS model output) and Open-Meteo air quality
(CAMS global, 3-hourly, interpolated to hourly). No API key needed. See reports/source_feasibility.md.
All values are modelled, not station readings; label them as such everywhere.

### Run (Windows PowerShell)
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python -m pytest -q
    python -m scripts.probe_coverage            # ~30-day sample first
    python -m scripts.probe_coverage --full     # then ~2 years

Outputs: `data/raw/<dataset>/*.csv` (git-ignored) and `reports/data_quality/coverage_*.md|json`.
Attribution: "Weather data by Open-Meteo.com" (CC BY 4.0); air quality via CAMS.
