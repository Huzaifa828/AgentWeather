# Source feasibility report (Phase 1)

Updated 2026-11-26. Location: Karachi (24.8607, 67.0011). Project: educational, non-commercial.
Evidence: probe runs on the project machine (`coverage_*`, `inspection_*`, `live_vs_archive_*`, `archive_models`) and provider documentation.

## Sources selected

| Source | Endpoint | Pinned model | Role | data_type | Native resolution | Period obtained |
|---|---|---|---|---|---|---|
| Open-Meteo Historical Weather | archive-api.open-meteo.com/v1/archive | `ecmwf_ifs` | Training weather | modelled | hourly, ~9 km (cell 24.8506, 66.9925) | 2024-11-19 to 2026-11-19, 0% missing |
| Open-Meteo Forecast (past_days) | api.open-meteo.com/v1/forecast | `ecmwf_ifs` | Live weather at inference | forecast | hourly | live; identical to archive over 192 h tested |
| Open-Meteo Air Quality | air-quality-api.open-meteo.com/v1/air-quality | `cams_global` | AQI, pollutants, UV index | modelled | **3-hourly, ~0.4 deg (~45 km)**, interpolated to hourly | 2024-11-19 to 2026-11-19, 0% missing |

## Rejected sources
| Source | Reason |
|---|---|
| AQICN / WAQI | Terms forbid redistribution as cached/archived data; historical access unconfirmed |
| OpenAQ | Karachi coverage unchecked; unnecessary with one modelled AQ source |
| Direct CAMS (ADS) download | Same CAMS data already reachable via Open-Meteo |
| Open-Meteo Historical Forecast | Identical to the archive for temperature (100% of 17,544 h); UV capped near 7.85 |

## Findings that shape the design

1. **The archive is not ERA5.** The default archive response is identical to `ecmwf_ifs` and `best_match` and differs from `era5`, `era5_land` and `era5_ensemble`, in both a recent window and July 2025. It is operational ECMWF IFS model output, so the label is `modelled`, not `reanalysis`. Clients now pin `models=ecmwf_ifs` so a provider default change cannot silently alter the data. Weather targets are model values, not station measurements, and the report and dashboard must say so.
2. **No train/serve skew for weather.** Live forecast-API past-day values are identical to the archive (7 variables, 192 h, zero bias and error), consistent with both using IFS.
3. **Air quality is CAMS 3-hourly, interpolated.** The provider documents 3-hourly global CAMS and hourly interpolation. The native-phase test supports this: mean |second difference| is about twice as large at UTC hours divisible by 3 for NO2, SO2, CO and ozone (CO 92.1 vs 48.2 and 48.2), with weaker, same-direction signals for PM2.5 and PM10. Rule: AQ labels use only rows with `is_native_step` (UTC hour % 3 == 0). 24 is a multiple of 3, so the 24-hour-ahead target stays on the native grid; intermediate AQ horizons are multiples of 3.
4. **UV** comes from the air-quality API (archive UV is all null). It is cloud-aware per provider docs, peaks at 10-12 in Mar-Jun and dips in monsoon months. It is CAMS-based, so rule 3 applies.
5. **Rain.** Event = precipitation >= 0.1 mm in the hour. Base rate 7.1% (1,246 of 17,544 h); 34 hours >= 2.5 mm; nearly all rain falls Jun-Oct. A 70/20/10 split puts the test window at about 2026-09-07 to 2026-11-19 with roughly 100 rainy hours, so use rolling-origin evaluation and report event counts.
6. **Spatial scales differ.** Weather ~9 km; AQ native ~45 km. AQ is citywide-scale context, not a local station reading.
7. **Reference benchmark caveat.** Our weather targets are ECMWF model values, and the same model's live forecasts are available from the forecast API. Beating that forecast is not expected; report it as an external reference, not a goal.

## Terms, attribution, quotas (Open-Meteo Terms of Use and license pages)
| Item | Status |
|---|---|
| Free API: non-commercial only; under 10,000 calls/day, 5,000/hour, 600/minute | Official |
| Data license CC BY 4.0 (copy, redistribute, adapt with attribution and indication of changes) | Official; storing in Hopsworks and displaying on the dashboard is permitted with attribution |
| Weather attribution | "Weather data by Open-Meteo.com" with a link, shown next to the data |
| Air-quality attribution | Clear attribution to the CAMS ENSEMBLE data provider plus a reference to Open-Meteo. Suggested: "Contains CAMS ENSEMBLE data (Copernicus Atmosphere Monitoring Service), via Open-Meteo.com" |
| Call volume | Hourly live ingestion about 2-3 calls/hour, far below limits |
| Shared GitHub runner IPs | Possible 429s; client retries with backoff; catch-up logic needed |

## Data-type labels (final)
- `modelled`: archive weather (ECMWF IFS), AQI, pollutants, UV (CAMS). `forecast`: live forecast-API values. Each row also carries `model`.
- Dashboard wording: "modelled AQI (CAMS, ~45 km, 3-hourly)" and "model-analysed weather (ECMWF IFS)". Never "observed".

## Open items
- Re-run `probe_coverage` (30-day sample) and `compare_live_vs_archive` to confirm the pinned `models=ecmwf_ifs` requests work on both endpoints.
- Confirm provider units from `hourly_units` in the coverage JSON.
