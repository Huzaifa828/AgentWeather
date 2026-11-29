# Data dictionary (canonical hourly table)

Time is UTC (`timestamp_utc`, timezone-aware). Convert to Asia/Karachi only for display.
Missing values stay NaN; they are never replaced by zero.

## Metadata columns
| Column | Meaning |
|---|---|
| `timestamp_utc` | Hour start in UTC |
| `source` | `openmeteo_archive`, `openmeteo_air_quality`, `openmeteo_forecast` |
| `data_type` | `modelled` (archive weather, CAMS air quality), `forecast` (live forecast API) |
| `model` | Pinned provider model: `ecmwf_ifs` (weather), `cams_global` (air quality) |
| `retrieved_at` | UTC time the record was fetched |
| `is_native_step` | True when the row lies on the model's native time grid. Air quality: UTC hour divisible by 3. Only native rows may be used as labels |

## Weather (source: archive / forecast; ECMWF IFS model output, hourly native)
| Canonical | Provider variable | Unit | Plausible range | Note |
|---|---|---|---|---|
| `temperature_c` | temperature_2m | degC | -60 to 60 | |
| `relative_humidity_pct` | relative_humidity_2m | % | 0 to 100 | |
| `precipitation_mm` | precipitation | mm per hour | 0 to 500 | Rain event label: >= 0.1 mm |
| `wind_speed_ms` | wind_speed_10m | m/s | 0 to 80 | Requested with `wind_speed_unit=ms` |
| `wind_direction_deg` | wind_direction_10m | degrees (meteorological) | 0 to 360 | 360 equals 0; model with sin/cos |
| `surface_pressure_hpa` | surface_pressure | hPa | 800 to 1100 | Optional predictor |
| `cloud_cover_pct` | cloud_cover | % | 0 to 100 | Optional predictor |

## Air quality (source: Open-Meteo air quality, CAMS global; 3-hourly native, interpolated hourly)
| Canonical | Provider variable | Unit | Plausible range | Note |
|---|---|---|---|---|
| `aqi` | us_aqi | US AQI | 0 to 500 | Modelled AQI computed by Open-Meteo, not a station reading |
| `pm25` | pm2_5 | ug/m3 | 0 to 2000 | Unit per provider docs; confirm in JSON |
| `pm10` | pm10 | ug/m3 | 0 to 5000 | |
| `no2` | nitrogen_dioxide | ug/m3 | 0 to 2000 | |
| `so2` | sulphur_dioxide | ug/m3 | 0 to 3000 | |
| `co` | carbon_monoxide | ug/m3 | 0 to 100000 | |
| `o3` | ozone | ug/m3 | 0 to 1000 | |
| `uv_index` | uv_index | index | 0 to 20 | Cloud-aware per provider; CAMS-based, native rows only for labels |

## Targets (defined in Phase 3, listed here for the contract)
- Primary: value at t+24 h for each of the eight outputs. AQ outputs use native timestamps only.
- `rain_event_h24`: 1 if `precipitation_mm` at t+24 >= 0.1, else 0; the model outputs a probability.
- Wind direction target: sin and cos of the direction at t+24, converted back to degrees.
- Naive baseline: the observed value at t+24-24 = t (same hour of the previous day relative to the target).
