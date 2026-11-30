# Hopsworks smoke test

- Python 3.12.0, hopsworks 5.2.3
- Project: Agentweather_datalake; time-travel format: HUDI
- Rows written: 744; read back: 744; match: True
- After re-insert: 744 rows, 744 unique keys
- Timings (s): login 3.3, insert 139.2, read 4.7