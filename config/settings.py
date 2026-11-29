"""Central configuration. No secrets here."""
from pathlib import Path

LOCATION = "Karachi"
LATITUDE = 24.8607
LONGITUDE = 67.0011
TIMEZONE = "GMT"  # request UTC from the API; convert to Asia/Karachi only for display

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
REPORT_DIR = ROOT / "reports" / "data_quality"

HTTP_TIMEOUT_S = 30
HTTP_MAX_RETRIES = 4
CHUNK_DAYS = 90          # keep each request small and polite
PAUSE_BETWEEN_CALLS_S = 0.5
