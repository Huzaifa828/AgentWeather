"""HTTP helper: explicit timeout, bounded retries with backoff, no secrets logged."""
import logging
import random
import time

import requests

log = logging.getLogger(__name__)
RETRY_STATUS = {429, 500, 502, 503, 504}


class ApiError(RuntimeError):
    """Raised for non-retryable errors or after retries are exhausted."""


def _reason(resp) -> str:
    try:
        return str(resp.json().get("reason", ""))[:200]
    except Exception:
        return (resp.text or "")[:200]


def get_json(url, params, *, timeout=30, max_retries=4, backoff=2.0):
    last = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
        except (requests.Timeout, requests.ConnectionError) as exc:
            last = exc
        else:
            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError as exc:
                    raise ApiError("malformed JSON in response") from exc
            if resp.status_code in RETRY_STATUS:
                last = ApiError(f"HTTP {resp.status_code}")
            else:
                raise ApiError(f"HTTP {resp.status_code}: {_reason(resp)}")
        log.warning("request to %s failed (attempt %d/%d): %s", url, attempt, max_retries, last)
        if attempt < max_retries:
            time.sleep(backoff ** attempt + random.random())
    raise ApiError(f"failed after {max_retries} attempts: {last}")
