import csv
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from itertools import dropwhile
from math import isfinite
from pathlib import Path
from zoneinfo import ZoneInfo

DATA_FILE = Path(__file__).resolve().parent / "example_radiator_data.csv"

REQUIRED_COLUMNS = {
    "timestamp",
    "radiator_id",
    "T_supply",
    "T_return"
}

# ---------------------------------------------------------------------
# Live data from Supabase
# ---------------------------------------------------------------------
# Live mode is used when SUPABASE_URL and SUPABASE_KEY are set. The key is
# the publishable key and stays on the server: the browser only talks to
# this Flask app, never to Supabase directly.

SUPABASE_URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "")

LOCAL_TZ = ZoneInfo("Europe/Copenhagen")

# Radiator ids in the database (apartment_room) -> ids used by the website.
# Extra radiators: add them here, e.g. "apt1_bedroom:rad_bedroom".
RADIATOR_MAP = dict(
    pair.split(":", 1)
    for pair in os.environ.get(
        "HEATMONITOR_RADIATORS", "apt1_living_room:rad_living"
    ).split(",")
    if ":" in pair
)

LIVE_HISTORY_HOURS = 170   # the website shows up to 7 days (168 h)
LIVE_REFRESH_S = 25        # fetch new readings at most this often
PAGE_SIZE = 1000           # Supabase returns at most 1000 rows per request

_cache = {"rows": [], "last_utc": None, "fetched": 0.0}
_lock = threading.Lock()


def live_mode():
    return bool(SUPABASE_URL and SUPABASE_KEY)


def parse_utc(text):
    """Parse a Supabase timestamp such as 2026-12-15T12:13:45.12+00:00.

    Postgres drops trailing zeros from the fraction of a second, and Python
    before 3.11 only accepts 3 or 6 digits there, so pad it to 6 first.
    """
    text = text.replace("Z", "+00:00")
    main, sep, offset = text.partition("+")
    if "." in main:
        whole, frac = main.split(".", 1)
        main = f"{whole}.{(frac + '000000')[:6]}"
    return datetime.fromisoformat(main + sep + offset).astimezone(timezone.utc)


def _fetch_since(since_utc):
    """All readings measured after `since_utc` (a UTC datetime)."""
    import requests

    # New-style keys (sb_...) go in the apikey header only; they are not JWTs.
    headers = {"apikey": SUPABASE_KEY}
    since = since_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    rows, offset = [], 0

    while True:
        response = requests.get(
            f"{SUPABASE_URL}/rest/v1/readings",
            headers=headers,
            params={
                "select": "measured_at,apartment,room,supply_c,return_c,room_c",
                "measured_at": f"gt.{since}",
                "order": "measured_at.asc",
                "limit": PAGE_SIZE,
                "offset": offset,
            },
            timeout=20,
        )
        response.raise_for_status()
        page = response.json()
        rows.extend(page)
        if len(page) < PAGE_SIZE:
            return rows
        offset += PAGE_SIZE


def _to_measurement(row):
    """Database row -> the dictionary format the website uses."""
    radiator_id = RADIATOR_MAP.get(f"{row['apartment']}_{row['room']}")
    supply, return_temp = row.get("supply_c"), row.get("return_c")

    if radiator_id is None or supply is None or return_temp is None:
        return None, None

    measured = parse_utc(row["measured_at"])
    local = measured.astimezone(LOCAL_TZ).replace(tzinfo=None)

    return measured, {
        # Local time, without time zone, in the same format as the CSVs:
        # the frontend cuts the time out of this string.
        "timestamp": local.isoformat(sep=" ", timespec="seconds"),
        "radiator_id": radiator_id,
        "supply": float(supply),
        "return": float(return_temp),
        "room": row.get("room_c"),
    }


def load_live_readings():
    """Readings of the last 7 days from Supabase, grouped by radiator.

    The first call fetches the whole period. Later calls only fetch readings
    newer than the last one already held, at most every LIVE_REFRESH_S
    seconds, so the website's 30-second polling costs one small request.
    """
    with _lock:
        now = time.monotonic()
        if now - _cache["fetched"] >= LIVE_REFRESH_S or not _cache["rows"]:
            start = _cache["last_utc"] or (
                datetime.now(timezone.utc) - timedelta(hours=LIVE_HISTORY_HOURS)
            )
            for row in _fetch_since(start):
                measured, measurement = _to_measurement(row)
                if measurement is None:
                    continue
                _cache["rows"].append(measurement)
                if _cache["last_utc"] is None or measured > _cache["last_utc"]:
                    _cache["last_utc"] = measured

            # Forget what has fallen out of the 7-day window.
            cutoff = (datetime.now(LOCAL_TZ).replace(tzinfo=None)
                      - timedelta(hours=LIVE_HISTORY_HOURS))
            cutoff_s = cutoff.isoformat(sep=" ", timespec="seconds")
            _cache["rows"] = [r for r in _cache["rows"] if r["timestamp"] >= cutoff_s]
            _cache["fetched"] = now

        readings = {}
        for measurement in _cache["rows"]:
            readings.setdefault(measurement["radiator_id"], []).append(measurement)

    if not readings:
        raise ValueError("No live readings in the last 7 days")

    return readings


def latest_reading_age_minutes():
    """Minutes since the newest live reading, or None if there is none."""
    if not _cache["last_utc"]:
        return None
    return (datetime.now(timezone.utc) - _cache["last_utc"]).total_seconds() / 60


# ---------------------------------------------------------------------
# CSV files (demo mode and external test data)
# ---------------------------------------------------------------------

def read_csv_file(file_path):
    """Read and validate measurements, grouped by radiator."""

    readings = {}

    with open(file_path, encoding="utf-8-sig", newline="") as file:

        lines = dropwhile(lambda line: not line.strip(), file)
        reader = csv.DictReader(lines)

        if not REQUIRED_COLUMNS.issubset(reader.fieldnames or []):
            raise ValueError("CSV is missing required columns")

        for row in reader:

            try:
                radiator_id = row["radiator_id"].strip()
                timestamp = row["timestamp"].strip()

                datetime.fromisoformat(timestamp)

                supply = float(row["T_supply"])
                return_temp = float(row["T_return"])

                if not radiator_id or not all(
                    map(isfinite, (supply, return_temp))
                ):
                    raise ValueError("Invalid measurement")

            except (ValueError, TypeError, AttributeError) as error:

                raise ValueError(
                    f"Invalid measurement at CSV line {reader.line_num} "
                    "(relative to header)"
                ) from error

            readings.setdefault(radiator_id, []).append({
                "timestamp": timestamp,
                "radiator_id": radiator_id,
                "supply": supply,
                "return": return_temp
            })

    if not readings:
        raise ValueError("CSV contains no measurements")

    for measurements in readings.values():

        try:
            measurements.sort(
                key=lambda x: datetime.fromisoformat(x["timestamp"])
            )

        except TypeError as error:

            raise ValueError(
                "Inconsistent timestamp time zones for radiator"
            ) from error

    return readings


@lru_cache(maxsize=1)
def load_demo_readings():
    """Cache static example measurements."""

    return read_csv_file(DATA_FILE)


def load_readings():
    """Main integration point for sensor data."""

    if live_mode():
        return load_live_readings()

    external_file = os.environ.get("HEATMONITOR_DATA_FILE")

    if external_file:
        return read_csv_file(Path(external_file))

    return load_demo_readings()


def get_data_source():

    if live_mode():
        return "supabase"

    if os.environ.get("HEATMONITOR_DATA_FILE"):
        return "external_csv"

    return "demo_csv"
