#!/usr/bin/env python3
"""
Export Supabase readings into the CSV format Validate_On_Radiator_Data.py expects.

The validation script in P5_CentralHeating wants:

    timestamp, radiator_id, T_supply, T_return

with timestamps in local Danish time. Supabase stores measured_at in UTC, so
this script converts. It also reports how many usable hours each day has,
because the feature extraction drops any day with fewer than 18 hourly values
and needs five fault-free days to define what normal looks like.

USAGE
-----
    export SUPABASE_URL=https://xxxxxxxx.supabase.co
    export SUPABASE_KEY=sb_publishable_...

    python3 export_from_supabase.py                      # all readings
    python3 export_from_supabase.py --since 2026-11-20   # from a date
    python3 export_from_supabase.py --check              # report only, no file

Then, in the P5_CentralHeating checkout:

    python3 Validate_On_Radiator_Data.py \
        --sensors radiator_data.csv \
        --faults fault_log.csv \
        --outdoor Data/dmi_outdoor_temp_cache.csv
"""
import argparse
import os
import sys

import pandas as pd
import requests

SUPABASE_URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "")
TABLE = os.environ.get("SUPABASE_TABLE", "readings")

PAGE_SIZE = 1000          # PostgREST caps a response at 1000 rows
LOCAL_TZ = "Europe/Copenhagen"

# Minimums taken from Pseudo_Labeling/heat_features.py and
# Validate_On_Radiator_Data.py, so the readiness check matches what the
# pipeline will actually accept.
MIN_HOURS_PER_DAY = 18
REFERENCE_DAYS = 5


def fetch_all(since: str | None) -> pd.DataFrame:
    """Page through the readings table. PostgREST returns at most 1000 rows."""
    headers = {
        "apikey": SUPABASE_KEY,
        "Accept": "application/json",
    }
    rows: list[dict] = []
    offset = 0

    while True:
        params = {
            "select": "node_id,apartment,room,measured_at,supply_c,return_c,room_c",
            "order": "measured_at.asc",
            "limit": PAGE_SIZE,
            "offset": offset,
        }
        if since:
            params["measured_at"] = f"gte.{since}"

        response = requests.get(
            f"{SUPABASE_URL}/rest/v1/{TABLE}",
            headers=headers, params=params, timeout=60,
        )
        if response.status_code != 200:
            sys.exit(f"Supabase returned {response.status_code}: {response.text[:300]}")

        page = response.json()
        rows.extend(page)
        print(f"  fetched {len(rows)} rows", file=sys.stderr)

        if len(page) < PAGE_SIZE:
            break
        offset += PAGE_SIZE

    return pd.DataFrame(rows)


def transform(raw: pd.DataFrame) -> pd.DataFrame:
    """Supabase columns -> the four columns the validation script reads."""
    if raw.empty:
        return pd.DataFrame(columns=["timestamp", "radiator_id", "T_supply", "T_return"])

    df = raw.copy()

    # measured_at is UTC; the validation script treats timestamps as local
    # Danish time, so convert and then drop the timezone to keep it naive.
    ts = pd.to_datetime(df["measured_at"], utc=True, format="mixed")
    df["timestamp"] = ts.dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)

    # One radiator per room. node_id would work too, but apartment_room is
    # what the fault log is easiest to write against.
    df["radiator_id"] = df["apartment"].astype(str) + "_" + df["room"].astype(str)

    df["T_supply"] = pd.to_numeric(df["supply_c"], errors="coerce")
    df["T_return"] = pd.to_numeric(df["return_c"], errors="coerce")

    out = df[["timestamp", "radiator_id", "T_supply", "T_return"]]

    # to_hourly() in heat_features.py drops any hour where either sensor is
    # missing, so rows without a return reading are useless here. Dropping
    # them now makes the readiness numbers below honest.
    before = len(out)
    out = out.dropna(subset=["T_supply", "T_return"])
    dropped = before - len(out)
    if dropped:
        print(f"  dropped {dropped} row(s) with no return reading", file=sys.stderr)

    return out.sort_values(["radiator_id", "timestamp"]).reset_index(drop=True)


def readiness(df: pd.DataFrame) -> None:
    """Report whether there is enough data for the model to run at all."""
    if df.empty:
        print("\nNo usable readings. If only the supply sensor is wired, the")
        print("feature extraction cannot run: every feature is built on the")
        print("difference between supply and return.")
        return

    print(f"\nRows: {len(df)}")
    print(f"Range: {df['timestamp'].min()}  ->  {df['timestamp'].max()}")

    for rid, g in df.groupby("radiator_id"):
        hours = g.set_index("timestamp").resample("1h").size()
        hours = hours[hours > 0]
        per_day = hours.groupby(hours.index.floor("D")).size()
        usable = per_day[per_day >= MIN_HOURS_PER_DAY]

        print(f"\n  {rid}")
        print(f"    days with data:            {len(per_day)}")
        print(f"    days with >= {MIN_HOURS_PER_DAY} hours:     {len(usable)}")

        if len(usable) < REFERENCE_DAYS:
            short = REFERENCE_DAYS - len(usable)
            print(f"    NOT READY: needs {short} more full day(s) before any fault "
                  f"is staged, to define normal behaviour")
        else:
            print(f"    first {REFERENCE_DAYS} usable days become the reference period:")
            for d in usable.index[:REFERENCE_DAYS]:
                print(f"      {d:%Y-%m-%d}  ({per_day[d]} hours)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="radiator_data.csv")
    ap.add_argument("--since", help="only readings at or after this date, e.g. 2026-11-20")
    ap.add_argument("--check", action="store_true",
                    help="report coverage without writing the CSV")
    a = ap.parse_args()

    if not SUPABASE_URL or not SUPABASE_KEY:
        sys.exit("Set SUPABASE_URL and SUPABASE_KEY first.")

    print("Fetching from Supabase...", file=sys.stderr)
    raw = fetch_all(a.since)
    df = transform(raw)
    readiness(df)

    if a.check:
        print("\n(--check given, no file written)")
        return 0

    if df.empty:
        print("\nNothing to write.")
        return 1

    df.to_csv(a.out, index=False, date_format="%Y-%m-%d %H:%M:%S")
    print(f"\nWrote {a.out} ({len(df)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
