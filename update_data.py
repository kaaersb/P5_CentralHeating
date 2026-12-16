#!/usr/bin/env python3
"""
Fetch the latest data from Supabase and compute the system-test numbers.

Run this BEFORE run_radiator_analysis.py and run_building_analysis.py.
In PyCharm: right-click this file -> Run 'update_data'.

It writes:
    data/readings.csv                  input to the radiator analysis
    data/radiator_validation_input.csv input to the classifier validation
    results/system_test.txt            data completeness, delivery delay, gaps
    results/live_scoring.txt           what the live scorer reported

Only the PUBLISHABLE key is needed (sb_publishable_...). Never paste the
secret key here. If SUPABASE_URL / SUPABASE_KEY are not set as environment
variables, the script asks for them.
"""
import os
import sys

import numpy as np
import pandas as pd
import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
LOCAL_TZ = "Europe/Copenhagen"
PAGE = 1000

# The sensors were swapped in the database before this moment and corrected
# afterwards; the sign check below is only meaningful from here on.
SWAP_FIXED = pd.Timestamp("2026-12-08 00:00")


def ask(name: str, hint: str) -> str:
    v = os.environ.get(name, "").strip()
    if not v:
        v = input(f"{name} ({hint}): ").strip()
    return v.rstrip("/")


def fetch(url: str, key: str, table: str, select: str, order: str) -> pd.DataFrame:
    rows, offset = [], 0
    while True:
        r = requests.get(f"{url}/rest/v1/{table}",
                         headers={"apikey": key, "Accept": "application/json"},
                         params={"select": select, "order": f"{order}.asc",
                                 "limit": PAGE, "offset": offset}, timeout=60)
        if r.status_code != 200:
            sys.exit(f"{table}: Supabase returned {r.status_code}: {r.text[:300]}")
        page = r.json()
        rows += page
        print(f"  {table}: {len(rows)} rows", end="\r", flush=True)
        if len(page) < PAGE:
            break
        offset += PAGE
    print()
    return pd.DataFrame(rows)


def local(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, format="mixed").dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)


def system_test(raw: pd.DataFrame) -> list[str]:
    df = raw.copy()
    df["t"] = local(df["measured_at"])
    df["rx"] = local(df["received_at"])
    df = df.sort_values("t").reset_index(drop=True)
    L = ["SYSTEM TEST: readings table", "=" * 60]

    span_h = (df["t"].max() - df["t"].min()).total_seconds() / 3600
    expected = span_h * 120
    L.append(f"period:                {df['t'].min():%Y-%m-%d %H:%M} -> {df['t'].max():%Y-%m-%d %H:%M}"
             f"  ({span_h / 24:.1f} days)")
    L.append(f"readings stored:       {len(df)}")
    L.append(f"expected at 30 s:      {expected:.0f}")
    L.append(f"completeness:          {len(df) / expected:.1%}")

    dup = df.duplicated(subset=["node_id", "measured_at"]).sum()
    L.append(f"duplicate readings:    {dup}")

    step = df["t"].diff().dt.total_seconds()
    L.append(f"median interval:       {step.median():.1f} s")
    gaps = df.loc[step > 90, "t"]
    gap_len = step[step > 90]
    L.append(f"gaps longer than 90 s: {len(gaps)}, together {gap_len.sum() / 3600:.1f} h")
    for lim, txt in [(600, "10 min"), (3600, "1 h")]:
        L.append(f"  longer than {txt:6s}:     {(gap_len > lim).sum()}")
    if len(gap_len):
        i = gap_len.idxmax()
        L.append(f"  longest:             {gap_len.max() / 3600:.1f} h, ending {df.loc[i, 't']:%Y-%m-%d %H:%M}")
        L.append("  the ten longest gaps:")
        for j in gap_len.sort_values(ascending=False).index[:10]:
            L.append(f"    {df.loc[j - 1, 't']:%m-%d %H:%M} -> {df.loc[j, 't']:%m-%d %H:%M}"
                     f"  {gap_len[j] / 60:7.1f} min")

    # Longest unbroken run (no gap over 10 minutes): requirement N2
    brk = (step > 600).cumsum()
    runs = df.groupby(brk)["t"].agg(["min", "max"])
    runs["h"] = (runs["max"] - runs["min"]).dt.total_seconds() / 3600
    top = runs.sort_values("h", ascending=False).iloc[0]
    L.append(f"longest run without a gap over 10 min: {top['h'] / 24:.1f} days "
             f"({top['min']:%m-%d %H:%M} -> {top['max']:%m-%d %H:%M})")

    delay = (df["rx"] - df["t"]).dt.total_seconds()
    L.append("")
    L.append("delivery delay (received_at - measured_at):")
    for q in (0.5, 0.95, 0.99):
        L.append(f"  {int(q * 100):2d}th percentile:     {delay.quantile(q):8.1f} s")
    L.append(f"  maximum:             {delay.max():8.1f} s")
    late = delay > 60
    L.append(f"  delivered more than 60 s late (buffered on the node): {late.sum()} "
             f"({late.mean():.2%})")
    neg = delay < -5
    L.append(f"  received before measured (clock error > 5 s): {neg.sum()}")

    L.append("")
    after = df[df["t"] >= SWAP_FIXED]
    dt = pd.to_numeric(after["supply_c"]) - pd.to_numeric(after["return_c"])
    hot = pd.to_numeric(after["supply_c"]) > 30
    L.append(f"sign check after {SWAP_FIXED:%d %b}: supply below return in "
             f"{(dt[hot] < -0.5).mean():.2%} of readings with supply above 30 C")
    for c in ("supply_c", "return_c", "room_c"):
        v = pd.to_numeric(df[c], errors="coerce")
        L.append(f"{c:9s} missing {v.isna().mean():6.1%}   range {v.min():6.2f} .. {v.max():6.2f} C")
    return L


def live_test(det: pd.DataFrame) -> list[str]:
    L = ["LIVE SCORING: detections table", "=" * 60]
    if det.empty:
        return L + ["no rows (is the scorer running?)"]
    det["t"] = local(det["scored_at"])
    runs_at = det["t"].drop_duplicates().sort_values()
    span_h = (runs_at.max() - runs_at.min()).total_seconds() / 3600
    L.append(f"period:            {runs_at.min():%Y-%m-%d %H:%M} -> {runs_at.max():%Y-%m-%d %H:%M}"
             f"  ({span_h:.1f} h)")
    L.append(f"scorer runs:       {len(runs_at)} (expected about {span_h * 60:.0f})")
    step = runs_at.diff().dt.total_seconds()
    L.append(f"interval between runs: median {step.median():.0f} s, "
             f"longer than 3 min: {(step > 180).sum()}, longest {step.max() / 60:.1f} min")
    if "model_baseline_end" in det:
        L.append(f"model baseline end: {', '.join(det['model_baseline_end'].dropna().unique())}")

    L.append("")
    L.append("share of runs in each state, per detector:")
    states = ["normal", "low", "fault", "not_running", "offline"]
    tab = det.pivot_table(index="method", columns="state", values="t", aggfunc="count").reindex(columns=states).fillna(0)
    tab = tab.div(tab.sum(axis=1), axis=0)
    L.append(tab.map(lambda x: f"{x:6.1%}").to_string())

    L.append("")
    L.append("fault alerts (consecutive runs in state 'fault' counted as one):")
    for m, g in det.sort_values("t").groupby("method"):
        f = g["state"].eq("fault")
        start = f & ~f.shift(fill_value=False)
        L.append(f"  {m:17s} {int(start.sum())} alert(s)")
        for t0 in g.loc[start, "t"]:
            end = g[(g["t"] >= t0) & ~f]["t"].min()
            L.append(f"      {t0:%m-%d %H:%M} -> {end:%H:%M}" if pd.notna(end) else f"      {t0:%m-%d %H:%M} -> (ongoing)")
    return L


def main() -> int:
    url = ask("SUPABASE_URL", "https://xxxx.supabase.co")
    key = ask("SUPABASE_KEY", "the publishable key, sb_publishable_...")
    if key.startswith("sb_secret_"):
        sys.exit("That is the secret key. Use the publishable key (sb_publishable_...).")

    print("Fetching readings ...")
    raw = fetch(url, key, "readings",
                "node_id,apartment,room,measured_at,received_at,supply_c,return_c,room_c",
                "measured_at")
    if raw.empty:
        sys.exit("No readings returned.")

    df = raw.copy()
    df["time"] = local(df["measured_at"])
    df["radiator_id"] = df["apartment"].astype(str) + "_" + df["room"].astype(str)
    for c in ("supply_c", "return_c", "room_c"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["supply_c", "return_c"]).sort_values(["radiator_id", "time"])
    df["time"] = df["time"].dt.strftime("%Y-%m-%d %H:%M:%S")

    os.makedirs(DATA, exist_ok=True)
    df[["time", "radiator_id", "supply_c", "return_c", "room_c"]].to_csv(
        os.path.join(DATA, "readings.csv"), index=False)
    df.rename(columns={"time": "timestamp", "supply_c": "T_supply", "return_c": "T_return"})[
        ["timestamp", "radiator_id", "T_supply", "T_return"]].to_csv(
        os.path.join(DATA, "radiator_validation_input.csv"), index=False)
    print(f"Wrote data/readings.csv and data/radiator_validation_input.csv "
          f"({len(df)} readings, up to {df['time'].max()})")

    os.makedirs(RESULTS, exist_ok=True)
    lines = system_test(raw)
    with open(os.path.join(RESULTS, "system_test.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    print("\nFetching detections ...")
    try:
        det = fetch(url, key, "detections", "scored_at,radiator_id,method,state,model_baseline_end",
                    "scored_at")
    except SystemExit as e:
        print(f"  could not read detections: {e}")
        det = pd.DataFrame()
    lines = live_test(det)
    with open(os.path.join(RESULTS, "live_scoring.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    print("\nDone. Next: check data/fault_log.csv, then run run_radiator_analysis.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
