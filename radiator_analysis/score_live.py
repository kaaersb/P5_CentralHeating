#!/usr/bin/env python3
"""
Live scoring: run the fitted detectors on the newest readings and write the
result to the `detections` table, where the monitoring interface reads it.

Runs once and exits. On the VM a systemd timer starts it every minute
(infrastructure/06_scorer.service and 06_scorer.timer).

The detectors are NOT refitted here. They are fitted once by
evaluate_windows.py --save-model, on the same fault-free baseline the
evaluation in the report uses, and loaded from that file. What the live
system flags is therefore exactly what the evaluated detectors would flag.

Which detectors run live
------------------------
The threshold rule, the robust z-score and the Isolation Forest. They are
cheap enough to run every minute. The LSTM autoencoder is evaluated offline
only: it was the slowest detector in the evaluation and would need PyTorch
on the VM.

What is written
---------------
One row per radiator and detector per run:

    state      normal        latest flowing window is not flagged
               low           flagged, but for less than the persistence time
               fault         flagged for at least the persistence time
               not_running   no flowing window in the last 5 minutes
                             (valve closed, or radiator off): nothing to judge
               offline       no reading at all in the last 5 minutes

Usage
-----
    export SUPABASE_URL=https://xxxx.supabase.co
    export SUPABASE_KEY=sb_secret_...          # needs insert on detections
    python3 score_live.py --model model.joblib

    # Test without writing anything, replaying a moment from a CSV export:
    python3 score_live.py --model model.joblib --csv ../data/readings.csv \\
        --now "2026-12-12 22:40" --dry-run
"""
import argparse
import os
import sys
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_windows as ew  # noqa: E402

LOOKBACK_HOURS = 3      # the features need 2 h of history; 1 h of margin
STALE_MIN = 5           # a node silent this long is reported offline
DETECTIONS_TABLE = os.environ.get("DETECTIONS_TABLE", "detections")
METHODS = ["threshold_rule", "z_score", "isolation_forest"]


def to_utc_iso(local_naive: pd.Timestamp) -> str:
    """Local Danish naive time -> UTC ISO string for the database."""
    ts = pd.Timestamp(local_naive).tz_localize(ew.LOCAL_TZ, ambiguous=True,
                                               nonexistent="shift_forward")
    return ts.tz_convert("UTC").isoformat()


def run_start(flags: pd.Series, times: pd.Series) -> pd.Timestamp | None:
    """Start time of the run of True values that ends at the last element."""
    if flags.empty or not bool(flags.iloc[-1]):
        return None
    vals = flags.to_numpy()
    i = len(vals) - 1
    while i > 0 and vals[i - 1]:
        i -= 1
    return times.iloc[i]


def score_radiator(g: pd.DataFrame, params: dict, settings: dict,
                   now: pd.Timestamp) -> list[dict]:
    """Score one radiator's recent readings; one result dict per method."""
    persistence = settings["PERSISTENCE"]
    rows = []

    def row(method, state, **kw):
        base = {"method": method, "state": state, "window_time": None,
                "score": None, "threshold": None, "cooling_c": None,
                "flagged_minutes": None}
        base.update(kw)
        return base

    if g.empty or (now - g["time"].max()) > timedelta(minutes=STALE_MIN):
        return [row(m, "offline") for m in METHODS]

    feats = ew.build_features(g).reset_index(drop=True)
    ok = feats["steady_hot"] & feats[ew.FEATURE_COLUMNS].notna().all(axis=1)

    # Flags on every window, exactly as in evaluate_windows.py.
    dt = feats["delta_t_5m"]
    rule_flag = ok & (dt < settings["RULE_FRACTION"] * params["rule_ref"])

    mad = params["z_mad"]
    z = (params["z_median"] - dt) / mad if mad > 0 else pd.Series(np.nan, index=feats.index)
    z_flag = ok & (z > settings["Z_THRESHOLD"])

    if_score = pd.Series(np.nan, index=feats.index)
    if ok.any():
        if_score[ok] = -params["iforest"].score_samples(
            feats.loc[ok, ew.FEATURE_COLUMNS].to_numpy())
    if_flag = ok & (if_score > params["if_cut"]) & (dt < params["if_gate_level"])

    flags = {"threshold_rule": rule_flag, "z_score": z_flag, "isolation_forest": if_flag}
    scores = {"threshold_rule": dt, "z_score": z, "isolation_forest": if_score}
    thresholds = {
        "threshold_rule": settings["RULE_FRACTION"] * params["rule_ref"],
        "z_score": settings["Z_THRESHOLD"],
        "isolation_forest": params["if_cut"],
    }

    # Judge on the newest flowing window, if there is a recent one.
    recent_ok = ok & (feats["time"] >= now - timedelta(minutes=STALE_MIN))
    if not recent_ok.any():
        return [row(m, "not_running") for m in METHODS]
    last = recent_ok[recent_ok].index[-1]
    t_last = feats.at[last, "time"]

    for m in METHODS:
        f = flags[m].fillna(False)
        detect = ew.runs(f, feats["time"], persistence) & feats["steady_hot"]
        # Persistence is counted over the run that the newest window ends.
        start = run_start(f.loc[:last], feats["time"].loc[:last])
        minutes = (t_last - start).total_seconds() / 60 if start is not None else 0.0

        if bool(detect.iloc[last]):
            state = "fault"
        elif bool(f.iloc[last]):
            state = "low"
        else:
            state = "normal"

        s = scores[m].iloc[last]
        rows.append(row(m, state,
                        window_time=to_utc_iso(t_last),
                        score=None if pd.isna(s) else round(float(s), 4),
                        threshold=round(float(thresholds[m]), 4),
                        cooling_c=None if pd.isna(dt.iloc[last]) else round(float(dt.iloc[last]), 2),
                        flagged_minutes=round(minutes, 1)))
    return rows


def write_rows(rows: list[dict]) -> None:
    url = f"{ew.SUPABASE_URL}/rest/v1/{DETECTIONS_TABLE}"
    headers = {
        "apikey": ew.SUPABASE_KEY,
        "Authorization": f"Bearer {ew.SUPABASE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "return=minimal",
    }
    r = requests.post(url, headers=headers, json=rows, timeout=30)
    if r.status_code not in (200, 201, 204):
        sys.exit(f"Writing detections failed: {r.status_code} {r.text[:300]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="file written by evaluate_windows.py --save-model")
    ap.add_argument("--csv", help="read readings from a CSV export instead of Supabase (testing)")
    ap.add_argument("--now", help="pretend it is this local time (testing with --csv)")
    ap.add_argument("--dry-run", action="store_true", help="print the rows instead of writing them")
    a = ap.parse_args()

    bundle = joblib.load(a.model)
    settings, radiators = bundle["settings"], bundle["radiators"]

    now = (pd.Timestamp(a.now) if a.now
           else pd.Timestamp.now(tz=ew.LOCAL_TZ).tz_localize(None))
    since = now - timedelta(hours=LOOKBACK_HOURS)

    if a.csv:
        df = pd.read_csv(a.csv, parse_dates=["time"])
        df = df[(df["time"] >= since) & (df["time"] <= now)]
    else:
        if not ew.SUPABASE_URL or not ew.SUPABASE_KEY:
            sys.exit("Set SUPABASE_URL and SUPABASE_KEY, or pass --csv.")
        since_utc = pd.Timestamp(since).tz_localize(ew.LOCAL_TZ, ambiguous=True,
                                                    nonexistent="shift_forward")
        raw_since = since_utc.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            df = ew.fetch_readings(since=raw_since)
        except Exception:
            df = pd.DataFrame()
        if df.empty:
            df = pd.DataFrame(columns=["time", "radiator_id", "supply_c", "return_c", "room_c"])

    scored_at = to_utc_iso(now)
    out = []
    for rid, params in radiators.items():
        g = df[df["radiator_id"] == rid].sort_values("time")
        for r in score_radiator(g, params, settings, now):
            r.update({"radiator_id": rid, "scored_at": scored_at,
                      "model_baseline_end": bundle["baseline_end"]})
            out.append(r)

    if a.dry_run:
        cols = ["radiator_id", "method", "state", "flagged_minutes", "cooling_c", "score", "threshold"]
        print(pd.DataFrame(out)[cols].to_string(index=False))
    else:
        write_rows(out)
        summary = ", ".join(f"{r['radiator_id']}/{r['method']}={r['state']}" for r in out)
        print(f"{scored_at}  {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
