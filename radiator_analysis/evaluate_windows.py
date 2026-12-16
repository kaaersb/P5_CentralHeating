#!/usr/bin/env python3
"""
Window-level anomaly detection and evaluation for the radiator nodes.

WHY THIS EXISTS
---------------
Validate_On_Radiator_Data.py in P5_CentralHeating classifies calendar days.
That suits district heating meter data, but it cannot see a staged fault that
lasts under 12 hours, because a short episode is averaged away in a daily
mean. Running a radiator at maximum for a full day to produce one evaluable
data point is expensive and, for a 4-month project, slow.

This script works at the sampling resolution instead. A 45-minute episode
covers 90 windows at 30 s sampling, which is enough to detect, and the
annotated start and end times come from a fault log you write by hand.

WHAT IT IMPLEMENTS
------------------
The evaluation design from section 4.5.3 of the report, at window resolution:

  1. False alarm rate on known-normal data, measured on a reserved part of
     the baseline that is used for neither fitting nor threshold setting.
  2. Agreement between the Isolation Forest and the threshold rule.
  3. Detection of annotated episodes, reported per episode with the delay
     between the episode start and the first detection.

The baseline is split chronologically into three parts: fit, threshold and
holdout. A random split would let the model see almost the same data twice,
because neighbouring 30-second readings are nearly identical.

USAGE
-----
    export SUPABASE_URL=https://xxxxxxxx.supabase.co
    export SUPABASE_KEY=sb_publishable_...

    # before any fault is staged: does the data support detection yet?
    python3 evaluate_windows.py --baseline-end "2026-11-20 08:00"

    # after staging episodes
    python3 evaluate_windows.py \
        --baseline-end "2026-11-20 08:00" \
        --faults fault_log_minutes.csv

FAULT LOG FORMAT (minute resolution, local Danish time)
    radiator_id,start,end,fault_type
    apt1_living_room,2026-11-20 09:00,2026-11-20 09:45,radiator_covered
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import IsolationForest

SUPABASE_URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "")
TABLE = os.environ.get("SUPABASE_TABLE", "readings")

PAGE_SIZE = 1000
LOCAL_TZ = "Europe/Copenhagen"

# Chronological split of the baseline period.
FIT_FRACTION = 0.50
THRESHOLD_FRACTION = 0.25
# the remaining 0.25 is the holdout used for the false alarm rate

# How the baseline is divided into fit, threshold and holdout.
#   "chronological": the first 50 % of baseline windows, the next 25 %, the
#       last 25 %. Simple, but when the radiator heats far more on some days
#       than others, the fit portion can end up covering only a few days.
#   "daily": each calendar day is split 50/25/25 in time order, and the
#       parts are pooled. Every portion then spans the whole baseline period
#       and its range of weather, while each day's fit, threshold and
#       holdout windows stay in separate consecutive blocks.
SPLIT_MODE = "chronological"

# A detection must persist this many consecutive windows. At 30 s sampling
# 10 windows is 5 minutes, so one bad sample cannot raise an alert, while a
# 45-minute episode still has ample room to be caught.
PERSISTENCE = 10

# --- the steady-hot gate ---------------------------------------------
# Only windows where water is actually flowing and the pipe is not mid
# transition are scored. Two reasons, both learned the hard way:
#
#  * The measured inlet sits at room temperature whenever the thermostatic
#    valve is shut, so for roughly half the time there is no flow and the
#    cooling is a meaningless 0 C. Feeding those windows to the model makes
#    the normal operating envelope span nearly the whole feature space, and
#    then nothing can be anomalous.
#
#  * While the pipe is warming or cooling, the cooling ratio is dominated by
#    thermal lag rather than by how well the radiator is working. Those
#    transition windows form sparse tails in the feature space, and an
#    Isolation Forest scores sparse tails as highly anomalous. Calibrating
#    the alert threshold on a distribution containing them pushes it above
#    the score a real fault earns, which is how an earlier version of this
#    script missed every staged episode while reporting zero false alarms.
#
# A radiator that is cold cannot be diagnosed for flow faults at all. That
# is a limit of the method, not a bug: a closed valve and a radiator
# somebody switched off produce the same two temperatures. Detecting the
# latter needs a demand signal (outdoor temperature, or the room sitting
# below setpoint), which is a separate question from this one.
HOT_MARGIN_C = 10.0      # supply must be this far above room temperature
# Raised from 0.2 after the 8 December experiment. Covering the radiator
# warms the thermostat head, the valve throttles, and the supply falls at
# 0.3 to 0.6 C/min — so a tight slope limit excluded the whole second half
# of the episode, which is exactly where the cooling collapsed. The gate was
# discarding the fault's own signature. 0.5 keeps the diagnostic part while
# still excluding the initial warm-up, where theta is meaningless. This is a
# stopgap: the proper fix is to gate on the supply still being hot rather
# than on how fast it is moving.
MAX_SLOPE_C_PER_MIN = 0.5

# Quantile of the baseline score distribution used as the alert threshold.
# Set once on the threshold split and never adjusted afterwards: tuning it
# until the results look good is the weakness the report criticises in the
# unlabelled literature.
THRESHOLD_QUANTILE = 0.99

# The threshold rule, used as the baseline method to compare against.
# Flags a window whose 5-minute mean cooling falls below this fraction of
# the baseline median cooling.
RULE_FRACTION = 0.5

# Alert level for the robust z-score on cooling. Three MAD-sigmas below the
# reference median; on the November baseline this flagged exactly the two
# degradation events that all three methods agreed on, and nothing else.
Z_THRESHOLD = 3.0


# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------

def fetch_readings(since: str | None = None) -> pd.DataFrame:
    headers = {"apikey": SUPABASE_KEY, "Accept": "application/json"}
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

        r = requests.get(f"{SUPABASE_URL}/rest/v1/{TABLE}",
                         headers=headers, params=params, timeout=60)
        if r.status_code != 200:
            sys.exit(f"Supabase returned {r.status_code}: {r.text[:300]}")

        page = r.json()
        rows.extend(page)
        print(f"  fetched {len(rows)} rows", file=sys.stderr)
        if len(page) < PAGE_SIZE:
            break
        offset += PAGE_SIZE

    return prepare(pd.DataFrame(rows))


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Supabase rows -> local-time frame with one row per reading."""
    if raw.empty:
        return raw

    df = raw.copy()
    ts = pd.to_datetime(df["measured_at"], utc=True, format="mixed")
    df["time"] = ts.dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
    df["radiator_id"] = df["apartment"].astype(str) + "_" + df["room"].astype(str)

    for col in ("supply_c", "return_c", "room_c"):
        if col not in df:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["supply_c", "return_c"])
    return df[["time", "radiator_id", "supply_c", "return_c", "room_c"]] \
        .sort_values(["radiator_id", "time"]).reset_index(drop=True)


# ---------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------

def build_features(g: pd.DataFrame) -> pd.DataFrame:
    """
    Features for one radiator. Everything is a difference, a rate of change,
    or a deviation from the radiator's own recent behaviour. Absolute
    temperatures are left out on purpose: a clamp-on sensor carries a fixed
    offset from the true water temperature, and that offset would otherwise
    be the strongest signal the model sees.

    THE THERMOSTAT CYCLE IS THE HARD PART
    A thermostatic radiator valve opens and closes roughly every half hour,
    so low cooling is a normal state for part of every cycle. A detector
    built on instantaneous cooling alone therefore cannot tell a covered
    radiator from a valve that has simply closed, and it will either miss
    the fault or flag every cycle. The duty-cycle and amplitude features
    below describe the cycle itself, which is what the staged conditions
    actually disturb: covering the radiator and holding the thermostat open
    both change how often and how far the valve swings, not only where the
    cooling sits at one instant.
    """
    out = g.set_index("time").sort_index()

    out["delta_t"] = out["supply_c"] - out["return_c"]

    # 5-minute smoothing. Short enough to keep a 45-minute episode sharp.
    out["delta_t_5m"] = out["delta_t"].rolling("5min", min_periods=3).mean()
    out["supply_5m"] = out["supply_c"].rolling("5min", min_periods=3).mean()
    out["return_5m"] = out["return_c"].rolling("5min", min_periods=3).mean()

    # Rate of change per minute over 5 minutes.
    out["supply_slope"] = out["supply_c"].diff(10) / 5.0
    out["return_slope"] = out["return_c"].diff(10) / 5.0

    # Deviation of the short-term cooling from the slower trend.
    out["delta_t_2h"] = out["delta_t"].rolling("2h", min_periods=20).mean()
    out["delta_t_dev"] = out["delta_t_5m"] - out["delta_t_2h"]

    # --- the cycle ---
    # "Valve open" is defined against the radiator's own recent swing rather
    # than a fixed temperature, so it survives the sensor offset and the
    # night setback.
    lo = out["supply_c"].rolling("2h", min_periods=20).min()
    hi = out["supply_c"].rolling("2h", min_periods=20).max()
    out["supply_range_2h"] = hi - lo
    out["valve_open"] = out["supply_5m"] > (lo + 0.4 * (hi - lo))

    # Share of the last 30 minutes with the valve open. A thermostat held at
    # maximum drives this to 1 and keeps it there; a closed valve drives it
    # to 0. Normal cycling sits in between.
    out["duty_30m"] = out["valve_open"].astype(float) \
        .rolling("30min", min_periods=20).mean()

    # Where the supply sits inside its own recent range.
    out["supply_rel"] = (out["supply_5m"] - lo) / (hi - lo).where(hi - lo > 1)

    # Cooling ratio. Uses the measured room temperature when a room sensor
    # is fitted and falls back to 20 C otherwise, which is the same
    # assumption heat_features.py makes.
    room = out["room_c"].fillna(20.0)
    den = (out["supply_5m"] - room)
    out["theta"] = ((out["return_5m"] - room) / den.where(den > 2)).clip(-1, 2)

    out["hour"] = out.index.hour

    # The gate. See HOT_MARGIN_C above for why this exists.
    out["steady_hot"] = ((out["supply_5m"] - room) > HOT_MARGIN_C) \
        & (out["supply_slope"].abs() < MAX_SLOPE_C_PER_MIN)

    return out.reset_index()


# Kept deliberately small. An Isolation Forest splits on randomly chosen
# dimensions, so every feature carrying no signal dilutes the ones that do.
#
# Once the steady-hot gate is applied, the duty cycle and the position of
# the supply within its range no longer separate anything: inside a steady
# flowing window they are near-constant by construction. What remains is
# how much the water cools and how that compares with the radiator's own
# recent behaviour.
FEATURE_COLUMNS = [
    "delta_t_5m",
    "delta_t_dev",
    "theta",
]


# ---------------------------------------------------------------------
# Episodes
# ---------------------------------------------------------------------

def load_faults(path: str | None) -> pd.DataFrame:
    cols = ["radiator_id", "start", "end", "fault_type"]
    if not path:
        return pd.DataFrame(columns=cols)
    log = pd.read_csv(path, parse_dates=["start", "end"])
    missing = set(cols) - set(log.columns)
    if missing:
        sys.exit(f"Fault log is missing columns: {sorted(missing)}")
    return log


def mark_episodes(df: pd.DataFrame, log: pd.DataFrame) -> pd.DataFrame:
    """Tag each row with the episode active at that moment, if any."""
    df = df.copy()
    df["in_episode"] = False
    df["episode_id"] = pd.NA

    for i, f in log.iterrows():
        m = ((df["radiator_id"] == f["radiator_id"])
             & (df["time"] >= f["start"]) & (df["time"] < f["end"]))
        df.loc[m, "in_episode"] = True
        df.loc[m, "episode_id"] = i

    return df


def runs(flags: pd.Series, times: pd.Series, persistence: int) -> pd.Series:
    """True where a flag is part of a run of at least `persistence` flags.

    This marks the WHOLE run, including its first windows, once the run turns
    out to be long enough. That is right for counting alerts and coverage,
    but it looks ahead in time. For when an alert would actually be raised
    in a live system, use alert_raised().
    """
    run_id = (flags != flags.shift()).cumsum()
    run_len = flags.groupby(run_id).transform("size")
    return flags & (run_len >= persistence)


def alert_raised(flags: pd.Series, persistence: int) -> pd.Series:
    """True from the window at which a run of flags reaches `persistence`.

    Causal version of runs(): uses only past windows, so the first True is the
    moment a live system would raise the alert.
    """
    flags = flags.fillna(False).astype(bool)
    run_id = (flags != flags.shift()).cumsum()
    count = flags.astype(int).groupby(run_id).cumsum()
    return flags & (count >= persistence)


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------

def _split3(b: pd.DataFrame):
    n = len(b)
    i_fit = int(n * FIT_FRACTION)
    i_thr = int(n * (FIT_FRACTION + THRESHOLD_FRACTION))
    return b.iloc[:i_fit], b.iloc[i_fit:i_thr], b.iloc[i_thr:]


def split_baseline(baseline: pd.DataFrame):
    """Fit / threshold / holdout portions according to SPLIT_MODE."""
    if SPLIT_MODE == "daily":
        parts = [_split3(g) for _, g in baseline.groupby(baseline["time"].dt.date)]
        return tuple(pd.concat([p[i] for p in parts]) for i in range(3))
    return _split3(baseline)


def evaluate(df: pd.DataFrame, log: pd.DataFrame,
             baseline_end: pd.Timestamp, lines: list[str],
             fitted: dict | None = None) -> pd.DataFrame:
    """Fit, score and evaluate every radiator.

    If `fitted` is a dict, the fitted parameters of each radiator are stored
    in it under the radiator id, so they can be saved and reused by the live
    scorer (score_live.py) without refitting.
    """
    results = []

    for rid, g in df.groupby("radiator_id"):
        feats = build_features(g)
        feats["radiator_id"] = rid
        feats = mark_episodes(feats, log[log["radiator_id"] == rid])

        # Only steady flowing windows are scored. Everything else is a
        # radiator that is not running, which carries no information about
        # how well it transfers heat.
        usable = feats[feats["steady_hot"]].dropna(subset=FEATURE_COLUMNS)
        baseline = usable[(usable["time"] < baseline_end) & (~usable["in_episode"])]

        lines.append(f"\n{'=' * 68}\n{rid}\n{'=' * 68}")
        lines.append(f"readings:            {len(feats)}")
        lines.append(f"steady-hot windows:  {len(usable)} "
                     f"({len(usable) / max(len(feats), 1):.0%} of readings)")
        lines.append(f"baseline windows:    {len(baseline)}")

        if len(baseline) < 500:
            lines.append("NOT READY: fewer than 500 complete baseline windows. "
                         "Collect more fault-free data before staging anything.")
            continue

        fit, thr, holdout = split_baseline(baseline)

        lines.append(f"  fit:       {len(fit):6d} windows  "
                     f"{fit['time'].min()} -> {fit['time'].max()}")
        lines.append(f"  threshold: {len(thr):6d} windows  "
                     f"{thr['time'].min()} -> {thr['time'].max()}")
        lines.append(f"  holdout:   {len(holdout):6d} windows  "
                     f"{holdout['time'].min()} -> {holdout['time'].max()}")

        # --- Isolation Forest, fitted on the fit split only ---
        model = IsolationForest(n_estimators=200, random_state=42)
        model.fit(fit[FEATURE_COLUMNS].to_numpy())

        feats["score"] = np.nan
        feats.loc[usable.index, "score"] = -model.score_samples(
            usable[FEATURE_COLUMNS].to_numpy())

        cut = float(np.quantile(feats.loc[thr.index, "score"], THRESHOLD_QUANTILE))
        lines.append(f"\nIsolation Forest threshold (q{THRESHOLD_QUANTILE:.2f} "
                     f"of the threshold split): {cut:.4f}")

        # Direction gate. An Isolation Forest is two-sided: it scores a
        # window as anomalous for being unusual in any direction, so on real
        # data it flags unusually GOOD cooling as readily as unusually bad.
        # Six of the eight alerts it raised on the November baseline had
        # cooling of 13 to 21 C, which is healthy behaviour and not a fault.
        # Only degradation is of interest, so an alert also requires cooling
        # below the lower quartile of the fit period.
        gate_level = float(fit["delta_t_5m"].quantile(0.25))
        feats["if_flag"] = (feats["score"] > cut) \
            & (feats["delta_t_5m"] < gate_level)
        feats["if_detect"] = runs(feats["if_flag"].fillna(False),
                                  feats["time"], PERSISTENCE) & feats["steady_hot"]
        lines.append(f"Direction gate: cooling below the fit lower quartile, "
                     f"{gate_level:.2f} C")

        # A robust one-sided score on cooling alone, as a second comparison
        # alongside the fixed-fraction rule. The MAD is used rather than the
        # standard deviation so that a fault sitting inside the fit period
        # cannot inflate the spread it is measured against.
        med = float(fit["delta_t_5m"].median())
        mad = float((fit["delta_t_5m"] - med).abs().median()) * 1.4826
        feats["z_cooling"] = (med - feats["delta_t_5m"]) / mad if mad > 0 else np.nan
        # Masked by the gate: a run of low cooling while the radiator is
        # warming up or shut is not a detection, and leaving it unmasked
        # made the exported column flag warm-up transients.
        feats["z_flag"] = feats["steady_hot"] & (feats["z_cooling"] > Z_THRESHOLD)
        feats["z_detect"] = runs((feats["z_cooling"] > Z_THRESHOLD).fillna(False),
                                 feats["time"], PERSISTENCE) & feats["steady_hot"]
        lines.append(f"Robust z-score: median {med:.2f} C, MAD-sigma {mad:.2f} C, "
                     f"alert at z > {Z_THRESHOLD}")

        # --- Threshold rule baseline ---
        ref_dt = float(fit["delta_t_5m"].median())
        # Gated the same way, otherwise the rule flags every closed valve.
        feats["rule_flag"] = feats["steady_hot"] \
            & (feats["delta_t_5m"] < RULE_FRACTION * ref_dt)
        feats["rule_detect"] = runs(feats["rule_flag"].fillna(False),
                                    feats["time"], PERSISTENCE) & feats["steady_hot"]
        lines.append(f"Threshold rule: cooling below {RULE_FRACTION:.0%} of "
                     f"{ref_dt:.2f} C, i.e. below {RULE_FRACTION * ref_dt:.2f} C")

        if fitted is not None:
            fitted[rid] = {
                "iforest": model,
                "if_cut": cut,
                "if_gate_level": gate_level,
                "z_median": med,
                "z_mad": mad,
                "rule_ref": ref_dt,
                "fit_start": str(fit["time"].min()),
                "fit_end": str(fit["time"].max()),
                "fit_windows": int(len(fit)),
            }

        # --- 1. False alarm rate on the holdout ---
        hold = feats.loc[holdout.index]
        # Hours actually covered by holdout windows (gaps between days or
        # between blocks are not counted), so per-week rates are not diluted.
        gaps = hold["time"].diff().dt.total_seconds().fillna(0)
        span_h = gaps[gaps <= 300].sum() / 3600
        lines.append(f"\n1. FALSE ALARM RATE on {span_h:.1f} h of reserved "
                     f"fault-free flowing data")
        for name, col in [("Isolation Forest", "if_detect"),
                          ("robust z-score", "z_detect"),
                          ("threshold rule", "rule_detect")]:
            ep = episodes_of(hold, col)
            per_day = len(ep) / span_h * 24 if span_h else float("nan")
            lines.append(f"   {name:18s} {len(ep):3d} alert(s)"
                         f"   {per_day:5.2f} per 24 h of flowing operation"
                         f"   ({ends_cycle(feats, ep)} followed by the valve closing within 15 min)")

        # Base rate for the bracketed numbers above: how many fault-free
        # flowing windows are followed by the valve closing within 15 min.
        tl = feats.sort_values("time")
        off_t = tl.loc[~tl["steady_hot"], "time"].to_numpy()
        on = tl[tl["steady_hot"] & ~tl["in_episode"]]["time"].to_numpy()
        if len(off_t) and len(on):
            k = np.searchsorted(off_t, on, side="right")
            ok_k = k < len(off_t)
            gap_min = (off_t[np.minimum(k, len(off_t) - 1)] - on) / np.timedelta64(1, "m")
            share = float(np.mean(ok_k & (gap_min <= 15)))
            lines.append(f"   for comparison, {share:.0%} of all fault-free flowing windows "
                         f"are followed by the valve closing within 15 min")

        # --- 2. Agreement between methods ---
        both = feats.dropna(subset=["score"])
        lines.append(f"\n2. AGREEMENT between methods (windows with an alert, Jaccard overlap)")
        names = [("Isolation Forest", "if_detect"), ("robust z-score", "z_detect"),
                 ("threshold rule", "rule_detect")]
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = both[names[i][1]], both[names[j][1]]
                inter, union = int((a & b).sum()), int((a | b).sum())
                lines.append(f"   {names[i][0]:16s} vs {names[j][0]:16s} "
                             f"both {inter:5d}  either {union:5d}  "
                             f"Jaccard {inter / union if union else float('nan'):.3f}")

        # --- 3. Per-episode detection ---
        rlog = log[log["radiator_id"] == rid]
        lines.append(f"\n3. ANNOTATED EPISODES ({len(rlog)})")
        if rlog.empty:
            lines.append("   none logged yet")
        for _, f in rlog.iterrows():
            all_win = feats[(feats["time"] >= f["start"]) & (feats["time"] < f["end"])]
            win = all_win[all_win["steady_hot"]]
            dur_min = (f["end"] - f["start"]).total_seconds() / 60
            lines.append(f"   {f['fault_type']:20s} {f['start']:%m-%d %H:%M} "
                         f"+{dur_min:.0f} min, {len(all_win)} readings, "
                         f"{len(win)} steady-hot")

            if all_win.empty:
                lines.append("      no data in this interval")
                continue
            if win.empty:
                # Not a miss. The radiator was not running, so there was
                # nothing to judge: a shut valve and a radiator somebody
                # turned off look identical from supply and return alone.
                lines.append("      NOT ASSESSABLE: no flowing windows during "
                             "this episode.")
                lines.append("      This condition stops the flow, so it "
                             "cannot be detected from cooling.")
                continue

            for name, col, flag_col in [("Isolation Forest", "if_detect", "if_flag"),
                                        ("robust z-score", "z_detect", "z_flag"),
                                        ("threshold rule", "rule_detect", "rule_flag")]:
                hits = win[win[col]]
                if hits.empty:
                    lines.append(f"      {name:18s} MISSED")
                else:
                    delay = (hits["time"].iloc[0] - f["start"]).total_seconds() / 60
                    raised = alert_raised(feats[flag_col], PERSISTENCE) & feats["steady_hot"]
                    rwin = all_win.index[raised.loc[all_win.index].to_numpy()]
                    alert_txt = (f"alert raised after "
                                 f"{(feats.loc[rwin[0], 'time'] - f['start']).total_seconds() / 60:5.1f} min"
                                 if len(rwin) else "alert raised after the episode ended")
                    cover = len(hits) / len(win)
                    lines.append(f"      {name:18s} first flagged window after "
                                 f"{delay:5.1f} min, {alert_txt}, covering {cover:.0%} of "
                                 f"the flowing windows")

        # --- 4. Fault-free data after the baseline period ---
        # The detectors were fitted and their thresholds fixed on data before
        # baseline_end. Flowing windows after it that are not inside an
        # annotated episode were never seen during fitting, so they give a
        # second, prospective false alarm rate for the same frozen detectors.
        after = feats[feats["steady_hot"] & (feats["time"] >= baseline_end)
                      & (~feats["in_episode"])]
        lines.append(f"\n4. FALSE ALARM RATE after the baseline period")
        if after.empty:
            lines.append("   no fault-free flowing data after the baseline end yet")
        else:
            gaps = after["time"].diff().dt.total_seconds().fillna(0)
            span_h = gaps[gaps <= 300].sum() / 3600
            lines.append(f"   {after['time'].min()} -> {after['time'].max()}, "
                         f"{span_h:.1f} h of fault-free flowing data")
            for name, col in names:
                ep = episodes_of(after, col)
                per_day = len(ep) / span_h * 24 if span_h else float("nan")
                lines.append(f"   {name:18s} {len(ep):3d} alert(s)"
                             f"   {per_day:5.2f} per 24 h of flowing operation"
                             f"   ({ends_cycle(feats, ep)} followed by the valve closing within 15 min)")
                for st, en in ep:
                    lines.append(f"      {st:%m-%d %H:%M} -> {en:%H:%M}")

        results.append(feats)

    return pd.concat(results) if results else pd.DataFrame()


def ends_cycle(feats: pd.DataFrame, ep: list[tuple], minutes: int = 15) -> int:
    """How many alerts are followed, within `minutes`, by the radiator
    leaving the steady-hot state, i.e. the thermostat closing the valve."""
    n = 0
    for _, en in ep:
        nxt = feats[(feats["time"] > en) & (feats["time"] <= en + pd.Timedelta(minutes=minutes))]
        n += bool((~nxt["steady_hot"]).any())
    return n


def episodes_of(df: pd.DataFrame, col: str) -> list[tuple]:
    """Collapse consecutive detections into (start, end) pairs."""
    d = df[df[col]]
    if d.empty:
        return []
    gap = d["time"].diff() > pd.Timedelta("10min")
    group = gap.cumsum()
    return [(g["time"].min(), g["time"].max()) for _, g in d.groupby(group)]


# ---------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-end", required=True,
                    help="local time before which data is treated as fault-free, "
                         "e.g. \"2026-11-20 08:00\"")
    ap.add_argument("--faults", help="fault log CSV (minute resolution)")
    ap.add_argument("--csv", help="read readings from a CSV instead of Supabase "
                                  "(columns: time, radiator_id, supply_c, return_c, room_c)")
    ap.add_argument("--out", default="window_evaluation.txt")
    ap.add_argument("--detections", default="window_detections.csv")
    ap.add_argument("--split", choices=["chronological", "daily"], default="chronological",
                    help="how the baseline is divided into fit, threshold and holdout")
    ap.add_argument("--save-model", metavar="PATH",
                    help="also save the fitted detectors to this file, for "
                         "the live scorer (score_live.py)")
    a = ap.parse_args()

    if a.csv:
        df = pd.read_csv(a.csv, parse_dates=["time"])
    else:
        if not SUPABASE_URL or not SUPABASE_KEY:
            sys.exit("Set SUPABASE_URL and SUPABASE_KEY, or pass --csv.")
        print("Fetching from Supabase...", file=sys.stderr)
        df = fetch_readings()

    if df.empty:
        sys.exit("No usable readings. Both sensors must be wired: every "
                 "feature is built on supply minus return.")

    global SPLIT_MODE
    SPLIT_MODE = a.split

    log = load_faults(a.faults)
    baseline_end = pd.Timestamp(a.baseline_end)

    lines = ["WINDOW-LEVEL EVALUATION",
             f"baseline ends: {baseline_end}",
             f"persistence:   {PERSISTENCE} windows",
             f"threshold:     q{THRESHOLD_QUANTILE:.2f} of the threshold split",
             f"split:         {SPLIT_MODE}"]

    fitted: dict = {}
    scored = evaluate(df, log, baseline_end, lines, fitted)

    text = "\n".join(lines)
    print(text)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")

    if not scored.empty:
        keep = ["time", "radiator_id", "delta_t_5m", "theta", "score",
                "if_flag", "if_detect", "z_cooling", "z_detect",
                "rule_flag", "rule_detect", "steady_hot",
                "in_episode", "episode_id"]
        scored[keep].to_csv(a.detections, index=False)
        print(f"\nWrote {a.out} and {a.detections}")

    if a.save_model:
        if not fitted:
            sys.exit("No radiator had enough baseline data; no model saved.")
        import joblib
        import sklearn
        bundle = {
            "created": pd.Timestamp.now(tz=LOCAL_TZ).isoformat(),
            "baseline_end": str(baseline_end),
            "sklearn_version": sklearn.__version__,
            "settings": {
                "HOT_MARGIN_C": HOT_MARGIN_C,
                "MAX_SLOPE_C_PER_MIN": MAX_SLOPE_C_PER_MIN,
                "PERSISTENCE": PERSISTENCE,
                "THRESHOLD_QUANTILE": THRESHOLD_QUANTILE,
                "RULE_FRACTION": RULE_FRACTION,
                "Z_THRESHOLD": Z_THRESHOLD,
            },
            "radiators": fitted,
        }
        joblib.dump(bundle, a.save_model)
        print(f"Saved fitted detectors for {len(fitted)} radiator(s) to {a.save_model}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
