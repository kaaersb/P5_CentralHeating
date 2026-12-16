#!/usr/bin/env python3
"""
Make the figures for Chapter 7 (Testing) from the analysis results.

Run AFTER update_data.py, run_radiator_analysis.py and run_building_analysis.py:

    python3 make_figures.py

Reads:   data/readings.csv, data/fault_log.csv,
         results/radiator/window_detections.csv, window_evaluation.txt,
         results/radiator/lstm_scores.csv, lstm_results.txt,
         results/building/supervised_cv_report.txt, supervised_feature_importance.csv
Writes:  report_figures/*.pdf  (vector, upload these to Overleaf's figures/ folder)
"""
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RAD = os.path.join(ROOT, "results", "radiator")
BLD = os.path.join(ROOT, "results", "building")
OUT = os.path.join(ROOT, "report_figures")

BASELINE_END = pd.Timestamp("2026-12-12 22:02")   # must match run_radiator_analysis.py
# The end of one ordinary heating cycle that produced false alarms (Figure: cycle end).
CYCLE_START, CYCLE_END = pd.Timestamp("2026-12-14 03:20"), pd.Timestamp("2026-12-14 04:50")
# The stretch of normal cycling used for the nesting figure.
DAY_START, DAY_END = pd.Timestamp("2026-12-14 00:00"), pd.Timestamp("2026-12-14 16:30")

# ---- style: one fixed colour per entity, used in every figure ---------------------------
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DETECTORS = [  # (label, column in window_detections / "lstm", colour)  fixed order
    ("Threshold rule", "rule_detect", "#257de0"),
    ("Robust z-score", "z_detect", "#f47230"),
    ("Isolation Forest", "if_detect", "#00b894"),
    ("LSTM autoencoder", "lstm", "#6a4ce2"),
]
SUPPLY, RETURN, ROOM = "#ec4647", "#257de0", "#9c9c9c"
COOLING = "#191919"
EPISODE_FILL = "#f2a600"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 9,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.4, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
})
W = 6.3   # inches, about \textwidth


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    fig.savefig(p, bbox_inches="tight")
    fig.savefig(p.replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", os.path.relpath(p, ROOT))


# ---- data -------------------------------------------------------------------------------
def load():
    w = pd.read_csv(os.path.join(RAD, "window_detections.csv"), parse_dates=["time"])
    for c in ("if_flag", "if_detect", "z_detect", "rule_flag", "rule_detect", "steady_hot", "in_episode"):
        w[c] = w[c].astype(str).str.lower().eq("true")
    r = pd.read_csv(os.path.join(ROOT, "data", "readings.csv"), parse_dates=["time"])
    l = pd.read_csv(os.path.join(RAD, "lstm_scores.csv"), parse_dates=["time"])
    l["alert"] = l["alert"].astype(str).str.lower().eq("true")
    l["in_episode"] = l["in_episode"].astype(str).str.lower().eq("true")
    f = pd.read_csv(os.path.join(ROOT, "data", "fault_log.csv"), parse_dates=["start", "end"])
    txt = open(os.path.join(RAD, "window_evaluation.txt")).read()
    lim = {
        "median": float(re.search(r"median ([\d.]+) C", txt).group(1)),
        "mad": float(re.search(r"MAD-sigma ([\d.]+) C", txt).group(1)),
        "rule": float(re.search(r"i\.e\. below ([\d.]+) C", txt).group(1)),
        "if_gate": float(re.search(r"lower quartile, ([\d.]+) C", txt).group(1)),
    }
    lim["z"] = lim["median"] - 3 * lim["mad"]
    lt = open(os.path.join(RAD, "lstm_results.txt")).read()
    lim["lstm_thr"] = float(re.search(r"q0\.99 = ([\d.]+)", lt).group(1))
    lim["lstm_med"] = float(re.search(r"fit median ([\d.]+)", lt).group(1))
    return w, r, l, f, lim


def spans(times, mask, gap="90s"):
    """Consecutive True stretches of mask as (start, end) pairs."""
    t = pd.Series(times)[pd.Series(mask).values]
    if t.empty:
        return []
    brk = t.diff() > pd.Timedelta(gap)
    grp = brk.cumsum()
    return [(g.iloc[0], g.iloc[-1] + pd.Timedelta("30s")) for _, g in t.groupby(grp)]


def raised_times(times, flags, n=10):
    """Moments a live system raises the alert: the 10th consecutive flag."""
    f = pd.Series(flags).astype(bool).reset_index(drop=True)
    run = (f != f.shift()).cumsum()
    cnt = f.astype(int).groupby(run).cumsum()
    return list(pd.Series(times).reset_index(drop=True)[f & (cnt == n)])


# ---- figures 1 and 2: one stretch of time, three panels ---------------------------------
def stretch(w, r, l, t0, t1, shade=None, name="", title_note=""):
    rr = r[(r["time"] >= t0) & (r["time"] <= t1)]
    ww = w[(w["time"] >= t0) & (w["time"] <= t1)].reset_index(drop=True)
    ll = l[(l["time"] >= t0) & (l["time"] <= t1)].reset_index(drop=True)

    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(W, 5.2), sharex=True,
                                     gridspec_kw={"height_ratios": [2.2, 1.6, 1.1], "hspace": 0.12})
    for ax in (a1, a2, a3):
        if shade is not None:
            ax.axvspan(shade[0], shade[1], color=EPISODE_FILL, alpha=0.16, lw=0)
    # gated windows as a light band in the cooling panel
    for s, e in spans(ww["time"], ww["steady_hot"]):
        a2.axvspan(s, e, color="#000000", alpha=0.05, lw=0)

    a1.plot(rr["time"], rr["supply_c"], color=SUPPLY, label="Supply")
    a1.plot(rr["time"], rr["return_c"], color=RETURN, label="Return")
    if rr["room_c"].notna().any():
        a1.plot(rr["time"], rr["room_c"], color=ROOM, label="Room")
    a1.set_ylabel("Temperature (°C)")
    a1.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, borderaxespad=0.2)

    a2.plot(ww["time"], ww["delta_t_5m"], color=COOLING, lw=1.4)
    a2.set_ylabel("Cooling ΔT (°C)")

    # alert raster
    rows = []
    for i, (lab, col, c) in enumerate(DETECTORS):
        y = len(DETECTORS) - 1 - i
        if col == "lstm":
            sp = spans(ll["time"], ll["alert"]) if not ll.empty else []
            ups = raised_times(ll["time"], ll["alert"]) if not ll.empty else []
        else:
            sp = spans(ww["time"], ww[col])
            flag = {"rule_detect": "rule_flag", "if_detect": "if_flag"}.get(col)
            base = ww[flag] if flag else ww[col]
            ups = [t for t in raised_times(ww["time"], base & ww["steady_hot"])
                   if any(s <= t <= e for s, e in sp)]
        for s, e in sp:
            a3.barh(y, (e - s), left=s, height=0.55, color=c, lw=0, zorder=3)
        for t in ups:
            a3.plot([t], [y], marker="v", ms=6, color=INK, mec="white", mew=0.6, ls="none", zorder=4)
        rows.append(lab)
    a3.set_yticks(range(len(DETECTORS)))
    a3.set_yticklabels(rows[::-1])
    a3.set_ylim(-0.6, len(DETECTORS) - 0.4)
    a3.grid(axis="y", visible=False)
    a3.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    a3.set_xlim(t0, t1)
    a3.set_xlabel("Time of day" + title_note)
    fig.align_ylabels((a1, a2, a3))
    save(fig, name)


# ---- figure 3: cooling distribution with the detector limits ----------------------------
def distribution(w, lim):
    base = w[w["steady_hot"] & (w["time"] < BASELINE_END) & ~w["in_episode"]].dropna(subset=["delta_t_5m"])
    fit = base.iloc[: len(base) // 2]
    fig, ax = plt.subplots(figsize=(W, 2.7))
    ax.hist(fit["delta_t_5m"], bins=np.arange(0, 26, 0.5), color="#b9c7d8", edgecolor="white", lw=0.6)
    ax.set_xlabel("Cooling ΔT, 5-minute mean (°C)")
    ax.set_ylabel("Windows")
    ax.grid(axis="x", visible=False)
    top = ax.get_ylim()[1]
    marks = [  # value, label, colour, label height (share of the axis), side
        (lim["median"], "Median", INK, 0.97, "right"),
        (lim["if_gate"], "Isolation Forest", "#00b894", 0.97, "left"),
        (lim["z"], "Robust z-score", "#f47230", 0.80, "left"),
        (lim["rule"], "Threshold rule", "#257de0", 0.58, "left"),
    ]
    for x, lab, c, h, side in marks:
        ax.axvline(x, color=c, lw=1.6, ls="--" if lab == "Median" else "-")
        dx = 0.25 if side == "right" else -0.25
        ax.text(x + dx, top * h, f"{lab}  {x:.1f} °C", color=INK, fontsize=7.5,
                ha="left" if side == "right" else "right", va="top",
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
    ax.set_xlim(0, 25)
    save(fig, "fig_cooling_limits.pdf")


# ---- figure 4: nesting of the alerts over a day of normal cycling -----------------------
def nesting(w, l):
    ww = w[(w["time"] >= DAY_START) & (w["time"] <= DAY_END)].reset_index(drop=True)
    ll = l[(l["time"] >= DAY_START) & (l["time"] <= DAY_END)].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(W, 2.2))
    rows = [("Radiator heating\n(gated windows)", None, "#c9c9c9")] + DETECTORS[:3]
    for i, (lab, col, c) in enumerate(rows):
        y = len(rows) - 1 - i
        m = ww["steady_hot"] if col is None else ww[col]
        for s, e in spans(ww["time"], m):
            ax.barh(y, (e - s), left=s, height=0.55, color=c, lw=0)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_xlim(DAY_START, DAY_END)
    ax.set_xlabel("Time of day, one day of normal operation")
    save(fig, "fig_alert_nesting.pdf")


# ---- figure 5: LSTM reconstruction error ------------------------------------------------
def lstm_error(l, lim):
    l = l.sort_values("time").reset_index(drop=True)
    base = l[(l["time"] < BASELINE_END) & ~l["in_episode"]]
    n = len(base)
    fit_end = base.index[n // 2 - 1]
    thr_end = base.index[int(n * 0.75) - 1]
    fig, ax = plt.subplots(figsize=(W, 2.6))
    ax.axvspan(0, fit_end, color="#000000", alpha=0.06, lw=0)
    ax.text(fit_end / 2, 1.02, "fit", transform=ax.get_xaxis_transform(), ha="center", fontsize=7.5, color=INK2)
    ax.text((fit_end + thr_end) / 2, 1.02, "threshold", transform=ax.get_xaxis_transform(),
            ha="center", fontsize=7.5, color=INK2)
    hold_end = base.index[-1]
    ax.text((thr_end + hold_end) / 2, 1.02, "holdout", transform=ax.get_xaxis_transform(),
            ha="center", fontsize=7.5, color=INK2)
    ax.axvline(hold_end, color=INK2, lw=0.6)
    ax.axvline(fit_end, color=INK2, lw=0.6)
    ax.axvline(thr_end, color=INK2, lw=0.6)
    ax.scatter(l.index, l["error"], s=2, color="#6a4ce2", alpha=0.55, lw=0, rasterized=True)
    ep = l[l["in_episode"]]
    ax.scatter(ep.index, ep["error"], s=4, color=EPISODE_FILL, lw=0, rasterized=True, label="Staged episodes")
    ax.axhline(lim["lstm_thr"], color=INK, lw=1.2)
    ax.text(len(l) * 0.995, lim["lstm_thr"] * 1.25, f"threshold {lim['lstm_thr']:.1f}",
            ha="right", fontsize=7.5)
    ax.axhline(lim["lstm_med"], color=INK, lw=1.0, ls="--")
    ax.text(len(l) * 0.995, lim["lstm_med"] * 1.25, f"median on fit portion {lim['lstm_med']:.3f}",
            ha="right", fontsize=7.5)
    ax.set_yscale("log")
    ax.set_xlim(0, len(l))
    ax.set_xlabel("Sequences in time order")
    ax.set_ylabel("Reconstruction error")
    ax.legend(loc="lower left", markerscale=3)
    save(fig, "fig_lstm_error.pdf")


# ---- figure 6: recall per class, classifier vs the ΔT rule ------------------------------
def recall_by_class():
    txt = open(os.path.join(BLD, "supervised_cv_report.txt")).read()
    rows = re.findall(r"^\s+(\w+)\s+rule ([\d.]+)\s+model ([\d.]+)", txt, re.M)
    names = {"fejlinstallation": "Installation fault", "radiator_slukket": "Heating off",
             "blokeret_radiator": "Blocked", "radiator_helt_aaben": "Fully open",
             "aabent_vindue": "Open window"}
    rows = [(names.get(a, a), float(b), float(c)) for a, b, c in rows]
    y = np.arange(len(rows))[::-1]
    h = 0.36
    fig, ax = plt.subplots(figsize=(W, 2.6))
    ax.barh(y + h / 2 + 0.01, [m for _, _, m in rows], height=h, color="#257de0", label="Classifier (temperatures only)")
    ax.barh(y - h / 2 - 0.01, [r for _, r, _ in rows], height=h, color="#a6a6a6", label="Rule: daily ΔT < 10 °C")
    for yi, (_, r, m) in zip(y, rows):
        ax.text(m + 0.01, yi + h / 2, f"{m:.2f}", va="center", fontsize=7.5)
        ax.text(r + 0.01, yi - h / 2, f"{r:.2f}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, _, _ in rows])
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Recall (share of pseudo-labelled days found)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "fig_recall_by_class.pdf")


# ---- figure 7: feature importance -------------------------------------------------------
def importance():
    d = pd.read_csv(os.path.join(BLD, "supervised_feature_importance.csv")).head(10)
    names = {
        "HDD": "Heating degree days", "d_Ts": "Supply temp. vs reference",
        "theta": "Cooling ratio", "Ts_range": "Supply temp. range in the day",
        "d_Tr": "Return temp. vs reference", "dT_peak_2h": "Highest 2-hour ΔT",
        "d_Tr_7d": "Return deviation, 7-day mean", "Tr_peak_2h": "Highest 2-hour return temp.",
        "rel_dT_p10": "ΔT, 10th percentile (relative)", "Tr_max_rise": "Largest hourly return rise",
        "rel_dT_change_1d": "Change in relative ΔT since yesterday", "rel_dT": "Mean ΔT (relative)",
        "rel_dT_std": "Spread of ΔT (relative)", "frac_low_dT": "Hours below half the reference",
        "night_day_dT": "Night minus day ΔT", "d_theta": "Cooling ratio vs reference",
    }
    y = np.arange(len(d))[::-1]
    fig, ax = plt.subplots(figsize=(W, 2.9))
    ax.barh(y, d["importance"], xerr=d["std"], height=0.62, color="#257de0",
            error_kw={"ecolor": INK2, "lw": 0.8})
    for yi, v in zip(y, d["importance"]):
        ax.text(v + 0.006, yi, f"{v:.3f}", va="center", fontsize=7.5)
    ax.set_yticks(y)
    ax.set_yticklabels([names.get(f, f) for f in d["feature"]])
    ax.set_xlabel("Drop in macro F1 when the feature is shuffled")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, d["importance"].max() * 1.18)
    save(fig, "fig_feature_importance.pdf")


def main():
    w, r, l, f, lim = load()
    cov = f[f["fault_type"] == "radiator_covered"].sort_values("start").iloc[-1]
    t0, t1 = cov["start"] - pd.Timedelta("50min"), cov["end"] + pd.Timedelta("40min")
    stretch(w, r, l, t0, t1, shade=(cov["start"], cov["end"]), name="fig_episode_covered.pdf")
    stretch(w, r, l, CYCLE_START, CYCLE_END, name="fig_cycle_end.pdf")
    distribution(w, lim)
    nesting(w, l)
    lstm_error(l, lim)
    recall_by_class()
    importance()


if __name__ == "__main__":
    main()
