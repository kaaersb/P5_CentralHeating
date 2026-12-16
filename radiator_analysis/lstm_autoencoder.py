#!/usr/bin/env python3
"""
LSTM autoencoder for radiator fault detection, as the deep-learning
comparison against the Isolation Forest and the threshold rule.

WHY AN AUTOENCODER
The data has no labels, so a classifier cannot be trained. An autoencoder
is trained only to reproduce its own input, which needs no labels at all.
Trained on fault-free windows it learns to reconstruct normal behaviour
well; a window that does not look like anything in the training set is
reconstructed badly, and that reconstruction error is the anomaly score.

WHY LSTM RATHER THAN A PLAIN AUTOENCODER
A covered radiator is not identifiable from any single instant: the
instantaneous cooling during a fault is a value that also occurs during a
normal warm-up. What distinguishes them is the sequence -- how the cooling
got to that value and what the supply was doing meanwhile. An LSTM reads
the window as an ordered sequence, so it can represent that.

REQUIREMENTS
    pip install torch

    This script was written without torch available, so RUN IT ONCE
    EARLY with --epochs 2 to confirm it trains, before you depend on it.

USAGE
    # from a CSV exported with export_from_supabase.py conventions
    python3 lstm_autoencoder.py --csv readings.csv \
        --baseline-end "2026-12-11 18:00" --faults fault_log.csv

    # quick smoke test
    python3 lstm_autoencoder.py --csv readings.csv \
        --baseline-end "2026-12-11 18:00" --epochs 2
"""
import argparse
import sys

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

# Length of each sequence, in samples. At 30 s sampling, 40 samples is
# 20 minutes -- long enough to contain the shape of a developing fault,
# short enough that a 45-minute episode supplies several whole sequences.
SEQ_LEN = 40
SEQ_STRIDE = 1          # a new sequence at every reading, so PERSISTENCE = 10
                        # sequences is 5 minutes, as for the other detectors

CHANNELS = ["supply_c", "return_c", "delta_t"]

HIDDEN = 16             # LSTM hidden units; small, because the training set
                        # is a few thousand sequences at most
EPOCHS = 60
BATCH = 64
LR = 1e-3
SEED = 42

# Same split and alerting conventions as evaluate_windows.py, so the
# three methods are compared on identical terms.
FIT_FRACTION = 0.50
THRESHOLD_FRACTION = 0.25
THRESHOLD_QUANTILE = 0.99
PERSISTENCE = 10

HOT_MARGIN_C = 10.0
MAX_SLOPE_C_PER_MIN = 0.5


# ---------------------------------------------------------------------
# Data preparation (independent of torch, and tested)
# ---------------------------------------------------------------------

def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Add the derived columns and the steady-hot gate."""
    out = df.copy()
    out["time"] = pd.to_datetime(out["time"])
    out = out.sort_values("time").reset_index(drop=True)

    out["delta_t"] = out["supply_c"] - out["return_c"]
    s = out.set_index("time")
    out["supply_5m"] = s["supply_c"].rolling("5min", min_periods=3).mean().to_numpy()
    out["supply_slope"] = s["supply_c"].diff(10).to_numpy() / 5.0

    room = out["room_c"].fillna(20.0) if "room_c" in out else pd.Series(20.0, index=out.index)
    out["steady_hot"] = ((out["supply_5m"] - room) > HOT_MARGIN_C) \
        & (out["supply_slope"].abs() < MAX_SLOPE_C_PER_MIN)

    return out


def make_sequences(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Cut the readings into fixed-length sequences.

    A sequence is kept only if every sample in it passes the steady-hot
    gate and the samples are contiguous in time. A sequence spanning a gap
    in the data would teach the model a jump that never happened.
    """
    t = df["time"].to_numpy()
    vals = df[CHANNELS].to_numpy(dtype=np.float32)
    ok = df["steady_hot"].to_numpy()

    # contiguous means consecutive samples no more than 90 s apart
    step = np.diff(t).astype("timedelta64[s]").astype(float)
    contiguous = np.r_[True, step <= 90.0]

    seqs, ends = [], []
    for i in range(0, len(df) - SEQ_LEN + 1, SEQ_STRIDE):
        sl = slice(i, i + SEQ_LEN)
        if not ok[sl].all():
            continue
        if not contiguous[i + 1:i + SEQ_LEN].all():
            continue
        if not np.isfinite(vals[sl]).all():
            continue
        seqs.append(vals[sl])
        ends.append(t[i + SEQ_LEN - 1])   # a sequence is dated by its last sample

    if not seqs:
        return np.empty((0, SEQ_LEN, len(CHANNELS)), np.float32), np.array([], "datetime64[ns]")
    return np.stack(seqs), np.array(ends)


def normalise(train: np.ndarray, *others: np.ndarray):
    """
    Standardise each channel using the TRAINING sequences only.

    Statistics taken over the whole dataset would leak information about
    the test period into the model, which is the same mistake as tuning a
    threshold on the data it is evaluated against.
    """
    mu = train.reshape(-1, train.shape[-1]).mean(0)
    sd = train.reshape(-1, train.shape[-1]).std(0)
    sd[sd < 1e-6] = 1.0
    return [(a - mu) / sd for a in (train, *others)], (mu, sd)


# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------

def build_and_train(fit: np.ndarray, epochs: int, verbose: bool = True):
    """Train an LSTM encoder-decoder to reconstruct its input."""
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        sys.exit("PyTorch is required for this script:  pip install torch")

    torch.manual_seed(SEED)

    n_ch = fit.shape[-1]

    class Autoencoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.LSTM(n_ch, HIDDEN, batch_first=True)
            self.decoder = nn.LSTM(HIDDEN, HIDDEN, batch_first=True)
            self.head = nn.Linear(HIDDEN, n_ch)

        def forward(self, x):
            # The encoder compresses the whole sequence into its final
            # hidden state. That state is repeated at every timestep for
            # the decoder, so the only route from input to output is
            # through the bottleneck -- the model cannot simply copy.
            _, (h, _) = self.encoder(x)
            z = h[-1].unsqueeze(1).repeat(1, x.shape[1], 1)
            y, _ = self.decoder(z)
            return self.head(y)

    model = Autoencoder()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    X = torch.from_numpy(fit)
    n = len(X)

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, BATCH):
            xb = X[perm[i:i + BATCH]]
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(f"  epoch {ep + 1:3d}/{epochs}  train MSE {total / n:.5f}",
                  file=sys.stderr)

    return model


def reconstruction_error(model, X: np.ndarray) -> np.ndarray:
    """Mean squared error per sequence: the anomaly score."""
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            xb = torch.from_numpy(X[i:i + 256])
            err = ((model(xb) - xb) ** 2).mean(dim=(1, 2))
            out.append(err.numpy())
    return np.concatenate(out) if out else np.array([])


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------

def persistent(flags: np.ndarray, k: int) -> np.ndarray:
    """True where a flag belongs to a run of at least k consecutive flags."""
    if len(flags) == 0:
        return flags
    out = np.zeros_like(flags, bool)
    start = None
    for i, v in enumerate(flags):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= k:
                out[start:i] = True
            start = None
    if start is not None and len(flags) - start >= k:
        out[start:] = True
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True,
                    help="columns: time, supply_c, return_c[, room_c]")
    ap.add_argument("--baseline-end", required=True)
    ap.add_argument("--faults")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--out", default="lstm_results.txt")
    a = ap.parse_args()

    df = prepare(pd.read_csv(a.csv))
    baseline_end = pd.Timestamp(a.baseline_end)

    log = pd.DataFrame(columns=["radiator_id", "start", "end", "fault_type"])
    if a.faults:
        log = pd.read_csv(a.faults, parse_dates=["start", "end"])

    X, ends = make_sequences(df)
    if len(X) == 0:
        sys.exit("No usable sequences. Either the radiator was never running "
                 "steadily, or both sensors are not reporting.")

    lines = [f"LSTM AUTOENCODER",
             f"sequences:     {len(X)} of {SEQ_LEN} samples "
             f"({SEQ_LEN * 30 / 60:.0f} min each)",
             f"channels:      {', '.join(CHANNELS)}",
             f"baseline ends: {baseline_end}"]

    # A sequence counts as baseline only if it ends before the cut-off and
    # overlaps no annotated episode.
    in_ep = np.zeros(len(ends), bool)
    for _, f in log.iterrows():
        starts = ends - np.timedelta64(SEQ_LEN * 30, "s")
        in_ep |= (starts < np.datetime64(f["end"])) & (ends > np.datetime64(f["start"]))

    is_base = (ends < np.datetime64(baseline_end)) & ~in_ep
    base_idx = np.where(is_base)[0]

    if len(base_idx) < 200:
        lines.append(f"\nNOT READY: only {len(base_idx)} fault-free sequences. "
                     f"An autoencoder needs a few hundred at least.")
        print("\n".join(lines))
        return 1

    nb = len(base_idx)
    i1, i2 = int(nb * FIT_FRACTION), int(nb * (FIT_FRACTION + THRESHOLD_FRACTION))
    fit_i, thr_i, hold_i = base_idx[:i1], base_idx[i1:i2], base_idx[i2:]

    lines.append(f"  fit:       {len(fit_i):5d} sequences")
    lines.append(f"  threshold: {len(thr_i):5d}")
    lines.append(f"  holdout:   {len(hold_i):5d}")

    (Xn, ), (mu, sd) = normalise(X[fit_i], )
    Xall = (X - mu) / sd

    print("Training...", file=sys.stderr)
    model = build_and_train(Xn, a.epochs)

    err = reconstruction_error(model, Xall)
    cut = float(np.quantile(err[thr_i], THRESHOLD_QUANTILE))
    lines.append(f"\nreconstruction error: fit median {np.median(err[fit_i]):.5f}, "
                 f"threshold q{THRESHOLD_QUANTILE:.2f} = {cut:.5f}")

    flags = persistent(err > cut, PERSISTENCE)

    def alerts_in(idx):
        """Alerts and flowing hours over the sequences in idx (gaps not counted)."""
        times = pd.Series(ends[idx])
        if times.empty:
            return 0, 0.0
        gaps = times.diff().dt.total_seconds().fillna(0)
        hours = gaps[gaps <= 300].sum() / 3600
        hit = times[flags[idx]]
        n = 0 if hit.empty else int((hit.diff() > pd.Timedelta("10min")).cumsum().nunique())
        return n, hours

    # --- false alarms on the holdout ---
    n_alerts, span_h = alerts_in(hold_i)
    lines.append(f"\n1. FALSE ALARMS on {span_h:.1f} h of reserved fault-free flowing data: "
                 f"{n_alerts} alert(s), {n_alerts / span_h * 24:.2f} per 24 h of flowing operation"
                 if span_h else "\n1. FALSE ALARMS: holdout too short to rate")

    # --- false alarms after the baseline period (frozen model, unseen data) ---
    after_i = np.where((ends >= np.datetime64(baseline_end)) & ~in_ep)[0]
    n_after, h_after = alerts_in(after_i)
    lines.append(f"\n1b. FALSE ALARMS after the baseline period: "
                 + (f"{n_after} alert(s) on {h_after:.1f} h of fault-free flowing data, "
                    f"{n_after / h_after * 24:.2f} per 24 h of flowing operation"
                    if h_after else "no fault-free sequences after the baseline end yet"))

    # --- per-episode detection ---
    lines.append(f"\n2. ANNOTATED EPISODES ({len(log)})")
    if log.empty:
        lines.append("   none logged")
    for _, f in log.iterrows():
        starts = ends - np.timedelta64(SEQ_LEN * 30, "s")
        sel = (starts < np.datetime64(f["end"])) & (ends > np.datetime64(f["start"]))
        dur = (f["end"] - f["start"]).total_seconds() / 60
        lines.append(f"   {f['fault_type']:20s} {f['start']:%m-%d %H:%M} "
                     f"+{dur:.0f} min, {sel.sum()} sequences")
        if sel.sum() == 0:
            lines.append("      NOT ASSESSABLE: no steady flowing sequences "
                         "in this interval")
            continue
        d = flags & sel
        if not d.any():
            lines.append(f"      MISSED  (max error {err[sel].max():.5f} "
                         f"vs threshold {cut:.5f})")
        else:
            first = pd.Timestamp(ends[d][0])
            delay = (first - f["start"]).total_seconds() / 60
            # When a live system would raise the alert: the sequence at which
            # the run of flags first reaches PERSISTENCE (uses no future data).
            raw = err > cut
            count = np.zeros(len(raw), int)
            for i, v in enumerate(raw):
                count[i] = (count[i - 1] + 1 if i and v else int(v))
            raised = raw & (count >= PERSISTENCE) & sel
            alert_txt = (f"alert raised after "
                         f"{(pd.Timestamp(ends[raised][0]) - f['start']).total_seconds() / 60:.1f} min"
                         if raised.any() else "alert raised after the episode ended")
            lines.append(f"      first flagged sequence after {delay:.1f} min, {alert_txt}, "
                         f"{d.sum()}/{sel.sum()} sequences")

    text = "\n".join(lines)
    print(text)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")

    pd.DataFrame({"time": ends, "error": err, "alert": flags,
                  "in_episode": in_ep}).to_csv("lstm_scores.csv", index=False)
    print(f"\nWrote {a.out} and lstm_scores.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
