#!/usr/bin/env python3
"""
Run the radiator-level analysis: the three window detectors, the LSTM
autoencoder, and the simulator sanity check.

Takes a few minutes. Everything is written to results/radiator/.

In PyCharm: right-click this file -> Run 'run_radiator_analysis'.
"""
import os
import subprocess
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(ROOT, "radiator_analysis")
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "results", "radiator")
SIM_OUT = os.path.join(OUT, "simulation")

READINGS = os.path.join(DATA, "readings.csv")
FAULTS = os.path.join(DATA, "fault_log.csv")

# Everything before this moment, minus the annotated episodes, is treated as
# fault-free. It is the start of the last staged episode.
BASELINE_END = "2026-12-12 22:02"

LOG = os.path.join(OUT, "run_log.txt")


def run(title: str, args: list[str], cwd: str) -> bool:
    os.makedirs(cwd, exist_ok=True)
    header = f"\n{'=' * 70}\n{title}\n{'=' * 70}\n"
    print(header, flush=True)
    with open(LOG, "a", encoding="utf-8") as log:
        log.write(header)
        proc = subprocess.Popen([sys.executable, *args], cwd=cwd,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True)
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        proc.wait()
        ok = proc.returncode == 0
        log.write(f"\n-> {'OK' if ok else f'FAILED (exit code {proc.returncode})'}\n")
    print(f"\n-> {'OK' if ok else 'FAILED'}", flush=True)
    return ok


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    with open(LOG, "w", encoding="utf-8") as log:
        log.write(f"Radiator analysis run started {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        log.write(f"Python {sys.version.split()[0]}\n")

    results = {}

    results["1. Window detectors"] = run(
        "1/3  Isolation Forest, robust z-score and threshold rule",
        [os.path.join(SCRIPTS, "evaluate_windows.py"),
         "--csv", READINGS, "--faults", FAULTS, "--baseline-end", BASELINE_END],
        cwd=OUT)

    results["1b. Window detectors, daily split"] = run(
        "1b   Same detectors with the daily split (sensitivity check)",
        [os.path.join(SCRIPTS, "evaluate_windows.py"),
         "--csv", READINGS, "--faults", FAULTS, "--baseline-end", BASELINE_END,
         "--split", "daily"],
        cwd=os.path.join(OUT, "daily_split"))

    try:
        import torch  # noqa: F401
        results["2. LSTM autoencoder"] = run(
            "2/3  LSTM autoencoder (trains for 60 epochs, a few minutes on a laptop)",
            [os.path.join(SCRIPTS, "lstm_autoencoder.py"),
             "--csv", READINGS, "--faults", FAULTS, "--baseline-end", BASELINE_END],
            cwd=OUT)
    except ImportError:
        print("\n2/3  SKIPPED: PyTorch is not installed. See HOW_TO_RUN.md, step 3.")
        results["2. LSTM autoencoder"] = False

    ok_sim = run("3/3a Simulator: generate synthetic readings",
                 [os.path.join(SCRIPTS, "simulate_radiator.py")], cwd=SIM_OUT)
    if ok_sim:
        ok_sim = run("3/3b Simulator: run the window detectors on them",
                     [os.path.join(SCRIPTS, "evaluate_windows.py"),
                      "--csv", "sim_readings.csv", "--faults", "sim_faults.csv",
                      "--baseline-end", "2026-11-14 00:00"],
                     cwd=SIM_OUT)
    results["3. Simulator sanity check"] = ok_sim

    print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    for name, ok in results.items():
        print(f"  {name:32s} {'OK' if ok else 'FAILED / SKIPPED'}")
    print(f"\nResults are in: {OUT}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
