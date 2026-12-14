#!/usr/bin/env python3
"""
Run the building-level pipeline on the Zenodo smart heat meter data:
cleaning, Isolation Forest, pseudo-labelling, the supervised fault
classifier, and its validation on the radiator data.

This is the slow one. The raw data is about 19 GB, and the first steps take
a long time (tens of minutes to a few hours, depending on the machine).
Steps can be run from a given point, so a crash halfway does not mean
starting over:

    python run_building_analysis.py                  # everything
    python run_building_analysis.py --from label     # from step "label" on
    python run_building_analysis.py --only validate  # one step

In PyCharm: right-click this file -> Run, or set the arguments in
Run -> Edit Configurations -> Parameters (see HOW_TO_RUN.md).

Outputs are copied to results/building/ when the run ends.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(ROOT, "building_analysis")
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "results", "building")
LOG = os.path.join(OUT, "run_log.txt")

RAW_DIR = os.path.join(B, "Data", "Raw_Data")

# (name, description, script relative to building_analysis/, arguments)
STEPS = [
    ("cleanup",    "Clean the raw meter files and add DMI outdoor temperature",
     "Data_processing/Data_Cleanup.py", []),
    ("iforest",    "Train the building-level Isolation Forest",
     "Model_Training.py", []),
    ("analyze",    "Rank meters by share of anomalous hours, plot",
     "Analyze_Anomalies.py", []),
    ("reduce",     "Reduce each raw file to an hourly table (for the labelling)",
     "Pseudo_Labeling/reduce_raw.py", []),
    ("label",      "Apply the six pseudo-labelling rules to every meter-day",
     "Pseudo_Labeling.py", []),
    ("supervised", "Train the fault classifier, grouped cross-validation",
     "Supervised_Training.py", []),
    ("validate",   "Apply the classifier to the radiator data (fetches DMI)",
     "Validate_On_Radiator_Data.py",
     ["--sensors", os.path.join(DATA, "radiator_validation_input.csv"),
      "--faults", os.path.join(DATA, "fault_log.csv")]),
]
NAMES = [s[0] for s in STEPS]


def check_raw_data(needed: bool) -> bool:
    if not needed:
        return True
    files = sorted(glob.glob(os.path.join(RAW_DIR, "*.csv")))
    if not files:
        print(f"\nNo raw data in {RAW_DIR}\n"
              "Copy the Zenodo files 1.csv ... 25.csv there first (HOW_TO_RUN.md, step 4).")
        return False
    pointers = [f for f in files if os.path.getsize(f) < 1000]
    if pointers:
        print(f"\n{len(pointers)} file(s) in {RAW_DIR} are Git LFS pointers, not data,\n"
              f"e.g. {os.path.basename(pointers[0])}. Copy the real files (HOW_TO_RUN.md, step 4).")
        return False
    print(f"Raw data: {len(files)} files found.")
    return True


def run(name: str, desc: str, script: str, args: list[str]) -> bool:
    header = f"\n{'=' * 70}\n[{name}] {desc}\n{'=' * 70}\n"
    print(header, flush=True)
    with open(LOG, "a", encoding="utf-8") as log:
        log.write(header)
        start = datetime.now()
        # -u: unbuffered, so progress bars show up as they happen
        proc = subprocess.Popen([sys.executable, "-u", os.path.join(B, script), *args],
                                cwd=B, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True)
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        proc.wait()
        ok = proc.returncode == 0
        mins = (datetime.now() - start).total_seconds() / 60
        log.write(f"\n-> {'OK' if ok else f'FAILED (exit code {proc.returncode})'} "
                  f"after {mins:.1f} min\n")
    print(f"\n-> {'OK' if ok else 'FAILED'} after {mins:.1f} min", flush=True)
    return ok


def collect_outputs() -> None:
    src = os.path.join(B, "Outputs")
    for f in glob.glob(os.path.join(src, "*")):
        shutil.copy2(f, OUT)
    print(f"\nOutputs copied to {OUT}")


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--from", dest="start", choices=NAMES, help="start at this step")
    g.add_argument("--only", choices=NAMES, help="run only this step")
    a = ap.parse_args()

    if a.only:
        todo = [s for s in STEPS if s[0] == a.only]
    else:
        i = NAMES.index(a.start) if a.start else 0
        todo = STEPS[i:]

    os.makedirs(OUT, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as log:
        log.write(f"\n\nBuilding analysis run started {datetime.now():%Y-%m-%d %H:%M:%S}, "
                  f"steps: {', '.join(s[0] for s in todo)}\n")

    if not check_raw_data(any(s[0] in ("cleanup", "reduce") for s in todo)):
        return 1

    for name, desc, script, args in todo:
        if not run(name, desc, script, args):
            collect_outputs()
            print(f"\nStopped at step '{name}'. Fix the error above, then continue with:\n"
                  f"    python run_building_analysis.py --from {name}")
            return 1

    collect_outputs()
    print("\nAll steps finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
