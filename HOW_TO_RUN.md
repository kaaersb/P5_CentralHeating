# How to run everything on a MacBook with PyCharm

There are two pipelines:

| Pipeline | Script | Data | Time |
|---|---|---|---|
| Radiator | `run_radiator_analysis.py` | `data/readings.csv` (included) | ~5–10 min |
| Building (Zenodo) | `run_building_analysis.py` | 25 raw Zenodo files, ~19 GB (not included) | from about an hour to several hours |

Start with the radiator pipeline. It is quick, and it tests that your setup works.

---

## 1. Open the project

1. Unzip `radiator-fault-detection.zip` somewhere sensible, e.g. `~/Projects/`.
2. In PyCharm: **File → Open…**, choose the `radiator-fault-detection` folder, then **Open**.
   If asked, choose **Trust Project**.

## 2. Create a Python environment

PyTorch needs Python **3.10–3.12**. 3.12 is recommended.

1. **PyCharm → Settings** (⌘ ,) → **Project: radiator-fault-detection → Python Interpreter**.
2. **Add Interpreter → Add Local Interpreter… → Virtualenv Environment → New**.
3. Base interpreter: Python 3.12. If it is not in the list, install it from
   python.org or with `brew install python@3.12` first.
4. Location: leave the default (`.venv` inside the project). Click **OK**.

## 3. Install the packages

Open the PyCharm terminal (**View → Tool Windows → Terminal**, or ⌥ F12). It
should show `(.venv)` at the start of the line. Then run:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This includes PyTorch. On an Apple-silicon Mac it installs directly with pip.
To check that it worked:

```bash
python -c "import torch, sklearn, pandas; print('ok', torch.__version__)"
```

## 4. Put the Zenodo data in place (building pipeline only)

The building pipeline needs the 25 raw files `1.csv` … `25.csv`.

- If you have them in your old `P5_CentralHeating` checkout, check that they are
  real files and not Git LFS pointers. Each should be several hundred MB, not
  ~130 bytes. If they are pointers, run this in that checkout first:
  ```bash
  git lfs install
  git lfs pull
  ```
- Copy the 25 files into:
  ```
  building_analysis/Data/Raw_Data/
  ```

You also need about **45 GB free disk space**: the raw files plus the processed
files the pipeline writes. 16 GB of RAM is recommended for the first step.

## 5. Check the fault log

Open `data/fault_log.csv`. It has the three episodes up to 12 December.
`data/readings.csv` now runs to **13 December 19:53**. **If you staged anything
on 13 December, add a line for it before running**, in the same format:

```
apt1_living_room,2026-12-13 14:00,2026-12-13 15:00,radiator_covered
```

## 6. Run the radiator pipeline

In the Project panel, right-click **`run_radiator_analysis.py` → Run 'run_radiator_analysis'**.

It runs:
1. The Isolation Forest, robust z-score and threshold rule.
2. The LSTM autoencoder (60 epochs, a few minutes).
3. The simulator, as a sanity check.

At the end it prints a summary, and everything ends up in `results/radiator/`.

## 7. Run the building pipeline

This is long, and the Mac must not sleep while it runs. The simplest way is to
start it from the PyCharm terminal with `caffeinate`:

```bash
caffeinate -i python run_building_analysis.py
```

Alternatively, right-click **`run_building_analysis.py` → Run**, and keep the
lid open and the charger connected.

The steps, in order:

| Step | What it does |
|---|---|
| `cleanup` | Reads the 25 raw files, fetches DMI outdoor temperature, writes the processed data set |
| `iforest` | Trains the building-level Isolation Forest |
| `analyze` | Ranks meters by their share of anomalous hours, makes the plot |
| `reduce` | Shrinks each raw file to an hourly table for the labelling |
| `label` | Applies the six pseudo-labelling rules to every meter-day |
| `supervised` | Trains the fault classifier with grouped cross-validation |
| `validate` | Applies the classifier to the radiator data |

**If it stops halfway**, it tells you which step failed. Fix the problem, then
continue from that step rather than starting over:

```bash
caffeinate -i python run_building_analysis.py --from label
```

In the Run button instead: **Run → Edit Configurations… → run_building_analysis →
Parameters:** `--from label`.

If the `cleanup` step dies without an error message, or with `Killed: 9`, the
Mac ran out of memory. Close everything else and try again. If it still fails,
send me the last lines of `results/building/run_log.txt`.

## 8. Send the results

When both have run:

1. In Finder, right-click the `results` folder → **Compress "results"**.
2. Upload `results.zip` in the chat.

Both run scripts write a `run_log.txt` with all output, so the zip contains
the full log even if something failed.

---

## Changes from the original code

Two changes were made while merging the repositories. Both are in the report
text already:

- `radiator_analysis/lstm_autoencoder.py`: `SEQ_STRIDE = 1` (was 5). The LSTM's
  persistence of 10 sequences now means five minutes, as for the other three
  detectors, instead of 22.5 minutes.
- `building_analysis/Data_processing/Data_Cleanup.py`: DMI station `06030`
  (Flyvestation Aalborg, was `06060`). It now matches
  `Validate_On_Radiator_Data.py`. Because of this, the building results will
  differ slightly from earlier runs.
