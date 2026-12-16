# Radiator-level fault detection for district heating

CCT5 Group 4, Aalborg University. IoT-based Systems and Architectures, autumn 2026.

A low-cost sensor node on the supply and return pipes of one radiator measures
the temperatures every 30 seconds and sends them over MQTT with TLS to a
Mosquitto broker on a virtual machine (VM) on the university's Strato cloud. A
bridge service stores the readings in a Supabase PostgreSQL database. The
readings are analysed with **four unsupervised anomaly detectors**, and a
separate fault classifier is trained on public smart heat meter data and
applied to the radiator data. A small website shows the current readings and
the state of the live detectors on a phone.

The data comes from **one sensor node in one apartment**. The project is a
proof of concept, and the results show how the detectors respond to a few
staged conditions. They do not give detection rates that would hold in other
homes.

**To run the analysis, see [HOW_TO_RUN.md](HOW_TO_RUN.md).**

## System overview

```
sensor node --MQTT/TLS--> broker --> bridge --> Supabase "readings"
(Arduino UNO R4 WiFi)    (VM)       (VM)            |
                                                    +--> score_live.py (every minute, VM)
                                                    |            |
                                                    v            v
                                          HeatMonitor website <-- Supabase "detections"
                                          (Flask, VM, phone)

readings exported to CSV --> radiator_analysis/   (offline evaluation, four detectors)
public Zenodo meter data --> building_analysis/   (fault classifier, validated on the radiator)
```

## The detectors

Four detectors are compared on the same data. All of them only score windows
that pass the *steady-hot gate* (supply more than 10 °C above room temperature
and changing by less than 0.5 °C per minute), and all of them use the same
chronological 50/25/25 split of the fault-free baseline into fit, threshold
and holdout, the same 99th-percentile threshold, and the same persistence rule
of ten consecutive flags (5 minutes).

| Detector | What it does | Script | Runs live |
|---|---|---|---|
| Threshold rule | Flags a window when the smoothed cooling falls below half of the radiator's baseline median | `radiator_analysis/evaluate_windows.py` | yes |
| Robust z-score | The same idea in units of the normal spread, using median and MAD (flags at 3 standard deviations) | `radiator_analysis/evaluate_windows.py` | yes |
| Isolation Forest | Multivariate model on three features (`delta_t_5m`, `delta_t_dev`, `theta`), restricted to windows with low cooling | `radiator_analysis/evaluate_windows.py` | yes |
| LSTM autoencoder | Reads 20-minute sequences (40 readings) of supply, return and cooling, and flags sequences it reconstructs poorly | `radiator_analysis/lstm_autoencoder.py` | no, offline only (needs PyTorch) |

`building_analysis/Model_Training.py` also trains an Isolation Forest, but that
one works on hourly smart heat meter data from many buildings. It is not one of
the four radiator detectors.

## Repository layout

```
firmware/RadiatorArduino/     Arduino sketch for the sensor node (secrets.h.example)
infrastructure/               broker setup, certificates, MQTT-to-Supabase bridge,
                              database schemas, systemd units
website/                      HeatMonitor website (Flask), see website/README.md
docs/                         VM setup, live scoring and website setup, experiment protocol

data/
  readings.csv                  radiator readings, local time, 28 Nov to 13 Dec
  radiator_validation_input.csv the same readings in the format the classifier validation reads
  fault_log.csv                 annotated episodes (see below)
  README.md                     column descriptions and the sensor swap

radiator_analysis/            radiator data
  evaluate_windows.py           features, steady-hot gate, threshold rule, z-score, Isolation Forest
  lstm_autoencoder.py           LSTM autoencoder
  simulate_radiator.py          thermal simulator for sanity checks
  export_from_supabase.py       export fresh readings from the database
  score_live.py                 live scoring of the three window detectors

building_analysis/            Zenodo smart heat meter data
  Data_processing/Data_Cleanup.py   raw files and DMI outdoor temperature
  Model_Training.py                 building-level Isolation Forest
  Analyze_Anomalies.py              meter ranking and plot
  Pseudo_Labeling/reduce_raw.py     raw files to hourly tables
  Pseudo_Labeling.py                pseudo-labelling rules, one label per meter-day
  Pseudo_Labeling/heat_features.py  temperature-only daily features
  Supervised_Training.py            fault classifier, grouped cross-validation
  Validate_On_Radiator_Data.py      classifier applied to the radiator data

run_radiator_analysis.py      runs the radiator pipeline
run_building_analysis.py      runs the building pipeline
results/                      all outputs end up here
```

## Quick start

```bash
pip install -r requirements.txt          # Python 3.10 to 3.12
python run_radiator_analysis.py          # about 5 to 10 minutes, uses data/readings.csv
```

This runs the three window detectors, the LSTM autoencoder and the simulator
check, and writes everything to `results/radiator/`.

The building pipeline needs the 25 raw Zenodo files (about 19 GB, not in the
repository) and takes from one hour to several hours:

```bash
python run_building_analysis.py          # add --from <step> to continue after a failure
```

Details, including what to do if a step fails, are in [HOW_TO_RUN.md](HOW_TO_RUN.md).

## Data

- **Radiator readings.** Collected by the project's own sensor node and
  exported from Supabase. Readings before 8 December were stored with supply
  and return swapped (the 1-Wire library orders probes by ROM address and not
  by wiring), and `readings.csv` is already corrected. The room sensor was fitted
  later, so `room_c` is empty for the first part of the data.
- **Fault log.** Three episodes on the same radiator, logged to the minute:

  | Episode | Type | Note |
  |---|---|---|
  | 8 Dec 14:25 to 15:14 | `radiator_covered` | staged, valve throttled during the episode |
  | 12 Dec 12:20 to 14:25 | `window_open` | accidental, the valve was shut for the first hour |
  | 12 Dec 22:02 to 23:00 | `radiator_covered` | staged, thermostat held at maximum |

  Everything before 12 December 22:02, outside the logged episodes, is treated as
  fault-free baseline.
- **Smart heat meter data.** Schaffer, Tvedebrink and Marszal-Pomianowska,
  *Three years of hourly data from 3021 smart heat meters installed in Danish
  residential buildings*, Scientific Data 9 (2022).
  https://doi.org/10.5281/zenodo.6563114
- **Outdoor temperature.** DMI Meteorological Observation API, station 06030.

## Running the system

The files for the live system are in `firmware/`, `infrastructure/`, `website/`
and `docs/`. Follow them in this order:

1. `docs/VM_SETUP_STEPS.md`: certificates (`02_make_certs.sh`), then the
   broker (`01_setup_mosquitto.sh`), then the bridge, then the node firmware.
2. `docs/LIVE_SCORING_SETUP.md`: the `detections` table and the scorer timer.
3. `docs/LIVE_WEBSITE_SETUP.md`: the website and adding it to a phone's home screen.
4. `docs/EXPERIMENT_PROTOCOL.md`: how a fault episode is staged and logged.

Credentials are never committed. Copy `firmware/RadiatorArduino/secrets.h.example`
to `secrets.h` and fill in your own values. `.gitignore` excludes `secrets.h`,
`.env`, certificates and keys. The database key in the firmware and the website
is the publishable one, and the secret key used by the scorer stays on the VM.

## Known limitations

- One node in one apartment, about two and a half weeks of data, and three
  annotated episodes. False alarm rates describe this installation only.
- The window detectors raise too many false alarms for use by a resident. Most
  of them come from the end of a heating cycle, when the valve closes.
- The LSTM autoencoder is evaluated offline only.
- The broker setup script also defines a second node account (`node_apt2_living`).
  No second node was built, and it only exists for testing the access list.

## License and development note

Licensed under GPL-3.0, see `LICENSE`.

Parts of this codebase were written with assistance from an AI assistant.
