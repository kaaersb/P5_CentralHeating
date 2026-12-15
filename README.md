# Radiator-level fault detection for district heating

CCT5 Group 4, Aalborg University. IoT-based Systems and Architectures, autumn 2026.

Low-cost sensors on the supply and return pipes of a radiator publish over
MQTT/TLS to a Mosquitto broker on a VM on the university's Strato cloud. A
bridge service stores the readings in Supabase. The readings are analysed
with four anomaly detectors, and a fault classifier is trained on public
smart heat meter data.

**To run the analysis, see [HOW_TO_RUN.md](HOW_TO_RUN.md).**

## Layout

```
firmware/RadiatorArduino/   Arduino UNO R4 WiFi sketch for the sensor node
infrastructure/             broker setup, certificates, MQTT-to-Supabase bridge, schema
dashboard/                  monitoring page and detections.js (live detector status)
docs/                       VM setup steps, experiment protocol

data/
  readings.csv                  radiator readings, local time, 28 Nov - 13 Dec
  radiator_validation_input.csv the same readings in the format the classifier validation reads
  fault_log.csv                 annotated episodes

radiator_analysis/          radiator data (Chapter 6.8 - 6.10)
  evaluate_windows.py           features, steady-hot gate, Isolation Forest, z-score, threshold rule
  lstm_autoencoder.py           LSTM autoencoder
  simulate_radiator.py          thermal simulator for sanity checks
  export_from_supabase.py       export fresh readings from the database
  score_live.py                 live scoring every minute on the VM (docs/LIVE_SCORING_SETUP.md)

building_analysis/          Zenodo smart heat meter data (Chapter 6.7, 6.11)
  Data_processing/Data_Cleanup.py   raw files + DMI outdoor temperature
  Model_Training.py                 building-level Isolation Forest
  Analyze_Anomalies.py              meter ranking and plot
  Pseudo_Labeling/reduce_raw.py     raw files -> hourly tables
  Pseudo_Labeling.py                six rules -> a label per meter-day
  Pseudo_Labeling/heat_features.py  temperature-only daily features
  Supervised_Training.py            fault classifier, grouped cross-validation
  Validate_On_Radiator_Data.py      classifier applied to the radiator data

run_radiator_analysis.py    runs the radiator pipeline
run_building_analysis.py    runs the building pipeline
results/                    all outputs end up here
```

## Data sources

- Radiator readings: collected by the project's own sensor node, exported from Supabase.
- Smart heat meter data: Schaffer, Tvedebrink and Marszal-Pomianowska, *Three years
  of hourly data from 3021 smart heat meters installed in Danish residential
  buildings*, Scientific Data 9 (2022). https://doi.org/10.5281/zenodo.6563114
- Outdoor temperature: DMI Meteorological Observation API, station 06030.

## Development note

Parts of this codebase were written with assistance from an AI assistant.
