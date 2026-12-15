# HeatMonitor

Smart radiator monitoring system developed as part of our
5th semester project at Aalborg University.

## 1. Project overview

HeatMonitor is a web-based application designed to monitor
radiator performance, visualize temperature measurements,
display potential heating anomalies and allow users to
report problems.

The application runs in one of two modes:

- **Live mode**, when `SUPABASE_URL` and `SUPABASE_KEY` are set: the
  measurements come from the sensor node through the Supabase database, and
  the heating analysis shows the live detectors (threshold rule, robust
  z-score and Isolation Forest) that `radiator_analysis/score_live.py`
  writes every minute. Outdoor temperature comes from DMI. Deployment on the
  VM and adding the page to a phone's home screen are described in
  `docs/LIVE_WEBSITE_SETUP.md`.
- **Demo mode** otherwise, using historical example data.

## 2. Features

- Responsive dashboard for desktop and mobile devices
- Selection between multiple radiators
- Supply temperature monitoring
- Return temperature monitoring
- Radiator cooling (Delta T)
- Historical temperature visualization
- Time periods of 1 hour, 24 hours and 7 days
- Automatic updates every 30 seconds
- Simulated heating anomaly detection
- User fault reporting
- Persistent SQLite database
- Dynamic system status
- Support for external CSV measurements

Room and outdoor temperatures are currently unavailable
and are displayed as N/A.

## 3. Technologies

- HTML
- CSS
- JavaScript
- Chart.js
- Python
- Flask
- SQLite
- CSV

## 4. Project structure

```text
Website/
├── app.py
├── data_source.py
├── index.html
├── style.css
├── script.js
├── example_radiator_data.csv
├── test_sensor_data.csv
├── requirements.txt
├── .gitignore
└── README.md
```

### File responsibilities

| File | Responsibility |
|---|---|
| app.py | Flask backend and REST API |
| data_source.py | Loading and validating temperature data |
| index.html | Website structure |
| style.css | Styling and responsive design |
| script.js | Frontend functionality and API communication |
| example_radiator_data.csv | Historical demo measurements |
| test_sensor_data.csv | Simulated sensor measurements |
| requirements.txt | Python dependencies |
| .gitignore | Files excluded from Git |
| README.md | Project documentation |

The SQLite database is created automatically when the
fault reporting API is accessed.

## 5. Installation

Python must be installed before running the application.

Open the Website folder in Visual Studio Code and
open a terminal.

### Windows (PowerShell)

Create a virtual environment:

```powershell
py -m venv .venv
```

Install the required dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start the Flask server:

```powershell
.\.venv\Scripts\python.exe app.py
```

### macOS and Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

Open the following address in a browser:

http://127.0.0.1:5000/

The application does not require the VS Code
Live Server extension.

An internet connection is currently required to load
the Chart.js library from its CDN.

## 6. System architecture

```text
CSV data
    |
    v
data_source.py
    |
    v
Flask backend (app.py)
    |
    | HTTP / JSON
    v
JavaScript frontend
    |
    v
HeatMonitor dashboard
```

The frontend requests measurements and analysis results
from the Flask backend using REST API endpoints.

## 7. API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /api/status | Backend status and configured data source |
| GET | /api/latest | Latest radiator measurement |
| GET | /api/history | Historical temperature measurements |
| GET | /api/analysis | Heating analysis results |
| GET | /api/reports | Retrieve saved fault reports |
| POST | /api/reports | Save a new fault report |

Example requests:

```text
/api/latest?radiator_id=rad_living

/api/history?radiator_id=rad_living&hours=24

/api/analysis?radiator_id=rad_bedroom
```

Supported historical periods are 1, 24 and 168 hours.

Historical periods are calculated relative to the latest
available measurement rather than the current time.

## 8. Data format

The application expects temperature measurements in
the following CSV format:

```csv
timestamp,radiator_id,T_supply,T_return
2026-12-14 17:00:00,rad_living,48.0,30.0
2026-12-14 17:00:30,rad_living,49.0,31.0
2026-12-14 17:00:00,rad_bedroom,42.0,29.0
```

### Required columns

- timestamp: Measurement date and time
- radiator_id: Unique radiator identifier
- T_supply: Supply temperature in degrees Celsius
- T_return: Return temperature in degrees Celsius

Timestamps must use a consistent ISO-compatible format
and time zone convention.

Radiator cooling is calculated by the backend:

Delta T = T_supply - T_return

### Current radiator identifiers

- rad_living: Living Room
- rad_bedroom: Bedroom

Additional radiators must also be registered in the
frontend room selector.

## 9. Testing external sensor data

The application supports an external CSV file through
the HEATMONITOR_DATA_FILE environment variable.

This makes it possible to test incoming measurements
without connecting physical sensors.

Stop the Flask server with Ctrl+C.

In Windows PowerShell, run:

```powershell
$env:HEATMONITOR_DATA_FILE = ".\test_sensor_data.csv"
```

Start the Flask server again:

```powershell
.\.venv\Scripts\python.exe app.py
```

The dashboard should now display External data
in the system status card.

New measurements can be appended to the CSV file.
The application will read the updated measurements
during its automatic refresh.

To return to demo mode, stop Flask and run:

```powershell
Remove-Item Env:HEATMONITOR_DATA_FILE
```

Start Flask again.

External data mode does not confirm that physical
sensors are connected.

## 10. Future Arduino integration

The main integration point for physical sensor data
is data_source.py.

The future sensor system should provide measurements
containing:

- Timestamp
- Radiator identifier
- Supply temperature
- Return temperature

One possible integration is to export Arduino
measurements continuously to an external CSV file.

Alternatively, load_readings() can be adapted to
retrieve measurements from a database, sensor API
or another data source.

The existing frontend API structure should be
preserved to minimize changes to the website.

## 11. Future machine learning integration

The machine learning integration point is the
radiator_analysis() function in app.py.

Currently, the function returns simulated predictions.

The simulated predictions should eventually be
replaced with actual results from the trained
machine learning model.

The model must receive the preprocessed features
required by the existing training pipeline.

### Supported classification categories

- normal
- fejlinstallation
- radiator_slukket
- blokeret_radiator
- radiator_helt_aaben
- aabent_vindue

The FAULT_CATEGORIES dictionary translates model
predictions into user-friendly descriptions.

The analysis API is prepared to provide:

- Radiator identifier
- Prediction
- Anomaly status
- Description
- Model connection status
- Confidence, if available
- Analysis date, if available

The website should only indicate that the model
is connected when actual model results are available.

## 12. Fault reporting

Users can report problems directly through the
HeatMonitor website.

Reports contain:

- Radiator identifier
- Timestamp
- Fault type
- Optional description

Reports are stored locally in:

fault_reports.db

The database is automatically created when needed.
Reports remain saved after restarting the application.

These reports may later be used as feedback for
evaluating heating anomalies.

## 13. Current implementation status

### Implemented

- [x] Responsive website
- [x] Flask backend
- [x] Temperature monitoring
- [x] Historical temperature visualization
- [x] Automatic updates
- [x] Fault reporting
- [x] Persistent database
- [x] Simulated machine learning results
- [x] External CSV data support
- [x] Installation documentation

### Future work

- [ ] Physical Arduino sensor integration
- [ ] Real-time sensor data collection
- [ ] Trained machine learning model integration
- [ ] Room temperature integration
- [ ] Outdoor temperature integration
- [ ] Testing with physical radiators
- [ ] Authentication and access control
- [ ] Production deployment

## 14. Development and security

The application is currently intended as a local
development prototype.

The Flask development server is not intended for
production deployment.

There is currently no user authentication or
access control.

The server listens locally by default. It should
not be exposed publicly without appropriate
security measures.

## 15. Academic project

Developed as part of a 5th semester project at
Aalborg University.

The purpose of HeatMonitor is to provide an interface
between radiator measurements, heating anomaly
detection and user interaction.
