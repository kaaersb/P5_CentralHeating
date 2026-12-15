

from flask import Flask, jsonify, send_from_directory, request, Response
from pathlib import Path
from data_source import load_readings as read_source_measurements, get_data_source
import data_source
from datetime import datetime, timedelta, timezone
import hmac
import os
import sqlite3
import threading
import time
from contextlib import closing

import requests

app = Flask(__name__)


# Location of the fault reports database

REPORTS_FILE = Path(app.root_path) / "fault_reports.db"

# Handle unavailable or invalid measurement data

class DataSourceError(Exception):
    """The configured measurement source could not be read."""


def load_readings():

    try:
        return read_source_measurements()

    except (OSError, ValueError) as error:

        app.logger.warning(
            "Measurement data unavailable: %s", error
        )

        raise DataSourceError() from error


@app.errorhandler(DataSourceError)
def handle_data_source_error(error):

    return jsonify({
        "error": "Measurement data unavailable"
    }), 503

# Optional password. If HEATMONITOR_PASSWORD is set, the browser asks for
# it once (any username). It keeps casual visitors out of a page that is
# reachable from the internet; over plain HTTP it is not encryption.

PASSWORD = os.environ.get("HEATMONITOR_PASSWORD", "")
PUBLIC_PATHS = {"/manifest.json", "/icons/icon-192.png",
                "/icons/icon-512.png", "/icons/apple-touch-icon.png",
                "/apple-touch-icon.png"}


@app.before_request
def require_password():
    if not PASSWORD or request.path in PUBLIC_PATHS:
        return None
    auth = request.authorization
    if auth and hmac.compare_digest(auth.password or "", PASSWORD):
        return None
    return Response("Password required", 401,
                    {"WWW-Authenticate": 'Basic realm="HeatMonitor"'})


def mode():
    return "live" if data_source.live_mode() else "demo"


@app.route("/")
def home():
    return send_from_directory(app.root_path, "index.html")


@app.route("/manifest.json")
def manifest():
    return send_from_directory(app.root_path, "manifest.json",
                               mimetype="application/manifest+json")


@app.route("/icons/<name>")
def icons(name):
    return send_from_directory(Path(app.root_path) / "icons", name)


@app.route("/apple-touch-icon.png")
def apple_touch_icon():
    return send_from_directory(Path(app.root_path) / "icons", "apple-touch-icon.png")


@app.route("/style.css")
def stylesheet():
    return send_from_directory(app.root_path, "style.css")


@app.route("/script.js")
def javascript():
    return send_from_directory(app.root_path, "script.js")



@app.route("/api/status")
def status():

    age = None
    if data_source.live_mode():
        try:
            load_readings()
        except DataSourceError:
            pass
        age = data_source.latest_reading_age_minutes()

    return jsonify({
        "system": "HeatMonitor",
        "backend": "online",
        "mode": mode(),
        # A node silent for more than 5 minutes is reported offline.
        "live_sensors": age is not None and age <= 5,
        "last_reading_age_min": None if age is None else round(age, 1),
        "data_source": get_data_source()
    })


# Radiators that have measurements, so the room selector can hide the rest

@app.route("/api/radiators")
def radiators():

    return jsonify({"radiators": sorted(load_readings().keys())})


# Outdoor temperature from DMI, station 06030 (Flyvestation Aalborg),
# the same station the analysis uses. Cached for 10 minutes.

DMI_URL = "https://opendataapi.dmi.dk/v2/metObs/collections/observation/items"
DMI_STATION = os.environ.get("DMI_STATION", "06030")
_outdoor = {"value": None, "fetched": 0.0}
_outdoor_lock = threading.Lock()


def outdoor_temperature():

    if not data_source.live_mode():
        return None

    with _outdoor_lock:
        if time.monotonic() - _outdoor["fetched"] < 600:
            return _outdoor["value"]

        _outdoor["fetched"] = time.monotonic()
        end = datetime.now(timezone.utc)
        start = end - timedelta(hours=3)

        try:
            response = requests.get(DMI_URL, params={
                "stationId": DMI_STATION,
                "parameterId": "temp_dry",
                "datetime": f"{start:%Y-%m-%dT%H:%M:%SZ}/{end:%Y-%m-%dT%H:%M:%SZ}",
                "limit": 100,
            }, timeout=10)
            response.raise_for_status()
            features = response.json().get("features", [])
            newest = max(features, key=lambda f: f["properties"]["observed"])
            _outdoor["value"] = float(newest["properties"]["value"])
        except Exception as error:   # weather is nice to have, never fatal
            app.logger.warning("Outdoor temperature unavailable: %s", error)
            _outdoor["value"] = None

        return _outdoor["value"]


# API endpoint for the latest radiator measurement

@app.route("/api/latest")
def latest_measurement():

    radiator_id = request.args.get("radiator_id")

    if not radiator_id:
        return jsonify({"error": "Missing radiator_id"}), 400

    readings = load_readings()

    if radiator_id not in readings:
        return jsonify({"error": "Radiator not found"}), 404

    latest = readings[radiator_id][-1]

    return jsonify({
        "radiator_id": radiator_id,
        "timestamp": latest["timestamp"],
        "supply": latest["supply"],
        "return": latest["return"],
        "delta_t": round(latest["supply"] - latest["return"], 2),
        "room": latest.get("room"),
        "outdoor": outdoor_temperature(),
        "mode": mode()
    })

# API endpoint for historical radiator measurements

@app.route("/api/history")
def temperature_history():

    radiator_id = request.args.get("radiator_id")
    hours = request.args.get("hours", "24")

    if hours not in ["1", "24", "168"]:
        return jsonify({"error": "Invalid time period"}), 400

    hours = int(hours)

    readings = load_readings()

    if radiator_id not in readings:
        return jsonify({"error": "Radiator not found"}), 404

    measurements = readings[radiator_id]

    # Find the latest measurement

    latest_time = datetime.fromisoformat(
        measurements[-1]["timestamp"]
    )

    # Calculate the start of the selected period

    start_time = latest_time - timedelta(hours=hours)

    # Filter measurements by timestamp

    filtered = [
        reading for reading in measurements
        if start_time <= datetime.fromisoformat(
            reading["timestamp"]
        ) <= latest_time
    ]

    # Reduce the number of points for longer periods

    step = 1

    if hours == 24:
        step = 10

    elif hours == 168:
        step = 60

    sampled = filtered[::step]

    # Always include the latest measurement

    if filtered and sampled[-1] != filtered[-1]:
        sampled.append(filtered[-1])

    return jsonify({
        "radiator_id": radiator_id,
        "hours": hours,
        "mode": mode(),
        "total_measurements": len(filtered),
        "displayed_measurements": len(sampled),
        "measurements": sampled
    })


# API endpoint for fault reports

@app.route("/api/reports", methods=["GET", "POST"])
def reports():

    with closing(sqlite3.connect(REPORTS_FILE)) as db:

        db.row_factory = sqlite3.Row

        # Create the database table if it does not exist

        db.execute("""
            CREATE TABLE IF NOT EXISTS fault_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                radiator_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                fault_type TEXT NOT NULL,
                description TEXT
            )
        """)

        db.commit()

        # Receive a new fault report

        if request.method == "POST":

            data = request.get_json(silent=True)

            if not isinstance(data, dict):
                return jsonify({"error": "Invalid JSON"}), 400

            radiator_id = data.get("radiator_id")
            fault_type = data.get("fault_type")
            description = data.get("description", "")

            valid_faults = [
                "radiator_covered",
                "thermostat_blocked",
                "thermostat_off",
                "thermostat_max",
                "window_open",
                "other"
            ]

            if not isinstance(radiator_id, str) or radiator_id not in load_readings():
                return jsonify({"error": "Invalid radiator"}), 400

            if fault_type not in valid_faults:
                return jsonify({"error": "Invalid fault type"}), 400

            if not isinstance(description, str) or len(description) > 2000:
                return jsonify({"error": "Invalid description"}), 400

            timestamp = datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            )

            db.execute("""
                INSERT INTO fault_reports
                (radiator_id, timestamp, fault_type, description)
                VALUES (?, ?, ?, ?)
            """, (
                radiator_id,
                timestamp,
                fault_type,
                description
            ))

            db.commit()

            return jsonify({
                "message": "Report saved successfully"
            }), 201

        # Retrieve existing fault reports

        saved_reports = db.execute("""
            SELECT * FROM fault_reports
            ORDER BY id DESC
        """).fetchall()

        return jsonify({
            "reports": [dict(report) for report in saved_reports]
        })


# Machine learning fault categories

FAULT_CATEGORIES = {
    "normal": {
        "anomaly": False,
        "status": "Normal operation",
        "title": "No anomaly detected",
        "description": "The radiator appears to be operating normally."
    },

    "fejlinstallation": {
        "anomaly": True,
        "status": "Potential anomaly",
        "title": "Possible installation fault",
        "description": "The radiator may have an installation problem."
    },

    "radiator_slukket": {
        "anomaly": True,
        "status": "Potential anomaly",
        "title": "Radiator may be turned off",
        "description": "Check the thermostat setting."
    },

    "blokeret_radiator": {
        "anomaly": True,
        "status": "Potential anomaly",
        "title": "Possible blocked radiator",
        "description": "Check whether the radiator or thermostat is covered."
    },

    "radiator_helt_aaben": {
        "anomaly": True,
        "status": "Potential anomaly",
        "title": "Radiator may be fully open",
        "description": "Check whether the thermostat is set unnecessarily high."
    },

    "aabent_vindue": {
        "anomaly": True,
        "status": "Potential anomaly",
        "title": "Possible open window",
        "description": "Check whether a window has been left open."
    }
}

# Live analysis: the newest result of each detector, written every minute
# by radiator_analysis/score_live.py on the VM into the detection_status view.

DETECTOR_NAMES = {
    "threshold_rule": "Threshold rule",
    "z_score": "Robust z-score",
    "isolation_forest": "Isolation Forest",
}

LIVE_RESULTS = {
    "fault": {
        "anomaly": True,
        "status": "Fault detected",
        "title": "Reduced heat transfer",
        "description": "The radiator has cooled the water much less than "
                       "normal for {minutes} minutes ({detectors}). Check that "
                       "the radiator and its thermostat are not covered or "
                       "blocked by furniture or curtains."
    },
    "low": {
        "anomaly": False,
        "status": "Watching",
        "title": "Cooling slightly low",
        "description": "The cooling has been below normal for {minutes} "
                       "minutes. An alert is only raised after 5 minutes, "
                       "because brief dips are normal while the valve adjusts."
    },
    "normal": {
        "anomaly": False,
        "status": "Normal operation",
        "title": "No anomaly detected",
        "description": "The radiator is heating and its cooling of "
                       "{cooling} °C is within the normal range."
    },
    "not_running": {
        "anomaly": None,
        "status": "Not heating",
        "title": "Radiator not heating right now",
        "description": "The valve is closed or the radiator is turned down, "
                       "so there is no flow to judge. This is normal when the "
                       "room is warm enough."
    },
    "offline": {
        "anomaly": None,
        "status": "Sensor offline",
        "title": "No recent measurements",
        "description": "The sensor has not reported for more than 5 minutes."
    },
}

SEVERITY = ["fault", "low", "normal", "not_running", "offline"]
SCORER_STALE_MIN = 3


def live_analysis(radiator_id):

    db_ids = [db for db, site in data_source.RADIATOR_MAP.items() if site == radiator_id]
    unavailable = {
        "radiator_id": radiator_id, "mode": "live", "model_connected": False,
        "prediction": None, "anomaly": None, "status": "Analysis unavailable",
        "title": "No analysis available", "confidence": None,
        "analysis_date": None, "detectors": [],
    }

    try:
        response = requests.get(
            f"{data_source.SUPABASE_URL}/rest/v1/detection_status",
            headers={"apikey": data_source.SUPABASE_KEY},
            params={"radiator_id": f"eq.{db_ids[0]}" if db_ids else "eq.none",
                    "select": "method,state,scored_at,flagged_minutes,cooling_c"},
            timeout=10,
        )
        response.raise_for_status()
        rows = response.json()
    except Exception as error:
        app.logger.warning("Detections unavailable: %s", error)
        return {**unavailable, "description": "The detection results could not be read."}

    if not rows:
        return {**unavailable, "description": "The live scorer has not produced any results yet."}

    newest = max(data_source.parse_utc(r["scored_at"]) for r in rows)
    age_min = (datetime.now(timezone.utc) - newest).total_seconds() / 60
    if age_min > SCORER_STALE_MIN:
        return {**unavailable,
                "description": f"The live scorer has not reported for {age_min:.0f} minutes."}

    # The most severe state among the detectors decides the overall result.
    overall = min((r["state"] for r in rows), key=SEVERITY.index)
    agreeing = [r for r in rows if r["state"] == overall]
    result = LIVE_RESULTS[overall]

    minutes = max((r.get("flagged_minutes") or 0) for r in agreeing)
    cooling = next((r["cooling_c"] for r in rows if r.get("cooling_c") is not None), None)
    names = ", ".join(DETECTOR_NAMES.get(r["method"], r["method"]) for r in agreeing)

    return {
        "radiator_id": radiator_id,
        "mode": "live",
        "model_connected": True,
        "prediction": overall,
        "anomaly": result["anomaly"],
        "status": result["status"],
        "title": result["title"],
        "description": result["description"].format(
            minutes=round(minutes), detectors=names,
            cooling="–" if cooling is None else f"{cooling:.1f}"),
        "confidence": None,
        "analysis_date": newest.astimezone(data_source.LOCAL_TZ).strftime("%Y-%m-%d %H:%M"),
        "detectors": [
            {"method": r["method"],
             "name": DETECTOR_NAMES.get(r["method"], r["method"]),
             "state": r["state"],
             "flagged_minutes": r.get("flagged_minutes")}
            for r in sorted(rows, key=lambda r: list(DETECTOR_NAMES).index(r["method"])
                            if r["method"] in DETECTOR_NAMES else 99)
        ],
    }


# API endpoint for radiator analysis

@app.route("/api/analysis")
def radiator_analysis():

    radiator_id = request.args.get("radiator_id")

    if radiator_id not in load_readings():
        return jsonify({"error": "Radiator not found"}), 404

    if data_source.live_mode():
        return jsonify(live_analysis(radiator_id))

    # Simulated predictions for demonstration

    demo_predictions = {
        "rad_living": "normal",
        "rad_bedroom": "blokeret_radiator"
    }

    prediction = demo_predictions.get(radiator_id)

    if prediction is None:
        return jsonify({
            "radiator_id": radiator_id,
            "mode": "demo",
            "model_connected": False,
            "prediction": None,
            "anomaly": None,
            "status": "Analysis unavailable",
            "title": "No analysis available",
            "description": "No prediction is available for this radiator.",
            "confidence": None,
            "analysis_date": None
        })

    result = FAULT_CATEGORIES[prediction]

    return jsonify({
        "radiator_id": radiator_id,
        "mode": "demo",
        "model_connected": False,
        "prediction": prediction,
        "anomaly": result["anomaly"],
        "status": result["status"],
        "title": result["title"],
        "description": result["description"],
        "confidence": None,
        "analysis_date": None
    })

if __name__ == "__main__":
    # Local development only. On the VM the app runs under gunicorn
    # (see website/heatmonitor.service).
    app.run(port=5000)
