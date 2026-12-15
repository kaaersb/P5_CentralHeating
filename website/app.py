

from flask import Flask, jsonify, send_from_directory, request
from pathlib import Path
from data_source import load_readings as read_source_measurements, get_data_source
from datetime import datetime, timedelta, timezone
import sqlite3
from contextlib import closing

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

@app.route("/")
def home():
    return send_from_directory(app.root_path, "index.html")


@app.route("/style.css")
def stylesheet():
    return send_from_directory(app.root_path, "style.css")


@app.route("/script.js")
def javascript():
    return send_from_directory(app.root_path, "script.js")



@app.route("/api/status")
def status():

    return jsonify({
        "system": "HeatMonitor",
        "backend": "online",
        "mode": "demo",
        "live_sensors": False,
        "data_source": get_data_source()
    })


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
        "room": None,
        "outdoor": None,
        "mode": "demo"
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
        "mode": "demo",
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

# API endpoint for radiator analysis

@app.route("/api/analysis")
def radiator_analysis():

    radiator_id = request.args.get("radiator_id")

    if radiator_id not in load_readings():
        return jsonify({"error": "Radiator not found"}), 404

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
    app.run(port=5000)
