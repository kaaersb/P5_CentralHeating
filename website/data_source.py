import csv
import os
from datetime import datetime
from functools import lru_cache
from itertools import dropwhile
from math import isfinite
from pathlib import Path

DATA_FILE = Path(__file__).resolve().parent / "example_radiator_data.csv"

REQUIRED_COLUMNS = {
    "timestamp",
    "radiator_id",
    "T_supply",
    "T_return"
}


def read_csv_file(file_path):
    """Read and validate measurements, grouped by radiator."""

    readings = {}

    with open(file_path, encoding="utf-8-sig", newline="") as file:

        lines = dropwhile(lambda line: not line.strip(), file)
        reader = csv.DictReader(lines)

        if not REQUIRED_COLUMNS.issubset(reader.fieldnames or []):
            raise ValueError("CSV is missing required columns")

        for row in reader:

            try:
                radiator_id = row["radiator_id"].strip()
                timestamp = row["timestamp"].strip()

                datetime.fromisoformat(timestamp)

                supply = float(row["T_supply"])
                return_temp = float(row["T_return"])

                if not radiator_id or not all(
                    map(isfinite, (supply, return_temp))
                ):
                    raise ValueError("Invalid measurement")

            except (ValueError, TypeError, AttributeError) as error:

                raise ValueError(
                    f"Invalid measurement at CSV line {reader.line_num} "
                    "(relative to header)"
                ) from error

            readings.setdefault(radiator_id, []).append({
                "timestamp": timestamp,
                "radiator_id": radiator_id,
                "supply": supply,
                "return": return_temp
            })

    if not readings:
        raise ValueError("CSV contains no measurements")

    for measurements in readings.values():

        try:
            measurements.sort(
                key=lambda x: datetime.fromisoformat(x["timestamp"])
            )

        except TypeError as error:

            raise ValueError(
                "Inconsistent timestamp time zones for radiator"
            ) from error

    return readings


@lru_cache(maxsize=1)
def load_demo_readings():
    """Cache static example measurements."""

    return read_csv_file(DATA_FILE)


def load_readings():
    """Main integration point for future sensor data."""

    external_file = os.environ.get("HEATMONITOR_DATA_FILE")

    if external_file:
        return read_csv_file(Path(external_file))

    return load_demo_readings()


def get_data_source():

    if os.environ.get("HEATMONITOR_DATA_FILE"):
        return "external_csv"

    return "demo_csv"