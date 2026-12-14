"""
MQTT to Supabase bridge.

Subscribes to the broker on this machine and writes every reading into the
Supabase readings table. Runs as a systemd service; see 04_bridge.service.

Readings are batched: messages are collected for a few seconds and then
inserted together, because PostgREST accepts a JSON array and one request
for twenty rows is cheaper than twenty requests.

If Supabase is unreachable the batch is kept and retried, so a Supabase
outage delays the data rather than losing it.

Configuration comes from environment variables, set in the service file:

    MQTT_HOST, MQTT_PORT, MQTT_USER, MQTT_PASS, MQTT_CA
    SUPABASE_URL, SUPABASE_KEY

Requires: paho-mqtt, requests
"""

import json
import logging
import os
import queue
import signal
import sys
import threading
import time

import paho.mqtt.client as mqtt
import requests

# ---------------------------------------------------------------------

MQTT_HOST = os.environ.get("MQTT_HOST", "localhost")
MQTT_PORT = int(os.environ.get("MQTT_PORT", "8883"))
MQTT_USER = os.environ.get("MQTT_USER", "bridge")
MQTT_PASS = os.environ.get("MQTT_PASS", "")
MQTT_CA = os.environ.get("MQTT_CA", "/etc/mosquitto/certs/ca.crt")
TOPIC = "heating/+/+/readings"

SUPABASE_URL = os.environ.get("SUPABASE_URL", "")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "")
TABLE = os.environ.get("SUPABASE_TABLE", "readings")

BATCH_SECONDS = 10       # how long to collect before inserting
BATCH_MAX = 100          # or this many rows, whichever comes first
MAX_PENDING = 5000       # stop growing the retry queue past this

REQUIRED_FIELDS = {"node_id", "apartment", "room", "measured_at"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("bridge")

inbox: "queue.Queue[dict]" = queue.Queue()
stopping = threading.Event()


# ---------------------------------------------------------------------
# MQTT side
# ---------------------------------------------------------------------

def on_connect(client, userdata, flags, reason_code, properties=None):
    if reason_code == 0:
        log.info("connected to broker, subscribing to %s", TOPIC)
        client.subscribe(TOPIC, qos=1)
    else:
        log.error("broker refused connection: %s", reason_code)


def on_disconnect(client, userdata, *args):
    # paho 1.x calls this with (client, userdata, rc); paho 2.x adds flags
    # and properties. Accepting *args keeps one file working on both, which
    # matters because Ubuntu 22.04 packages paho 1.5.
    reason_code = args[-1] if args else "unknown"
    if not stopping.is_set():
        log.warning("disconnected from broker (%s), will reconnect", reason_code)


def on_message(client, userdata, msg):
    try:
        payload = json.loads(msg.payload.decode())
    except (ValueError, UnicodeDecodeError) as exc:
        log.warning("unparseable message on %s: %s", msg.topic, exc)
        return

    missing = REQUIRED_FIELDS - payload.keys()
    if missing:
        log.warning("message on %s missing %s", msg.topic, sorted(missing))
        return

    # Keep only the columns the table has. A node sending an extra field
    # after a firmware change would otherwise make PostgREST reject the
    # whole batch, taking every other node's readings down with it.
    row = {
        "node_id": payload["node_id"],
        "apartment": payload["apartment"],
        "room": payload["room"],
        "measured_at": payload["measured_at"],
        "supply_c": payload.get("supply_c"),
        "return_c": payload.get("return_c"),
        "room_c": payload.get("room_c"),
    }
    inbox.put(row)


# ---------------------------------------------------------------------
# Supabase side
# ---------------------------------------------------------------------

def insert(rows: list[dict]) -> bool:
    """POST a batch. Returns True if Supabase accepted it."""
    endpoint = f"{SUPABASE_URL.rstrip('/')}/rest/v1/{TABLE}"
    headers = {
        # The new sb_publishable_ / sb_secret_ keys go on apikey only,
        # not on Authorization: Bearer.
        "apikey": SUPABASE_KEY,
        "Content-Type": "application/json",
        "Prefer": "return=minimal",
    }
    try:
        response = requests.post(endpoint, headers=headers,
                                 json=rows, timeout=30)
    except requests.RequestException as exc:
        log.warning("supabase unreachable: %s", exc)
        return False

    if response.status_code in (200, 201, 204):
        return True

    # A 4xx means these rows will never be accepted, so retrying forever
    # would block every later reading behind them. Log loudly and drop.
    if 400 <= response.status_code < 500:
        log.error("supabase rejected %d rows (%d): %s",
                  len(rows), response.status_code, response.text[:300])
        return True

    log.warning("supabase error %d, will retry", response.status_code)
    return False


def writer():
    """Collect rows for BATCH_SECONDS, then insert. Retry on failure."""
    pending: list[dict] = []
    last_flush = time.monotonic()

    while not stopping.is_set() or pending or not inbox.empty():
        timeout = max(0.0, BATCH_SECONDS - (time.monotonic() - last_flush))
        try:
            pending.append(inbox.get(timeout=timeout or 0.1))
        except queue.Empty:
            pass

        due = (time.monotonic() - last_flush) >= BATCH_SECONDS
        if not pending or not (due or len(pending) >= BATCH_MAX):
            continue

        batch, pending = pending[:BATCH_MAX], pending[BATCH_MAX:]

        if insert(batch):
            log.info("inserted %d row(s)", len(batch))
            last_flush = time.monotonic()
        else:
            # Put them back at the front and wait before trying again.
            pending = batch + pending
            if len(pending) > MAX_PENDING:
                dropped = len(pending) - MAX_PENDING
                pending = pending[dropped:]
                log.error("retry queue full, dropped %d oldest row(s)", dropped)
            time.sleep(5)
            last_flush = time.monotonic()


# ---------------------------------------------------------------------

def main() -> int:
    if not SUPABASE_URL or not SUPABASE_KEY:
        log.error("SUPABASE_URL and SUPABASE_KEY must be set")
        return 1

    # paho 2.x requires the callback API version to be declared; paho 1.x
    # has no such argument. Ubuntu 22.04 ships 1.5.1, so support both.
    if hasattr(mqtt, "CallbackAPIVersion"):
        client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id="supabase-bridge",
        )
    else:
        client = mqtt.Client(client_id="supabase-bridge")
    client.username_pw_set(MQTT_USER, MQTT_PASS)

    # Validate the broker against our own CA. This is the point of running
    # a private CA: the bridge trusts exactly one certificate.
    client.tls_set(ca_certs=MQTT_CA)

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message

    thread = threading.Thread(target=writer, daemon=True)
    thread.start()

    def shutdown(signum, frame):
        log.info("shutting down, flushing %d queued row(s)", inbox.qsize())
        stopping.set()
        client.disconnect()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    log.info("connecting to %s:%d", MQTT_HOST, MQTT_PORT)
    client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
    client.loop_forever(retry_first_connection=True)

    thread.join(timeout=30)
    log.info("stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
