/*
 * Radiator monitoring node - Arduino UNO R4 WiFi
 * ==============================================
 *
 * Reads two DS18B20 pipe sensors plus one room sensor and publishes them
 * over MQTT/TLS to the Mosquitto broker on the AAU VM.
 *
 * Libraries needed (Library Manager):
 *   - OneWire
 *   - DallasTemperature
 *   - PubSubClient          by Nick O'Leary
 *   - ArduinoJson           by Benoit Blanchon
 *
 * Three things that are easy to get wrong:
 *
 *  1. The WiFi module firmware must be 0.5.0 or newer, or setCACert() does
 *     nothing and every connection fails with rc=-2.
 *     Tools -> Firmware Updater -> select board -> CHECK UPDATES -> INSTALL
 *
 *  2. The broker certificate must carry the broker's address as a DNS entry
 *     in its subjectAltName, not only as an IP entry. The TLS stack on the
 *     WiFi co-processor is mbedTLS, which does not match iPAddress SAN
 *     entries, and because a SAN extension is present it will not fall back
 *     to the common name either. An IP-only certificate therefore fails to
 *     verify here even though OpenSSL accepts it.
 *
 *  3. The room sensor is on a pin of its own, NOT on the pipe-sensor bus.
 *     On a shared 1-Wire bus getTempCByIndex() orders devices by ROM
 *     address, so adding a third probe can change which index is the supply
 *     and which is the return, silently swapping the pair. A separate pin
 *     cannot disturb them.
 */

#include <WiFiS3.h>
#include <PubSubClient.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <ArduinoJson.h>

// =====================================================================
// FILL THESE IN
// =====================================================================

// Credentials and the broker certificate live in secrets.h, which is
// gitignored. Copy secrets.h.example to secrets.h and fill it in.
#include "secrets.h"

// How many DS18B20 sensors are on the PIPE bus (pin 2). The room sensor is
// not counted here; it lives on its own pin.
const int SENSOR_COUNT = 2;

// If supply and return come out the wrong way round, flip this.
const bool SWAP_SENSORS = true;


// =====================================================================

const int ONE_WIRE_PIN = 2;       // supply + return share this bus
const int ROOM_WIRE_PIN = 3;      // room sensor, own bus. -1 disables it.

const unsigned long SAMPLE_INTERVAL_MS = 30000;   // 30 s
const int BUFFER_SIZE = 20;                       // 10 min of readings

// A room probe reading outside this range is not measuring room air; most
// likely it was clipped to a pipe by mistake. Rejected rather than stored,
// because a wrong room temperature quietly distorts the cooling ratio.
const float ROOM_MIN_C = 0.0;
const float ROOM_MAX_C = 35.0;

// Anything before this epoch means the clock has not been set by NTP yet.
const unsigned long CLOCK_VALID_AFTER = 1700000000UL;

OneWire oneWire(ONE_WIRE_PIN);
DallasTemperature sensors(&oneWire);

OneWire roomWire(ROOM_WIRE_PIN < 0 ? ONE_WIRE_PIN : ROOM_WIRE_PIN);
DallasTemperature roomSensor(&roomWire);
bool roomPresent = false;

WiFiSSLClient net;
PubSubClient mqtt(net);

char readingsTopic[64];
char statusTopic[64];

struct Reading { unsigned long ts; float supply; float ret; float room; };
Reading buffer[BUFFER_SIZE];
int bufferCount = 0;
unsigned long lastSample = 0;


// ---------------------------------------------------------------------
// Forward declarations.
//
// The Arduino IDE normally writes these for you, but its prototype
// generator does not understand the raw string literal holding the
// certificate above: it stops emitting prototypes when it reaches
// R"EOF(, so every function defined below setup() comes out as
// "was not declared in this scope". Declaring them by hand removes the
// dependence on that generator altogether.
// ---------------------------------------------------------------------

void connectWiFi();
void connectMQTT();
void waitForClock();
void takeMeasurement();
void bufferReading(unsigned long ts, float supply, float ret, float room);
void flushBuffer();
void printSensorAddresses();
bool validTemp(float t);
float readRoom();
String isoTimestamp(unsigned long epoch);


// ---------------------------------------------------------------------

void setup() {
    Serial.begin(9600);
    delay(1500);
    Serial.println("\n=== Radiator node starting ===");

    snprintf(readingsTopic, sizeof(readingsTopic),
             "heating/%s/%s/readings", APARTMENT, ROOM);
    snprintf(statusTopic, sizeof(statusTopic),
             "heating/%s/%s/status", APARTMENT, ROOM);

    // Network first. The 1-Wire bus disables interrupts while it clocks
    // bits in and out, which can disturb the link to the WiFi
    // co-processor, so the sensors are started only once the clock is set.
    connectWiFi();
    waitForClock();

    sensors.begin();
    sensors.setResolution(12);
    sensors.setWaitForConversion(true);

    Serial.print("Pipe sensors found: ");
    Serial.println(sensors.getDeviceCount());
    printSensorAddresses();

    if (ROOM_WIRE_PIN >= 0) {
        roomSensor.begin();
        roomSensor.setResolution(12);
        roomSensor.setWaitForConversion(true);
        roomPresent = roomSensor.getDeviceCount() > 0;
        Serial.print("Room sensor on pin ");
        Serial.print(ROOM_WIRE_PIN);
        Serial.println(roomPresent ? ": found" : ": NOT FOUND");
    }

    // Validate the broker against our own CA. This is what makes the
    // connection authenticated as well as encrypted.
    net.setCACert(BROKER_CA_CERT);

    mqtt.setServer(MQTT_HOST, MQTT_PORT);
    mqtt.setBufferSize(512);      // default is 256 and silently truncates

    lastSample = millis() - SAMPLE_INTERVAL_MS;   // measure immediately
}


// ---------------------------------------------------------------------

void loop() {
    if (WiFi.status() != WL_CONNECTED) connectWiFi();
    if (!mqtt.connected()) connectMQTT();
    mqtt.loop();

    if (millis() - lastSample < SAMPLE_INTERVAL_MS) return;
    lastSample = millis();

    takeMeasurement();

    if (mqtt.connected()) flushBuffer();
}


// ---------------------------------------------------------------------

bool validTemp(float t) {
    return t != DEVICE_DISCONNECTED_C && t > -55.0 && t < 125.0;
}


float readRoom() {
    // Returns NAN when no room probe is fitted or the reading is implausible.
    // The pipe reading is never held hostage to the room probe: a missing
    // room temperature leaves one column null, while a missing pipe reading
    // would make the whole row useless.
    if (!roomPresent) return NAN;

    roomSensor.requestTemperatures();
    float r = roomSensor.getTempCByIndex(0);

    if (!validTemp(r)) {
        Serial.println("[room] sensor not responding");
        return NAN;
    }
    if (r < ROOM_MIN_C || r > ROOM_MAX_C) {
        Serial.print("[room] implausible reading ");
        Serial.print(r, 2);
        Serial.println(" C, ignored (is the probe on a pipe?)");
        return NAN;
    }
    return r;
}


void takeMeasurement() {
    sensors.requestTemperatures();

    int first  = SWAP_SENSORS ? 1 : 0;
    int second = SWAP_SENSORS ? 0 : 1;

    float supply = sensors.getTempCByIndex(first);
    float ret    = NAN;

    bool ok = validTemp(supply);
    if (SENSOR_COUNT >= 2) {
        ret = sensors.getTempCByIndex(second);
        ok = ok && validTemp(ret);
    }

    if (!ok) {
        Serial.print("[sensor] bad reading, skipped (index ");
        Serial.print(first);
        Serial.print(validTemp(supply) ? " ok" : " BAD");
        if (SENSOR_COUNT >= 2) {
            Serial.print(", index ");
            Serial.print(second);
            Serial.print(validTemp(ret) ? " ok" : " BAD");
        }
        Serial.println(")");
        return;
    }

    unsigned long now = WiFi.getTime();
    if (now < CLOCK_VALID_AFTER) {
        // Publishing a wrong timestamp is worse than publishing nothing,
        // because the analysis depends on when a reading was taken.
        Serial.println("[clock] not set, reading discarded");
        return;
    }

    float room = readRoom();

    bufferReading(now, supply, ret, room);

    Serial.print("[sample] supply=");
    Serial.print(supply, 2);
    if (!isnan(ret)) {
        Serial.print(" return=");  Serial.print(ret, 2);
        Serial.print(" cooling="); Serial.print(supply - ret, 2);
    } else {
        Serial.print(" return=-- cooling=--");
    }
    if (!isnan(room)) {
        Serial.print(" room=");    Serial.print(room, 2);
    }
    Serial.print(" buffered=");
    Serial.println(bufferCount);
}


void bufferReading(unsigned long ts, float supply, float ret, float room) {
    if (bufferCount >= BUFFER_SIZE) {
        for (int i = 1; i < BUFFER_SIZE; i++) buffer[i - 1] = buffer[i];
        bufferCount = BUFFER_SIZE - 1;
        Serial.println("[buffer] full, dropped oldest");
    }
    buffer[bufferCount].ts     = ts;
    buffer[bufferCount].supply = supply;
    buffer[bufferCount].ret    = ret;
    buffer[bufferCount].room   = room;
    bufferCount++;
}


void flushBuffer() {
    while (bufferCount > 0) {
        JsonDocument doc;
        doc["node_id"]     = NODE_ID;
        doc["apartment"]   = APARTMENT;
        doc["room"]        = ROOM;
        doc["measured_at"] = isoTimestamp(buffer[0].ts);
        doc["supply_c"]    = round(buffer[0].supply * 100.0) / 100.0;

        // Left out entirely when a sensor is not fitted, so the column
        // stays NULL in the database rather than storing a zero that
        // would look like a real measurement.
        if (!isnan(buffer[0].ret)) {
            doc["return_c"] = round(buffer[0].ret * 100.0) / 100.0;
        }
        if (!isnan(buffer[0].room)) {
            doc["room_c"] = round(buffer[0].room * 100.0) / 100.0;
        }

        char payload[256];
        serializeJson(doc, payload, sizeof(payload));

        if (!mqtt.publish(readingsTopic, payload)) {
            Serial.println("[mqtt] publish failed, keeping buffer");
            return;
        }

        for (int i = 1; i < bufferCount; i++) buffer[i - 1] = buffer[i];
        bufferCount--;
    }
}


// ---------------------------------------------------------------------

void connectWiFi() {
    if (WiFi.status() == WL_CONNECTED) return;

    Serial.print("[wifi] connecting");
    WiFi.begin(WIFI_SSID, WIFI_PASS);

    for (int i = 0; i < 20 && WiFi.status() != WL_CONNECTED; i++) {
        delay(1000);
        Serial.print(".");
    }
    Serial.println();

    if (WiFi.status() == WL_CONNECTED) {
        Serial.print("[wifi] connected, ip ");
        Serial.println(WiFi.localIP());
    } else {
        Serial.println("[wifi] failed, retrying later");
    }
}


void connectMQTT() {
    static unsigned long lastAttempt = 0;
    if (millis() - lastAttempt < 5000) return;
    lastAttempt = millis();

    Serial.print("[mqtt] connecting... ");

    // Last will: if this node vanishes without disconnecting cleanly, the
    // broker publishes "offline" on its status topic by itself.
    bool ok = mqtt.connect(NODE_ID, MQTT_USER, MQTT_PASS,
                           statusTopic, 1, true, "offline");

    if (ok) {
        Serial.println("connected");
        mqtt.publish(statusTopic, "online", true);
    } else {
        Serial.print("failed, rc=");
        Serial.print(mqtt.state());
        Serial.println("   (-2 = network/TLS, 5 = bad credentials)");
    }
}


void waitForClock() {
    Serial.print("[clock] waiting for time");
    unsigned long t = 0;
    for (int i = 0; i < 30; i++) {
        t = WiFi.getTime();
        if (t > CLOCK_VALID_AFTER) break;
        delay(1000);
        Serial.print(".");
    }
    Serial.println();

    if (t < CLOCK_VALID_AFTER) {
        Serial.println("[clock] WARNING: not set, readings will be skipped");
    } else {
        Serial.print("[clock] ");
        Serial.println(isoTimestamp(t));
    }
}


String isoTimestamp(unsigned long epoch) {
    // Convert a Unix timestamp to "YYYY-MM-DDTHH:MM:SSZ" without any time
    // library. UTC throughout; local time would be ambiguous for one hour
    // every October when Denmark leaves summer time.
    unsigned long secs  = epoch % 60;
    unsigned long mins  = (epoch / 60) % 60;
    unsigned long hours = (epoch / 3600) % 24;
    unsigned long days  = epoch / 86400;

    int year = 1970;
    while (true) {
        bool leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
        unsigned long yearDays = leap ? 366 : 365;
        if (days < yearDays) break;
        days -= yearDays;
        year++;
    }

    bool leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
    int monthDays[] = { 31, leap ? 29 : 28, 31, 30, 31, 30,
                        31, 31, 30, 31, 30, 31 };

    int month = 0;
    while (days >= (unsigned long)monthDays[month]) {
        days -= monthDays[month];
        month++;
    }

    char buf[32];
    snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02lu:%02lu:%02luZ",
             year, month + 1, (int)days + 1, hours, mins, secs);
    return String(buf);
}


void printSensorAddresses() {
    // Printed so you can tell whether the bus enumerates in the same order
    // after a reset. If these lines ever swap round, supply and return have
    // swapped too, and the cooling will go negative.
    int n = sensors.getDeviceCount();
    for (int i = 0; i < n; i++) {
        DeviceAddress addr;
        if (!sensors.getAddress(addr, i)) continue;
        Serial.print("  index ");
        Serial.print(i);
        Serial.print(" = ");
        for (int j = 0; j < 8; j++) {
            if (addr[j] < 16) Serial.print("0");
            Serial.print(addr[j], HEX);
        }
        Serial.println();
    }
}
