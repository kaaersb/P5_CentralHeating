# Do these in order

Replace `VM` with your VM's address everywhere, and `USER` with your
SSH username.

---

## Phase 1 — Arduino talks to the broker (about 20 min)

### 1. Put the scripts on the VM

On **your computer**, in the folder with the scripts:

```bash
scp 01_setup_mosquitto.sh 02_make_certs.sh USER@VM:~/
```

### 2. Log in

```bash
ssh USER@VM
```

Everything from here runs **on the VM**.

### 3. Make the certificates

```bash
chmod +x 02_make_certs.sh
./02_make_certs.sh VM
```

Use the exact same `VM` spelling you will put in the Arduino sketch.
IP address or hostname, but be consistent.

You should see `server.crt: OK`.

**Scroll up and copy everything between `const char* BROKER_CA_CERT =`
and the final `)EOF";`** into a text file on your computer. You need it in
step 7.

### 4. Install the broker

```bash
chmod +x 01_setup_mosquitto.sh
sudo ./01_setup_mosquitto.sh
```

It prints three passwords at the end. **Copy them into a text file now.**
They are also in `/root/mqtt-credentials.txt`.

### 5. Check it is running

```bash
systemctl status mosquitto
```

Look for `active (running)`. Press `q` to exit.

### 6. Test the broker with itself

Open a **second terminal** and SSH in again. In that second terminal:

```bash
mosquitto_sub -h VM -p 8883 --cafile ~/certs/ca.crt \
    -u bridge -P 'BRIDGE_PASSWORD' -t 'heating/#' -v
```

It will sit there waiting. Back in the **first terminal**:

```bash
mosquitto_pub -h VM -p 8883 --cafile ~/certs/ca.crt \
    -u node_apt1_living -P 'NODE_PASSWORD' \
    -t heating/apt1/living_room/readings -m '{"test":1}'
```

`{"test":1}` should appear in the second terminal.

**If this does not work, stop and tell me the error.** Do not move on.

### 7. Change the Arduino sketch

Open `04_esp32_mqtt.ino`. Change these:

```cpp
const char* MQTT_HOST = "VM";                      // your VM address
const char* MQTT_USER = "node_apt1_living";
const char* MQTT_PASS = "NODE_PASSWORD";           // from step 4
```

Then **above `setup()`**, paste the certificate from step 3:

```cpp
const char* BROKER_CA_CERT = R"EOF(
-----BEGIN CERTIFICATE-----
...your certificate...
-----END CERTIFICATE-----
)EOF";
```

And **inside `setup()`**, find this line:

```cpp
net.setInsecure();
```

Replace it with:

```cpp
net.setCACert(BROKER_CA_CERT);
```

### 8. Flash and watch

Flash the ESP32, open the serial monitor at 115200.

You want to see:

```
[wifi] connected, ip ...
[mqtt] connecting... connected
[sample] supply=52.10 return=30.20 ...
```

And in your second terminal (still running `mosquitto_sub`), readings
should start appearing.

**Phase 1 done.** Stop here if you want a break.

---

## Phase 2 — Readings go into Supabase (about 15 min)

### 9. Create the Supabase table

Supabase dashboard → SQL Editor → New query → paste `01_schema.sql`
→ Run.

### 10. Get your Supabase key

Dashboard → Settings → API → copy the **publishable** key
(`sb_publishable_...`).

If you only see `anon` and `service_role`, click **Create new API keys**
first.

### 11. Put the bridge on the VM

On **your computer**:

```bash
scp 03_bridge.py 04_bridge.service USER@VM:~/
```

On the **VM**:

```bash
sudo apt-get install -y python3-paho-mqtt python3-requests
sudo useradd --system --no-create-home radiator
sudo mkdir -p /opt/radiator-bridge
sudo cp ~/03_bridge.py /opt/radiator-bridge/bridge.py
sudo chown -R radiator:radiator /opt/radiator-bridge
sudo cp ~/04_bridge.service /etc/systemd/system/radiator-bridge.service
```

### 12. Fill in the secrets

```bash
sudo nano /etc/systemd/system/radiator-bridge.service
```

Change these four lines:

```
Environment=MQTT_PASS=            <- bridge password from step 4
Environment=SUPABASE_URL=         <- https://xxxx.supabase.co
Environment=SUPABASE_KEY=         <- sb_publishable_...
```

Save with `Ctrl+O`, `Enter`, then `Ctrl+X`.

### 13. Start it

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now radiator-bridge
journalctl -u radiator-bridge -f
```

You want to see `inserted N row(s)` every ten seconds.

Press `Ctrl+C` to stop watching (the service keeps running).

### 14. Check Supabase

Dashboard → Table Editor → `readings`. Rows should be appearing.

**Done.**

---

## If something breaks

| What you see | What to do |
|---|---|
| `rc=-2` on the ESP32 | Wrong `MQTT_HOST`, or port 8883 not open |
| `rc=5` on the ESP32 | Wrong username or password |
| ESP32 hangs at `[ntp] syncing` | No internet on that WiFi |
| TLS/certificate error | The address in step 3 and step 7 do not match |
| Bridge logs `401` | Wrong Supabase key |
| Bridge logs `supabase unreachable` | Wrong `SUPABASE_URL` |
| Nothing at all in Supabase | Is `mosquitto_sub` still seeing readings? |

Send me the exact error and I will tell you what it means.
