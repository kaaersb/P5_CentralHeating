# From radiator to phone: live scoring and the HeatMonitor website on the VM

When this is done:

```
sensor -> broker -> bridge -> Supabase "readings"
                                  |            \
                                  |             score_live.py (every minute)
                                  |                    |
                                  v                    v
                    HeatMonitor website  <-----  Supabase "detections"
                    (Flask, on the VM, port 8080)
                                  |
                                  v
                       phone (home-screen icon)
```

The phone only talks to the website on the VM. The website reads Supabase
on the server, with the publishable key, so no key ever reaches the phone.

Replace `USER` with your SSH username and `VM` with the VM's address
everywhere below. Total time: about an hour.

---

## Part A: live scoring (about 30 min)

Follow `docs/LIVE_SCORING_SETUP.md` steps 1 to 6. Two notes:

- In step 2, copy the files from the repo folders:
  ```bash
  scp radiator_analysis/evaluate_windows.py radiator_analysis/score_live.py \
      infrastructure/05_scorer.service infrastructure/05_scorer.timer \
      data/fault_log.csv \
      USER@VM:~/
  ```
- In step 4, `--baseline-end` must be the end of a period with **no staged
  faults**. `"2026-12-12 22:02"` is safe. If you have added this week's
  experiments to `fault_log.csv`, you can use a later time, so the model
  also learns from December.

When `journalctl -u radiator-scorer -f` prints a line every minute and the
`detections` table fills up, carry on.

---

## Part B: the website on the VM (about 20 min)

### B1. Copy the website to the VM

On your Mac, in the project folder:

```bash
rsync -av --exclude .venv --exclude __pycache__ --exclude 'fault_reports.db*' \
    website/ USER@VM:~/website/
```

### B2. Install it

On the VM (`ssh USER@VM`):

```bash
sudo mkdir -p /opt/heatmonitor
sudo cp -r ~/website/. /opt/heatmonitor/
sudo python3 -m venv /opt/heatmonitor/venv
sudo /opt/heatmonitor/venv/bin/pip install -r /opt/heatmonitor/requirements.txt
sudo chown -R radiator:radiator /opt/heatmonitor
```

### B3. Test it by hand

```bash
cd /opt/heatmonitor
sudo -u radiator SUPABASE_URL=https://YOUR-PROJECT-REF.supabase.co \
    SUPABASE_KEY=sb_publishable_... \
    venv/bin/gunicorn --bind 127.0.0.1:8080 app:app
```

In a **second** SSH window:

```bash
curl -s localhost:8080/api/status
curl -s "localhost:8080/api/analysis?radiator_id=rad_living"
```

The first should say `"mode": "live"` and `"live_sensors": true`. The second
should show the newest detection. Stop the test with Ctrl+C in the first
window.

### B4. Run it as a service

```bash
sudo cp /opt/heatmonitor/heatmonitor.service /etc/systemd/system/
sudo nano /etc/systemd/system/heatmonitor.service
#   fill in SUPABASE_URL and the PUBLISHABLE key (sb_publishable_...)
#   optional: HEATMONITOR_PASSWORD=something
sudo chmod 600 /etc/systemd/system/heatmonitor.service
sudo systemctl daemon-reload
sudo systemctl enable --now heatmonitor
systemctl status heatmonitor        # look for "active (running)", q to exit
```

### B5. Open port 8080

The VM only accepts the ports you have opened, the same way port 8883 was
opened for MQTT:

1. In the Strato web dashboard: **Network -> Security Groups**, open the
   group your VM uses, **Add Rule**: Custom TCP Rule, Ingress, port `8080`,
   CIDR `0.0.0.0/0`.
2. If the VM runs a firewall (`sudo ufw status` says "active"):
   ```bash
   sudo ufw allow 8080/tcp
   ```

Now open `http://VM:8080` in the browser on your Mac. You should see the
dashboard with a **Live** badge and your real temperatures.

---

## Part C: on your phone (2 min)

1. Open `http://VM:8080` in **Safari** (iPhone) or **Chrome** (Android).
2. Add it to the home screen:
   - **iPhone:** Share button -> **Add to Home Screen** -> **Add**.
   - **Android:** menu (three dots) -> **Add to Home screen**.
3. The HeatMonitor icon now sits on the home screen. On iPhone it opens
   full-screen like an app. On Android it may open in a Chrome tab instead,
   because Android only installs full apps from HTTPS sites.

The page refreshes itself every 30 seconds.

---

## For the demo

- The radiator must be heating. When the valve is closed, the analysis says
  "Radiator not heating right now", which is correct but not a demo.
- Cover the radiator with a towel. Expect a few minutes of "Watching /
  Cooling slightly low", then "Fault detected: Reduced heat transfer" after
  about 8 minutes (12 December: 8.0 min for the z-score).
- Remove the towel: it goes back to normal within a few minutes.
- If the badge says "Sensor offline", check the node's power and WiFi.
- If the analysis says the live scorer has not reported, check
  `journalctl -u radiator-scorer -f` on the VM.

## Security, for the report

- The website is served over plain HTTP on port 8080. Readings and fault
  reports are therefore not encrypted between the phone and the VM.
  `HEATMONITOR_PASSWORD` keeps casual visitors out but is sent unencrypted.
  A deployment would put the site behind HTTPS with a domain name.
- The Supabase key stays on the server, and it is the publishable key, which
  can only read. The phone never sees it.
- Fault reports from the form are stored in `fault_reports.db` on the VM.

## Updating after a code change

```bash
rsync -av --exclude .venv --exclude __pycache__ --exclude 'fault_reports.db*' \
    website/ USER@VM:~/website/
ssh USER@VM 'sudo cp -r ~/website/. /opt/heatmonitor/ && sudo chown -R radiator:radiator /opt/heatmonitor && sudo systemctl restart heatmonitor'
```
