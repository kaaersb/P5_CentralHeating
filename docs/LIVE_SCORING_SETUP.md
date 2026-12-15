# Live fault detection: setup

The live scorer runs the threshold rule, the robust z-score and the
Isolation Forest on the newest readings every minute, and writes the result
to a `detections` table in Supabase. The monitoring interface reads it.

```
sensor -> broker -> bridge -> readings --> score_live.py (every minute, on the VM)
                                  |                |
                                  v                v
                              interface <---- detections
```

The detectors are fitted once, by `evaluate_windows.py --save-model`, on the
same fault-free baseline as the evaluation in the report, and then reused.
The live system flags exactly what the evaluated detectors would flag.

Total time: about 30 minutes.

---

## 1. Create the table in Supabase

1. Supabase -> your project -> **SQL Editor -> New query**.
2. Paste the contents of `../infrastructure/schema_detections.sql` and click **Run**.
3. Supabase -> **Project Settings -> API Keys**. Note the **secret key**
   (`sb_secret_...`). The scorer needs it to write detections; the
   publishable key can only read them. Never put the secret key in the
   interface or in the repository.

## 2. Copy the files to the VM

From the project folder on your Mac:

```bash
scp radiator_analysis/evaluate_windows.py radiator_analysis/score_live.py \
    infrastructure/05_scorer.service infrastructure/05_scorer.timer \
    data/fault_log.csv \
    YOUR_USER@YOUR_VM:~/
```

## 3. Install on the VM

SSH into the VM, then:

```bash
sudo apt install -y python3-venv
sudo mkdir -p /opt/radiator-scorer
sudo cp ~/evaluate_windows.py ~/score_live.py /opt/radiator-scorer/
sudo python3 -m venv /opt/radiator-scorer/venv
sudo /opt/radiator-scorer/venv/bin/pip install pandas numpy scikit-learn joblib requests
```

## 4. Fit the detectors on the VM

Fitting on the VM itself guarantees the saved model matches the
scikit-learn version that will load it. It reads the readings straight from
Supabase, so the baseline is the same data the report uses.

```bash
cd /tmp
export SUPABASE_URL=https://YOUR-PROJECT-REF.supabase.co
export SUPABASE_KEY=sb_publishable_...      # reading is enough here
sudo -E /opt/radiator-scorer/venv/bin/python /opt/radiator-scorer/evaluate_windows.py \
    --baseline-end "2026-12-12 22:02" \
    --faults ~/fault_log.csv \
    --save-model /opt/radiator-scorer/model.joblib
sudo chown -R radiator:radiator /opt/radiator-scorer
```

The last lines should say `Saved fitted detectors for 1 radiator(s)`.

## 5. Test once by hand

```bash
sudo -E -u radiator /opt/radiator-scorer/venv/bin/python \
    /opt/radiator-scorer/score_live.py --model /opt/radiator-scorer/model.joblib --dry-run
```

This prints one line per detector without writing anything. If the radiator
is off it says `not_running`, which is correct.

## 6. Start the timer

```bash
sudo cp ~/05_scorer.service /etc/systemd/system/radiator-scorer.service
sudo cp ~/05_scorer.timer   /etc/systemd/system/radiator-scorer.timer
sudo nano /etc/systemd/system/radiator-scorer.service
#   fill in SUPABASE_URL and the SECRET key (sb_secret_...)
sudo chmod 600 /etc/systemd/system/radiator-scorer.service
sudo systemctl daemon-reload
sudo systemctl enable --now radiator-scorer.timer
```

Check that it runs every minute:

```bash
journalctl -u radiator-scorer -f
```

Each run prints one line, e.g.
`... apt1_living_room/threshold_rule=normal, .../z_score=normal, .../isolation_forest=normal`.
In Supabase, **Table Editor -> detections** fills with three rows per minute.

## 7. Show it in the interface

Add `dashboard/detections.js` to the page, as described at the top of that
file. It needs only the URL, the publishable key and the radiator id.

---

## Refitting after more data

After collecting more fault-free data, refit with a later baseline end and
the updated fault log (step 4), then restart nothing: the next run of the
timer loads the new file.

## For the demo

- The radiator must be heating: detection only judges windows with water
  flowing. Turn it up well in advance.
- Covering the radiator during heating was detected by the z-score after
  about 8 minutes on 12 December (the alert needs 5 minutes of persistent
  low cooling). Expect a few minutes of "Cooling low" before "Fault detected".
- The model was fitted on late-November data. December cooling runs lower,
  so watch for "Cooling low" on the z-score during normal operation before
  the demo; refitting on more recent fault-free data fixes it.
