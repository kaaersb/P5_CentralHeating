# Staged fault, runnable in under two hours

Goal: one annotated fault episode and a real detection result, today.

The condition is **radiator_covered**: a towel or blanket over the radiator.
Chosen because it is the only one of the four candidate conditions that is
both detectable from supply and return alone and free to run — the
thermostat head warms up and closes the valve, so the apartment uses *less*
heat than normal, not more.

---

## 0. Restart the node (5 min)

In the sketch:

```cpp
const bool SWAP_SENSORS = true;
```

Flash, open the serial monitor, confirm `cooling=` is **positive** and
roughly 15-18 C once the radiator is hot. If it is negative, the flag went
the wrong way.

## 1. Wait for a steady hot stretch (20-40 min)

The detector only judges windows where water is actually flowing and the
pipe is not mid-transition. Watch the serial monitor and wait until:

- supply is above 35 C, and
- it has been roughly flat for 10 minutes (changing by under 1 C).

In the November data the radiator held steady stretches of 6 to 9 hours, so
this should not take long once it is running. **Do not start the episode
during warm-up** — a rising pipe is excluded from scoring, so the first
minutes would be thrown away.

## 2. Note the time, then cover the radiator (45 min)

Write down the exact clock time to the minute. Drape a towel or blanket so
it covers the radiator panel **and** hangs over the front, including the
thermostat head.

Leave it for 45 minutes. Do not open windows, do not adjust the thermostat,
do not leave the room door open any differently than usual.

## 3. Uncover, note the time, wait 45 min (45 min)

Record the end time. Then leave the radiator alone for at least another 45
minutes so the baseline re-establishes before anything else happens.

## 4. Write the fault log (2 min)

`fault_log.csv`, local Danish time, to the minute:

```csv
radiator_id,start,end,fault_type
apt1_living_room,2026-12-08 14:05,2026-12-08 14:50,radiator_covered
```

## 5. Export and evaluate (5 min)

```bash
export SUPABASE_URL=https://YOUR-PROJECT-REF.supabase.co
export SUPABASE_KEY=sb_publishable_...

python3 06_evaluate_windows.py \
    --baseline-end "2026-12-08 14:00" \
    --faults fault_log.csv
```

`--baseline-end` must be the moment **before** you covered the radiator.
Everything earlier is treated as fault-free and used to learn normal
behaviour; the episode is scored against it.

---

## What to expect

Cooling should fall from roughly 17 C toward 4-6 C while the supply stays
hot. On a spliced version of this fault in the November data the Isolation
Forest caught it about 7 minutes in and covered 76 of 90 windows.

Two things that would count as useful results rather than failures:

- **The fault is detected.** Report the delay and the coverage.
- **The fault is not detected.** Then compare the measured cooling during
  the episode against the baseline. If cooling barely moved, the towel did
  not block enough heat, which is a protocol problem, not a model problem.
  If cooling collapsed but no alert fired, that is a genuine negative
  result about the detector and worth reporting as one.

## If something goes wrong

- **`cooling=` negative** → `SWAP_SENSORS` is the wrong way round.
- **`[sensor] bad reading`** → one probe lost contact. Reseat the terminals.
- **`NOT ASSESSABLE: no flowing windows`** → the valve shut during the
  episode, so there was nothing to judge. This is expected if the room was
  already warm enough. Retry when the radiator is running.
- **No rows arriving in Supabase** → check `journalctl -u radiator-bridge -f`
  on the VM.
