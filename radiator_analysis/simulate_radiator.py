#!/usr/bin/env python3
"""
Radiator simulator with a thermal model, used to check which staged faults
are detectable BEFORE spending heating on them.

WHY THIS REPLACES THE EARLIER VERSION
The first simulator switched the supply between 48 C and 32 C. Real
measurements from the mounted probes show the inlet sitting at room
temperature (around 20.4 C) whenever the valve is shut, and jumping
sharply when it opens. That matters: if a closed valve looks like a cold
pipe, then a radiator somebody switched off looks like a radiator whose
thermostat is simply satisfied, and no detector can tell them apart from
supply and return alone.

MODEL
  room:     an RC model. Heat in from the radiator, heat out to outdoors.
  valve:    hysteresis thermostat on room temperature.
  supply:   rises toward the distribution temperature when the valve is
            open, decays toward room temperature when it is shut.
  return:   supply minus the design cooling while water flows; decays to
            room temperature with the radiator body when it does not.

Usage:
    python3 simulate_radiator.py
    python3 evaluate_windows.py --csv sim_readings.csv \\
        --faults sim_faults.csv --baseline-end "2026-11-14 00:00"
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)

START = pd.Timestamp("2026-11-10 00:00")
DAYS = 5
DT = 30.0                      # sampling interval, seconds

# --- physical constants (rough, but the shapes are what matter) --------
DIST_TEMP_DAY = 52.0           # distribution temperature at the riser
DIST_TEMP_NIGHT = 45.0         # night setback on the district heating side
DESIGN_COOLING = 16.0          # supply minus return with the valve open
TAU_HEAT = 3.0 * 60            # s, pipe warming when the valve opens
TAU_COOL = 20.0 * 60           # s, radiator body cooling when it shuts
SETPOINT = 21.0
DEADBAND = 0.15                # hysteresis half-width, degrees

# Room response, expressed as degrees per hour so the cycle period is
# readable from the numbers. Tuned so the valve cycles every 40 minutes or
# so, which is what a thermostatic radiator valve actually does; the first
# attempt at this model gave 3 to 10 hour cycles and was plainly wrong.
ROOM_GAIN = 0.055              # deg/h per degree of radiator-over-room
LOSS_GAIN = 0.047              # deg/h per degree of room-over-outdoor

# Staged episodes, all well under an hour, on the day after the baseline.
EPISODES = [
    ("2026-11-14 09:00", 45, "radiator_covered"),
    ("2026-11-14 11:30", 45, "thermostat_off"),
    ("2026-11-14 14:00", 60, "thermostat_max"),
    ("2026-11-14 17:00", 30, "window_open"),
]


def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    n = int(DAYS * 24 * 3600 / DT)
    t = pd.date_range(START, periods=n, freq=f"{int(DT)}s")

    hour = np.asarray(t.hour + t.minute / 60)
    night = (hour >= 23) | (hour < 6)
    dist = np.where(night, DIST_TEMP_NIGHT, DIST_TEMP_DAY)

    # Outdoor temperature: a plausible Danish late-November week.
    day_idx = np.arange(n) * DT / 86400
    outdoor = 4.0 + 3.0 * np.sin(2 * np.pi * (hour - 15) / 24) \
        - 1.5 * np.sin(2 * np.pi * day_idx / 5) + rng.normal(0, 0.3, n)

    # Episode masks
    ep_mask = {}
    log = []
    for start_s, dur, kind in EPISODES:
        s = pd.Timestamp(start_s)
        e = s + pd.Timedelta(minutes=dur)
        ep_mask[kind] = np.asarray((t >= s) & (t < e))
        log.append(("apt1_living_room", s, e, kind))

    supply = np.zeros(n)
    ret = np.zeros(n)
    room = np.zeros(n)

    supply[0] = ret[0] = room[0] = 20.4
    valve = False

    for i in range(1, n):
        covered = ep_mask["radiator_covered"][i]
        forced_off = ep_mask["thermostat_off"][i]
        forced_max = ep_mask["thermostat_max"][i]
        window = ep_mask["window_open"][i]

        # --- thermostat, with hysteresis -----------------------------
        # An open window chills the air at the thermostat head, so it sees
        # a colder room than the room average.
        sensed = room[i - 1] - (2.5 if window else 0.0)

        if forced_off:
            valve = False
        elif forced_max:
            valve = True
        elif sensed < SETPOINT - DEADBAND:
            valve = True
        elif sensed > SETPOINT + DEADBAND:
            valve = False

        # --- supply temperature --------------------------------------
        target = dist[i] if valve else room[i - 1]
        tau = TAU_HEAT if valve else TAU_COOL
        supply[i] = supply[i - 1] + (target - supply[i - 1]) * (DT / tau)

        # --- return temperature --------------------------------------
        if valve:
            # Covering the radiator traps the heat: the water leaves barely
            # cooler than it arrived.
            cooling = 4.0 if covered else DESIGN_COOLING
            ret[i] = supply[i] - cooling
        else:
            # No flow: the body coasts down toward the room with the pipe.
            ret[i] = ret[i - 1] + (room[i - 1] - ret[i - 1]) * (DT / TAU_COOL)

        # --- room temperature ----------------------------------------
        # A covered radiator still carries hot water but cannot deliver it
        # into the room, so its contribution is throttled.
        emit = (supply[i] + ret[i]) / 2 - room[i - 1]
        eff = 0.25 if covered else 1.0
        gain = ROOM_GAIN * eff * max(emit, 0.0)

        # An open window adds a large extra loss path.
        loss = LOSS_GAIN * (room[i - 1] - outdoor[i])
        if window:
            loss += 0.09 * (room[i - 1] - outdoor[i])

        # gain and loss are in degrees per hour.
        room[i] = room[i - 1] + (gain - loss) * (DT / 3600.0)

    # Sensor noise and quantisation. The DS18B20 resolves 0.0625 C at 12
    # bits, so values are snapped to that grid like the real thing.
    def quantise(x):
        return np.round((x + rng.normal(0, 0.08, n)) / 0.0625) * 0.0625

    df = pd.DataFrame({
        "time": t,
        "radiator_id": "apt1_living_room",
        "supply_c": quantise(supply).round(2),
        "return_c": quantise(ret).round(2),
        "room_c": quantise(room).round(2),
    })

    faults = pd.DataFrame(log, columns=["radiator_id", "start", "end", "fault_type"])
    return df, faults


if __name__ == "__main__":
    df, faults = run()
    df.to_csv("sim_readings.csv", index=False)
    faults.to_csv("sim_faults.csv", index=False)

    dt = df["supply_c"] - df["return_c"]
    hot = df["supply_c"] > 30
    print(f"Wrote sim_readings.csv ({len(df)} rows) and sim_faults.csv")
    print(f"supply range:      {df['supply_c'].min():.1f} - {df['supply_c'].max():.1f} C")
    print(f"room range:        {df['room_c'].min():.1f} - {df['room_c'].max():.1f} C")
    print(f"valve open (supply > 30 C): {hot.mean():.1%} of the time")
    print(f"cooling while hot: mean {dt[hot].mean():.1f} C, "
          f"p5 {dt[hot].quantile(.05):.1f}, p95 {dt[hot].quantile(.95):.1f}")
    print(f"cooling while cold: mean {dt[~hot].mean():.2f} C")
