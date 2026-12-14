# Data

## readings.csv

Measurements from the instrumented radiator, exported from Supabase and
corrected for the sensor swap described below. Columns:

| Column | Meaning |
|---|---|
| `time` | local Danish time, naive (Europe/Copenhagen) |
| `radiator_id` | `apartment_room` |
| `supply_c` | inlet pipe surface temperature, °C |
| `return_c` | outlet pipe surface temperature, °C |
| `room_c` | room air temperature, °C — null before 12 December |

`readings.csv` was rebuilt from the newest Supabase export and now runs to
13 December 19:53. It is identical to the earlier copy for every reading the
two have in common. `radiator_validation_input.csv` holds the same readings
with the columns `timestamp, radiator_id, T_supply, T_return`, which is the
format `Validate_On_Radiator_Data.py` reads.

Collection periods:

- **28 Nov – 1 Dec**: 71.6 h. Steady cooling 16.6 ± 2.4 °C.
- **8 Dec – 12 Dec**: includes two staged episodes and an accidental one.

### The sensor swap

Readings before 8 December were stored with supply and return reversed.
On a shared 1-Wire bus `getTempCByIndex()` orders devices by ROM address,
not by wiring order, so which probe is "supply" is arbitrary. The error
shows as a systematically negative `delta_t` and was corrected in the
database with a single UPDATE. The CSV here is already corrected.

## fault_log.csv

Annotated episodes, local time, to the minute.

| Episode | Note |
|---|---|
| 8 Dec 14:25–15:14, `radiator_covered` | thermostat at a normal setting, so the valve throttled during the episode and the supply fell |
| 12 Dec 12:20–14:25, `window_open` | accidental; the valve was shut for the first hour, so it is largely not assessable from pipe temperatures |
| 12 Dec 22:02–23:00, `radiator_covered` | thermostat held at maximum, so the supply stayed flat — the clean single-variable episode |

The 12 December start time is 22:02 rather than the 22:00 noted at the
time: cooling plateaued at 14.5 °C until 22:02 and then fell steadily at
0.8 °C every two minutes.
