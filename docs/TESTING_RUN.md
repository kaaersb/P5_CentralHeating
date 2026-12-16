# Getting the numbers for Chapter 7

Do these in order. Total time: about 20 minutes plus the LSTM training.

## 1. Fault log (on your Mac)
Open `data/fault_log.csv`. If you staged anything after 12 Dec 23:00, add one line per
condition (start and end to the minute, Danish time). Do NOT change the three lines
that are there.

## 2. Fetch the latest data (on your Mac, PyCharm)
Right-click `update_data.py` -> Run. It asks for:
- SUPABASE_URL: https://wmaugrvisbgfthtklhpo.supabase.co
- SUPABASE_KEY: the PUBLISHABLE key (sb_publishable_...). Never the secret key.

It overwrites `data/readings.csv` and `data/radiator_validation_input.csv`, and writes
`results/system_test.txt` and `results/live_scoring.txt`.

## 3. Radiator analysis (on your Mac, PyCharm)
Right-click `run_radiator_analysis.py` -> Run. Leave BASELINE_END as it is
("2026-12-12 22:02"): it must match the model the live scorer is running.
Check that step 2 (LSTM) says OK and not SKIPPED.

## 4. Classifier on the new radiator days (terminal in PyCharm)
    python run_building_analysis.py --only validate
(Only the last step. It needs the model trained earlier in building_analysis/Models/.)

## 5. Integration tests (on the VM)
From your Mac, in the project folder:
    scp -i ~/.ssh/distri tests/integration_tests.sh ubuntu@130.225.39.104:~/p5/
Then on the VM:
    cd ~/p5 && sudo bash integration_tests.sh | tee integration_results.txt
Paste the output into the chat (it contains no passwords or keys).

## 6. Send back
Zip the `results/` folder and attach it, together with the integration test output.
