# Traffic Digital Twin: Falsified-Data Detection and Hardware Prototype

Code, firmware, raw results and figures for

> Physical-Plausibility Features for Detecting Falsified Telemetry in Traffic
> Digital Twins: Adversarial Evaluation and a Low-Cost Hardware Testbed

Archived on Zenodo: https://doi.org/10.5281/zenodo.23576814 (all versions,
resolves to the latest); version 1.2.0: https://doi.org/10.5281/zenodo.24973570;
version 1.1.0: https://doi.org/10.5281/zenodo.24665320.

A traffic digital twin acts on telemetry from vehicles and roadside devices.
A compromised device keeps valid credentials, so its falsified readings pass
authentication. The Showcase evaluates which detector design holds up against
an adaptive attacker and against attacks never seen in training, runs the
pipeline on a bench hardware prototype, and measures the cost of
post-quantum protection on two microcontrollers. This repository contains the
code, firmware, raw results and figures behind every number in the Showcase.

Version 1.1.0 adds new experiments and their results; section 4 lists them
under "Results added in version 1.1.0". Version 1.2.0 adds the experiments of
the second revision (attacker audit on independent streams, response to
compromised devices, signal control, roadside corroboration, message tags and
a post-quantum session key on the bench); section 4 lists them under "Results
added in version 1.2.0".

## Contents

1. Key results and where they come from
2. Repository layout
3. Environment
4. Reproducing the results (four levels)
5. Showcase tables and figures mapped to files
6. Showcase sections mapped to commands
7. Notes on the hardware data
8. Known limitations
9. Data and licences
10. Citation and licence

## 1. Key results and where they come from

| Result | Value | File |
|---|---|---|
| Hybrid+ worst-case F1, all ten attack families, seeds 4 to 13 | 0.478 | results/ml/hybrid-plus-\*.json |
| Hybrid+ on held-out seeds 14 to 23 | 0.474; beats the plain hybrid in 30 of 30 units (+0.025) | results/ml/hybrid-plus-confirm-\*.json |
| Loss when a whole attack category is withheld | forest 14%, forest with plausibility features 11%, Hybrid+ 9% | results/ml/leave-category-out-\*.json |
| VeReMi Extension F1, thresholds set on training data (seen, unseen type, unseen category) | Hybrid+ 0.796, 0.767, 0.756 | results/ml/veremi-benchmark.json |
| Kalman chi-squared test under adaptive attack | 0.162 | results/ml/sota-\*.json |
| Live bench runs: rehearsed attacks detected | congestion spoof 83% and 88%, clear-road spoof 100% | results/hardware/live_2.csv, live_3.csv |
| Live bench runs: benign false alarms per message | 4.7% and 3.1% | results/hardware/live_2.csv, live_3.csv |
| VeReMi Extension F1 at equal false-alarm rates (seen, unseen type, unseen category) | Hybrid+ 0.817, 0.777, 0.762; forest with plausibility features 0.817, 0.777, 0.755 | results/ml/veremi-equal-fpr.json |
| Attacks from the VeReMi Extension/F2MD catalogue, never trained on | forest with plausibility features 0.475, Hybrid+ 0.416 | results/ml/f2md-heldout.json |
| Twin one-step speed error (window twin; Kalman twin) | 10.1 to 10.6 km/h; 2.0 to 4.6 km/h | results/ml/revision-twin-accuracy.json |
| Replayed bench runs (25 in each direction): benign false alarms per message | 3.8% and 5.1% | results/hardware/revision-bench-replay.json |
| Ascon-AEAD128 as a MAC on the ATmega2560 (emulator), 64-byte message | 2.9 ms | results/hardware/mac_avr_emulated.json |
| ECDSA-P256 signing on the ATmega2560 | 4.69 s | results/hardware/crypto_mega.txt |
| ESP32: HMAC-SHA256, ML-KEM-768 keygen/encaps/decaps | 0.14 ms; 8.9, 10.3, 12.3 ms | results/hardware/crypto_esp32.txt |
| ESP32: ML-DSA-65 signing | mean 86 ms; 26.7% of 1,000 signatures exceed 100 ms | results/hardware/crypto_esp32.txt |
| Laptop: post-quantum suite compared with the classical suite (median of 5,000 runs) | signing 14 times, verification 1.7 times, key establishment 2 times as slow; each median below 0.5 ms | results/crypto/host-crypto-cost.json |
| Attacker audit, 26 independent streams: plausibility forest F1 over all 15 families (planned, surrogate, informed attacker) | 0.497, 0.260, 0.082 | results/ml/attacker-audit.json |
| Live bench runs with message tags (three runs): benign false alarms; congestion spoof detected; clear-road spoof detected; identity spoofs refused | 0.66% (15 of 2,274); 86% (640 of 742); 737 of 737; 739 of 739 | results/hardware/live_mac_2.csv to live_mac_4.csv, live-mac-runs.json |
| Ascon-AEAD128 as a MAC on the ATmega2560 board, 64-byte message (AVR assembly; reference C) | 3.0 ms; 11.0 ms | results/hardware/mac_avr_board.txt |
| ESP32 session key set-up, 100 runs: ML-KEM-768 encapsulation, ML-DSA-65 signing, whole set-up (medians) | 10.3 ms, 74.9 ms, 1.07 s | results/hardware/pq_handshake_esp32_devkit.jsonl |

## 2. Repository layout

| Path | Contents |
|---|---|
| src/smart_city_security/ | Python package: twin, detectors, attacks, evaluation, hardware bridge |
| tests/ | Unit and integration tests (388) |
| scripts/ | One script per experiment (run_*.sh), version 1.1.0 analyses (revision_*.py, veremi_equal_fpr.py), version 1.2.0 analyses (round2_*.py and the scripts in section 4), result checks, live-run analysis, figure scripts |
| firmware/ | sensor_node (bench node), sensor_node_mac (bench node with message tags, ascon-c included), pq_session_esp32 (ESP32 that sets up a post-quantum session key, PQClean included), crypto_bench (ATmega2560), crypto_bench_esp32 (ESP32, PQClean), mac_bench_emulated (lightweight MACs in the avr8js emulator), module_check |
| configs/ | Run configurations; bench_node_keys.example.json and bench_node_pq.example.json show the format of the bench key files, which are not committed |
| results/ml/ | Raw JSON output of every experiment in the Showcase; attacker_audit_units/, attacker_audit_matched_units/ and sequence_variants_units/ hold the per-stream files of the attacker audit |
| results/crypto/ | Host timings of the classical and post-quantum suites, link budget |
| results/hardware/ | Bench recordings, live-run logs (with every received line for the tagged runs), bench replays, crypto timings (boards and emulator) |
| docs/ | Full experiment log (experiment6_avds.md), hardware results (hardware_testbed.md), wiring, pre-registration of the version 1.2.0 experiments (preregistration_round2.md), figures and bench photos |
| data/processed/ | Small samples of each dataset in the project's telemetry schema |

## 3. Environment

The results were produced on Windows 10 (4-core Intel i5-8365U laptop) with
Python 3.14.4, scikit-learn 1.9.0 and NumPy 2.5.3. Any Python 3.11 or newer
works. For the exact package versions use the lock file.

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements-lock.txt
    pip install -e ".[dev,sumo]"

On Windows activate the environment with .venv\Scripts\activate. The pqc
extra (pip install -e ".[pqc]") adds the liboqs post-quantum backend and
needs a liboqs installation with OQS_INSTALL_PATH set; it is only used for
the host-side post-quantum timings. The hardware extra
(pip install -e ".[hardware]") adds pyserial for the bench node.

## 4. Reproducing the results

### Level 1: quick check, no downloads (about 5 minutes)

    pytest -q
    python scripts/make_v2_figures.py
    python scripts/make_system_figure.py
    python scripts/make_breadboard_figure.py
    python scripts/make_wiring_schematic.py
    python scripts/make_prototype_figures.py
    python scripts/analyse_live_run.py results/hardware/live_2.csv

Expected: all 388 tests pass (on Windows one file-permission test is skipped, and without PyTorch three tests of the sequence models); Figures 5 to 7 are redrawn from results/ml/ and
Figures 1 to 4 from the scripts and the bench photos, all at 600 dpi into
docs/figures/; the live-run analysis prints 83.0% detection of the
congestion spoof, 100% of the clear-road spoof and a 4.7% benign
false-alarm rate.

### Level 2: rerun one experiment end to end, no downloads (about 10 minutes)

The SUMO data are generated locally and are bit-identical to the data used in
the showcase. Hybrid+ is then rerun for one seed and compared with the
committed result.

    export SCS_DATA_DIR=./datasets
    python -m smart_city_security.integration.sumo_scenario --out-dir datasets/sumo --out-csv datasets/sumo/sumo_fcd_full.csv --duration 2400 --vehicles-per-hour 1100
    python -m smart_city_security.integration.hybrid_plus --datasets sumo --seeds 4 --jobs 4 --output rerun-hybrid-plus-sumo.json
    python scripts/check_reproduction.py rerun-hybrid-plus-sumo.json results/ml/hybrid-plus-sumo.json

Expected: the SUMO file has 39,629 rows (MD5 da52128841131b345da69167fa91d972);
the Hybrid+ run takes about 7 minutes on 4 workers; the check prints
"units 1, values compared 80, mismatched 0". On Windows PowerShell set the
variable with $env:SCS_DATA_DIR = "./datasets".

The same check works for any other experiment: rerun it with fewer seeds and
compare the output with the committed file.

### Level 3: full reproduction (several days on a 4-core laptop)

Download the datasets (section 9), point SCS_DATA_DIR at them, then run the
scripts listed in section 6. Each script writes to results/ml/ and logs to
SCS_DATA_DIR/logs, and runs on JOBS parallel workers (default 4). All runs
use seeds 4 to 13 (confirmation runs: 14 to 23) and are deterministic for a
given seed.

### Results added in version 1.1.0

| Result | Command | Output |
|---|---|---|
| Results per source and paired effect sizes | python scripts/revision_tables_v1_1.py | results/ml/revision-per-source.json |
| Bench confidence intervals and 50 replayed runs | python scripts/revision_bench_replay.py | results/hardware/revision-bench-replay.json |
| One-step prediction error of the window and Kalman twins | python scripts/revision_twin_accuracy_v1_1.py | results/ml/revision-twin-accuracy.json |
| Data sizes, plausibility features on the bench and on the roads | python scripts/revision_bench_features.py | results/ml/revision-bench-features.json |
| VeReMi Extension at equal false-alarm rates | python scripts/veremi_equal_fpr.py | results/ml/veremi-equal-fpr.json |
| Attacks from the VeReMi Extension/F2MD catalogue | python -m smart_city_security.integration.hybrid_plus (command below) | results/ml/f2md-heldout.json |
| Lightweight MACs on the ATmega2560 | see level 4 | results/hardware/mac_avr_emulated.json |
| System flow chart, revised | python scripts/make_system_figure_v2.py | docs/figures/fig1_system_v2.png |

The first two need no downloads; the others need SCS_DATA_DIR as in level 3.
The catalogue attacks are run with:

    python -m smart_city_security.integration.hybrid_plus --datasets sumo ngsim pneuma --detectors hybrid_plus hybrid forest forest_plus lof plausibility_knn --attacks const_speed random_speed const_pos random_pos_offset eventual_stop --jobs 4 --output results/ml/f2md-heldout.json

revision_tables_v1_1.py and revision_twin_accuracy_v1_1.py run in under a
minute; revision_bench_replay.py trains and scores the bench detector 50 times
and takes about 35 minutes on a 4-core laptop. All three reproduce the
committed files exactly. In version 1.1.0 the two _v1_1 scripts were called
revision_tables.py and revision_twin_accuracy.py; in version 1.2.0 those names
belong to the second-revision versions (next section).

### Results added in version 1.2.0

The experiments of the second revision run on 26 streams that share no
traffic (10 SUMO, 6 NGSIM, 10 pNEUMA; evaluation/independent_streams.py) and
need SCS_DATA_DIR as in level 3. The rows marked "no downloads" only read
committed files and take seconds to minutes. The LSTM and the transformer need
PyTorch (pip install torch; version 2.15.0 on the laptop, some of their units
ran on a Kaggle GPU). The signal and corroboration experiments need SUMO (the
sumo extra). docs/preregistration_round2.md holds the pre-registration of five
of these analyses (fused forest and LSTM, second surrogate, sensor coverage,
twin residuals as features, matched false-alarm rate); each part is dated and
was written before its results were seen, and its one addendum states what had
been seen when it was written.

| Result | Command | Output |
|---|---|---|
| Attacker audit: every detector against planned, surrogate and informed attackers and against compromised devices, one file per stream and detector | python -m smart_city_security.integration.attacker_audit --jobs 4 --units results/ml/attacker_audit_units; add --detectors forest_plus_no_twin forest_lstm forest_transformer for the ablation and the fused detectors | results/ml/attacker_audit_units/ |
| Attacks planned on a second surrogate, a supervised forest | python -m smart_city_security.integration.attacker_audit --surrogate forest --detectors forest_plus forest hybrid_plus plus_motion lstm transformer forest_lstm forest_transformer forest_plus_no_twin --units results/ml/attacker_audit_units | \*_surrogate-forest.json in the same folder |
| Every detector at a realised 5% false-alarm rate (sensitivity analysis) | python -m smart_city_security.integration.attacker_audit --matched --detectors forest_plus hybrid_plus forest forest_plus_no_twin plus_motion lstm transformer hardened plus_kalman forest_plus_no_occupancy --units results/ml/attacker_audit_matched_units | results/ml/attacker_audit_matched_units/ |
| Width and window of the LSTM and the transformer (six streams) | python -m smart_city_security.integration.attacker_audit --streams sumo-1 sumo-6 ngsim-1 ngsim-3 pneuma-1 pneuma-6 --detectors lstm_w32 lstm_w128 lstm_s4 lstm_s16 transformer_w32 transformer_w128 transformer_s4 transformer_s16 --units results/ml/sequence_variants_units | results/ml/sequence_variants_units/ |
| Summaries of the audit (no downloads) | python scripts/revision_audit_summary.py --units results/ml/attacker_audit_units --output results/ml/attacker-audit.json, and the same with attacker_audit_matched_units and attacker-audit-matched.json | results/ml/attacker-audit.json, attacker-audit-matched.json |
| Tables of the audit (no downloads) | python scripts/revision_tables.py results/ml/attacker-audit.json audit_tables.tex; python scripts/round2_matched_table.py; python scripts/round2_sequence_variants.py | LaTeX rows, printed |
| Fused forest and LSTM, second surrogate, twin residuals as features (no downloads) | python scripts/round2_unit_comparisons.py | printed |
| One-step prediction error of the twins on the 26 streams, with the calibrated twin | python scripts/revision_twin_accuracy.py | results/ml/revision-twin-accuracy-round2.json |
| Evaluation pitfalls on clean NGSIM streams | python scripts/revision_pitfalls_clean.py --jobs 4, then python scripts/round2_pitfalls_stats.py (no downloads) | results/ml/pitfalls-clean-ngsim.json |
| Plausibility features on the separated NGSIM recordings and on the tagged bench runs | python scripts/round2_bench_features.py | results/ml/revision-features-round2.json |
| VeReMi Extension: sender overlap between training and test | python scripts/veremi_sender_check.py --root PATH_TO_VEREMI | results/ml/veremi-sender-check.json |
| Do false alarms come in bursts, on recorded traffic and in the simulated fleet? | python scripts/fleet_alarm_clustering.py | results/ml/fleet-alarm-clustering.json |
| Response to compromised devices (one-hour fleet simulations; seed 1 trains, 2 to 4 calibrate, 7 to 16 test) | python -m smart_city_security.integration.fleet_scenario --seeds 1 2 3 4 7 8 9 10 11 12 13 14 15 16; python -m smart_city_security.integration.response_scores --seeds 2 3 4 7 8 9 10 11 12 13 14 15 16 --jobs 3; the same with --seeds 7 8 9 10 11 12 13 14 15 16 --disturbed; python -m smart_city_security.integration.response_experiment --test-seeds 7 8 9 10 11 12 13 14 15 16 --evasive-seeds 7 8 9 10 11 --jobs 3 | results/ml/response-policies.json |
| The same response with the plausibility forest | the three response commands above with SCS_RESPONSE_DETECTOR=forest_plus and --output results/ml/response-policies-forest.json for the last | results/ml/response-policies-forest.json |
| Compromised vehicles whose lies agree with each other, and two road checks | python -m smart_city_security.integration.consistent_attack --test-seeds 7 8 9 10 11 12 13 14 15 16 --jobs 3 | results/ml/consistent-attack.json |
| Signal control that follows the twin, with and without lies and responses | python -m smart_city_security.integration.signal_experiment --runs 10 --jobs 3; with SCS_RESPONSE_DETECTOR=forest_plus and --output results/ml/signal-response-forest.json for the plausibility forest | results/ml/signal-response.json, signal-response-forest.json |
| Weaker lies at the signals | python -m smart_city_security.integration.signal_experiment --runs 10 --jobs 3 --defended 40 --policies count-graduated cusum-graduated --strengths 0.25 0.5 --output results/ml/signal-weaker.json, and with SCS_RESPONSE_DETECTOR=forest_plus --output results/ml/signal-weaker-forest.json | results/ml/signal-weaker.json, signal-weaker-forest.json |
| Roadside speed sensors on half, a quarter and all of the roads | SCS_RESPONSE_DETECTOR=forest_plus python -m smart_city_security.integration.corroboration_experiment --jobs 4, then the same with --coverage | results/ml/signal-corroboration.json, signal-corroboration-coverage.json |
| Tables of the signal and corroboration experiments (no downloads) | python scripts/round2_signal_tables.py | LaTeX rows, printed |
| Bench: eleven attack types the detector was not trained on, 25 replays in each direction (no downloads) | python scripts/revision_bench_unrehearsed.py --repeats 25 | results/hardware/revision-bench-unrehearsed.json |
| Bench: live runs with message tags (no downloads) | python scripts/round2_live_runs.py | results/hardware/live-mac-runs.json |
| Bench: live run with a post-quantum session key (no downloads) | python scripts/round2_live_pq_run.py --keys configs/bench_node_keys.json | results/hardware/live-pq-run.json |
| Bench: recorded lines replayed, altered and relabelled (needs the bench keys) | python scripts/round2_tag_checks.py --keys configs/bench_node_keys.json | results/hardware/tag-checks.json |
| Post-quantum message sizes as time on IoT and cellular links (lower bound) | python -m smart_city_security.evaluation.link_budget | results/crypto/link-budget.json |
| System flow chart and pitfalls figure, redrawn | python scripts/make_system_figure_v3.py; python scripts/make_pitfalls_figure_r2.py | docs/figures/fig1_system_v3.png, fig3_pitfalls_r2.png |

The audit writes one file per stream and detector and skips files that
exist, so it can be stopped and started again; with --units pointing to an
empty folder it recomputes everything. The committed units took about 118
worker-hours without the sequence models (about 30 hours on 4 workers) and
about 67 more for them, partly on a GPU. revision_audit_summary.py
reproduces attacker-audit.json and attacker-audit-matched.json exactly from
the committed unit files, and the round2_*.py analyses reproduce the numbers
in the Showcase. results/ml/signal-demand-pilot.json is a pilot run that only
chose the traffic demand of the signal experiment.

### Level 4: hardware

All parts come from a standard Arduino starter kit. Single-unit retail
prices, October 2026 (Table 1 of the Showcase):

| Part | Role | Price (USD) |
|---|---|---|
| ATmega2560 board (Elegoo Mega 2560 R3, with USB cable) | node controller | 19.99 |
| HC-SR04 ultrasonic ranger | position and speed | 4.24 |
| Photoresistor (GL5528) | occupancy (shadow gate) | 0.35 |
| Red and green 5 mm LEDs with two 220 ohm resistors | verdict indicators | 0.53 |
| Active buzzer (5 V) | alarm | 0.95 |
| Breadboard (830 points) | connections | 8.75 |
| Jumper wires (120 piece kit) | connections | 11.74 |
| Sensor node, total | | 46.55 |
| ESP32 board (DFRobot FireBeetle 2 ESP32-E) | cryptographic timing only | about 12 |

Pins: HC-SR04 Trig D10, Echo D9; photoresistor between A0 and GND (the
internal pull-up on A0 is enabled in code); red LED D13 and green LED D12,
each through 220 ohm; buzzer D6. The breadboard layout and the real build
are in docs/figures/fig_breadboard.png, the circuit schematic in
docs/figures/fig_wiring.png and the step by step wiring in
docs/hardware_wiring.md.

![Breadboard layout and the assembled node](docs/figures/fig_breadboard.png)

Firmware is built with arduino-cli: Arduino AVR core 1.8.8 for the
ATmega2560, Espressif ESP32 core 3.3.12 (board firebeetle32) for the ESP32.
The ATmega2560 sketches use the RTClib, MFRC522, Keypad, LiquidCrystal,
micro-ecc and Crypto libraries.

Bench node and live detection. Upload firmware/sensor_node, then record
benign traffic by moving an object along the bench track, train the model,
and run a live session with scheduled attacks (codes: 0 none, 1 congestion
spoof, 2 clear-road spoof, 4 identity spoof; durations in seconds):

    python -m smart_city_security.hardware.serial_bridge record --port COM8 --csv my_recording.csv --seconds 180
    python -m smart_city_security.hardware.serial_bridge fit --csv my_recording.csv --clock millis --model model.pkl
    python -m smart_city_security.hardware.serial_bridge live --port COM8 --clock millis --model model.pkl --schedule 0:30,1:30,0:30,2:30,0:30,4:30 --log my_live.csv
    python scripts/analyse_live_run.py my_live.csv

To reproduce the Showcase's model exactly, train on
results/hardware/recording_occ.csv instead of a new recording.

Security note: the bench device key used for the live runs of version 1.2.0 was committed to this repository and archived on Zenodo by mistake. That key is revoked and must not be reused; the sketch now holds a placeholder. The recorded logs stay valid as records of the runs, but their message tags can no longer be taken as proof of origin.

Bench node with message tags (version 1.2.0). firmware/sensor_node_mac is the
same node with an Ascon-AEAD128 tag, a boot counter in EEPROM and a message
counter on every line; the ascon-c code it needs is in its src/ascon folder.
Copy configs/bench_node_keys.example.json to configs/bench_node_keys.json and
enter the key you put in DEVICE_KEY of the sketch as the key of A1 (create your own random 16-byte key; the sketch holds a zero placeholder); B1 is a
registered neighbour with any other key. Then:

    python -m smart_city_security.hardware.serial_bridge fit --csv results/hardware/recording_occ.csv --clock millis --model model.pkl
    python -m smart_city_security.hardware.serial_bridge live --port COM4 --clock millis --model model.pkl --keys configs/bench_node_keys.json --schedule 0:30,1:30,0:30,2:30,0:30,4:30 --log my_live_mac.csv --raw my_live_mac_raw.txt
    python scripts/analyse_live_run.py my_live_mac.csv

Each line is checked before it reaches the detector; a line whose tag does not
verify under the claimed device's key, from an unknown device or with an old
(session, counter) pair is refused and logged with the reason. The identity
spoof claims the device FAKE; with #define SPOOF_ID "B1" at the top of the
sketch it claims the registered neighbour B1 instead (run live_mac_4).

Post-quantum session key. A second ESP32 (an ESP32-WROOM-32 DevKit, fqbn
esp32:esp32:esp32) runs firmware/pq_session_esp32 and is wired from TX2
(GPIO17) to RX1 of the Mega (pin 19), with a common GND; the Mega runs
sensor_node_mac with #define SESSION_KEY_UART at the top of the sketch. The
ESP32 makes its ML-DSA-65 key pair once; register its public key, time the
set-up, then run the node with a fresh session key:

    python -m smart_city_security.hardware.pq_session provision --port COM7 --device A1
    python -m smart_city_security.hardware.pq_session test --port COM7 --device A1 --runs 100
    python -m smart_city_security.hardware.serial_bridge live --port COM4 --pq-port COM7 --device A1 --clock millis --model model.pkl --keys configs/bench_node_keys.json --state my_state.json --schedule 0:30,1:30,0:30,2:30,0:30,4:30 --log my_live_pq.csv --raw my_live_pq_raw.txt

The registry (configs/bench_node_pq.json, format in
bench_node_pq.example.json) holds public keys only; the private key never
leaves the ESP32. The handshake's times are written next to the log
(my_live_pq.session.json).

Crypto benchmarks. Upload firmware/crypto_bench (ATmega2560) or
firmware/crypto_bench_esp32 (ESP32) and read the serial output at 115200
baud. The ESP32 prints CPU cycles: milliseconds = cycles / 240000. Both
sketches time only successful operations; a failed one is printed as FAIL or
SKIP and counted in the last line, which must read "failures 0". The committed
timings were recorded with the earlier version of the sketches, see section 7.

Host timings of both suites (needs the pqc extra; run on an idle machine):

    python scripts/host_crypto_cost.py --output my-host-crypto-cost.json

Lightweight MACs on the ATmega2560, in the cycle-accurate avr8js emulator
(no board needed). firmware/mac_bench_emulated/macs uses the rweather Crypto
library 0.4.0 (operation ids 1 SHA-256, 2 HMAC-SHA256, 3 keyed BLAKE2s,
4 AES-128-CMAC). For firmware/mac_bench_emulated/ascon_mac (id 5) copy the
source files of crypto_aead/asconaead128/avr (or ref) from ascon-c 1.3.0
(https://github.com/ascon/ascon-c) into that folder. Then compile with Arduino
AVR core 1.8.8 and run each hex in the emulator; it prints cycles and
milliseconds per operation, averaged over 50 runs:

    npm install avr8js@0.20.1
    arduino-cli compile --fqbn arduino:avr:mega --output-dir build/macs firmware/mac_bench_emulated/macs
    node firmware/mac_bench_emulated/run_avr8js.js build/macs/macs.ino.hex 50
    arduino-cli compile --fqbn arduino:avr:mega --output-dir build/ascon firmware/mac_bench_emulated/ascon_mac
    node firmware/mac_bench_emulated/run_avr8js.js build/ascon/ascon_mac.ino.hex 50

The emulator reproduces the board's SHA-256 and HMAC-SHA256 times within
0.6% (results/hardware/crypto_mega.txt).

## 5. Showcase tables and figures mapped to files

| Showcase | Source files in results/ |
|---|---|
| Table 1 (parts and prices) | section 4, level 4 of this file |
| Table 2 (attack families and categories withheld) | ml/leave-one-out-\*.json, ml/leave-category-out-\*.json |
| Table 3 (hybrid on known and novel families) | ml/hybrid-\*.json, ml/hybrid-novel2-\*.json, ml/novel-rf-\*.json, ml/novel-unsup-\*.json |
| Table 4 (established baselines and Hybrid+) | ml/sota-\*.json, ml/hybrid-plus-\*.json, ml/hybrid-\*.json |
| Table 5 (held-out seeds 14 to 23) | ml/hybrid-plus-confirm-\*.json |
| Table 6 (VeReMi Extension) | ml/veremi-benchmark.json |
| Table 7 (operating points) | ml/alarm-tradeoff-\*.json, ml/plus-tradeoff-\*.json, ml/plus-episodes-\*.json |
| Table 8 (network impairment) | ml/hybrid-network-\*.json, ml/plus-network-\*.json |
| Table 9 (cryptographic cost) | hardware/crypto_mega.txt, hardware/crypto_esp32.txt |
| Table 10 (live bench runs) | hardware/live_2.csv (run 1), hardware/live_3.csv (run 2) |
| Figure 1 (system flow chart) | drawn by scripts/make_system_figure.py |
| Figure 2 (breadboard layout and assembled node) | drawn by scripts/make_breadboard_figure.py from docs/figures/photos/bench_daylight.jpg |
| Figure 3 (circuit schematic) | drawn by scripts/make_wiring_schematic.py |
| Figure 4 (live run during an attack) | drawn by scripts/make_prototype_figures.py from docs/figures/photos/bench_attack_esp32.jpg |
| Figure 5 (detectors) | ml/sota-\*, ml/hybrid-\*, ml/hybrid-confirm-\*, ml/hybrid-novel2-\*, ml/hybrid-plus-\*, ml/hybrid-plus-confirm-\* |
| Figure 6 (evaluation pitfalls) | ml/network-\*.json (panel a), ml/supervised-\*.json and ml/supervised-grid-\*.json (panel b) |
| Figure 7 (alarm trade-off) | ml/alarm-tradeoff-\*.json |

The figure files keep their working names: Figure 5 is fig5_detectors.png,
Figure 6 is fig7_pitfalls.png and Figure 7 is fig6_alarm_tradeoff.png.

The asterisk stands for the three sources: sumo, ngsim and pneuma.
docs/experiment6_avds.md gives the full tables per source and seed.

## 6. Showcase sections mapped to commands

| Showcase section | Command | Output in results/ml/ |
|---|---|---|
| 4.1 and 4.6 Supervised vs unsupervised, divergence | bash scripts/run_avds4.sh, run_avds_replace.sh, run_avds_kalman.sh | avds4-\*.json |
| 4.2 Leave one family or category out | bash scripts/run_leave_one_out.sh, run_leave_category_out.sh | leave-one-out-\*.json, leave-category-out-\*.json |
| 4.2 Rehearsal composition | bash scripts/run_rehearsal_composition.sh | composition-\*.json |
| 4.2 pNEUMA occupancy check | bash scripts/run_coupled_check.sh | coupled-check-pneuma.json |
| 4.3 Hybrid on novel attacks | bash scripts/run_novel_attacks.sh, run_hybrid_followups.sh | novel-\*.json, hybrid-\*.json |
| 4.4 Baselines and Hybrid+ | python -m smart_city_security.integration.sota_baselines, bash scripts/run_hybrid_plus.sh | sota-\*.json, hybrid-plus-\*.json |
| 4.5 VeReMi Extension | python -m smart_city_security.integration.veremi_benchmark --root PATH_TO_VEREMI | veremi-benchmark.json |
| 4.7 Gradient masking | bash scripts/run_grid_attacker.sh | supervised-grid-\*.json |
| 4.8 and 4.9 Episodes, trade-off, network, poisoning | bash scripts/run_hybrid_plus_followups.sh, run_network_impairment.sh, run_avds_poisoning.sh | plus-\*.json, network-\*.json |
| 4.10 Link budget | python -m smart_city_security.evaluation.link_budget | printed table |
| 3.6 and 4.11 Hardware prototype | see section 4, level 4 | results/hardware/ |

## 7. Notes on the hardware data

- benign_1.csv to benign_4.csv are four three-minute recordings (6,077
  messages, joined in recording.csv). In sessions 1 and 2 the shadow gate's
  threshold was set too high and recorded no occupancy, so the model is
  trained on sessions 3 and 4 only (recording_occ.csv, 3,088 messages).
- live_1.csv is kept for transparency but is not used: during that run the
  firmware held its clock in a 32-bit float, which rounds an epoch time to
  128 s steps, so message times were wrong. The firmware was fixed (an
  unsigned integer clock) and old recordings are read with --clock millis,
  which stamps readings from the board's millisecond counter.
- live_2.csv and live_3.csv are the two runs reported in Table 10. Each line
  is message id, ground-truth attack code, alarm (0 or 1) and host scoring
  time in ms.
- In live_1.csv to live_3.csv the bench link is USB serial without
  cryptography; the cryptographic costs were measured separately on the
  boards (Table 9). From version 1.2.0 the node tags every line (below).
- live_mac_2.csv to live_mac_4.csv are three runs of the tagged node
  (runs 3 to 5 of the Showcase) and live_pq_1.csv the run with a post-quantum
  session key (run 6, still object); the *_raw.txt files hold every line
  received, with session, counter and tag. live_mac_1.csv is not used: a
  loose supply wire of the ultrasonic sensor froze the measured distance at
  2 to 5 cm. The bench keys are not committed; the raw logs contain no keys.
- The firmware's reporting period is 100 ms, but the recorded intervals have
  a median of 114 to 125 ms (about 8.4 messages per second). benign_3.csv
  contains one backward jump of the node's clock (53.6 s).
- crypto_mega.txt and crypto_esp32.txt were recorded with the sketches of
  version 1.1.0, which did not check every return value and timed the random
  64-byte message together with each ML-DSA-65 signature. The last signature
  verified in 200 of 200 (ECDSA, ESP32) and 1,000 of 1,000 (ML-DSA-65) runs
  and all 1,000 ML-KEM-768 secrets matched. The current sketches check every
  call and generate the message before the timer starts; they compile, but the
  boards have not been measured again.
- The trained model (model.pkl) is not committed; the fit command above
  regenerates it.

## 8. Known limitations

- pNEUMA position is the distance from the session origin, modulo 1,000 m,
  not the path travelled; this affects the movement-consistency feature on
  pNEUMA.
- The bench prototype is one node with a hand-moved object; it shows that the
  pipeline runs on real sensors and timing, not a field evaluation.
- On VeReMi Extension, thresholds set on training data give realised benign
  false-positive rates of 0.09 to 0.12 for the forest-based detectors on
  test; veremi_equal_fpr.py re-sets every threshold on an unused slice, which
  brings all detectors to 0.043 to 0.052.
- The ten attack families were designed by the authors; the withholding
  protocols, the VeReMi benchmark and the catalogue attacks reduce but do not
  remove this concern. The catalogue attacks take their mechanisms from an
  external catalogue, but their magnitudes were set by the authors.
- The adaptive attacker of version 1.1.0 scales a fixed manipulation. Version
  1.2.0 adds attackers that keep position, speed and time consistent, plan
  on a surrogate detector, or query the deployed detector with true context;
  stronger attackers remain possible.
- Of the lightweight MACs on the ATmega2560 only Ascon-AEAD128 was also timed
  on the board (3% slower than in the emulator); the others come from the
  emulator.
- The signal network and its traffic are synthetic (SUMO), and the roadside
  speed sensors of the corroboration experiment are simulated and assumed
  honest.
- The classical and pqc backends keep the keys of both sides in one process,
  for simulation and timing. Only the preshared backend models separate
  devices. Revocation acts inside the process that holds the device registry.
- Model files are Python pickles, and loading one runs the code inside it.
  Load only model files you created yourself.
- Energy per operation was not measured, and the post-quantum code is the
  portable PQClean reference C, not optimised for the ESP32.

## 9. Data and licences

The raw datasets are not redistributed. Download them into one folder and
point SCS_DATA_DIR at it (default ./datasets); folder layout in
data/raw/README.md.

| Dataset | Where to get it | Licence |
|---|---|---|
| NGSIM (Lankershim, Peachtree) | bash scripts/download_usdot_open_data.sh (U.S. DOT open data API) | public domain |
| pNEUMA | Zenodo record 10491409, https://zenodo.org/records/10491409 | CC BY 4.0 |
| VeReMi Extension | Zenodo record 20090854 | CC BY 4.0 |
| SUMO scenario | generated, see section 4, level 2 | generated |

## 10. Citation and licence

See CITATION.cff. Please cite this repository when you use any of its
materials, preferably through its Zenodo DOI: 10.5281/zenodo.23576814 for
all versions, 10.5281/zenodo.24973570 for version 1.2.0, or
10.5281/zenodo.24665320 for version 1.1.0.

Code and firmware: Apache License 2.0 (LICENSE).
firmware/crypto_bench_esp32/src/ and firmware/pq_session_esp32/src/ contain
PQClean code under its own licences, and firmware/sensor_node_mac/src/ascon/
contains ascon-c code (CC0); see the LICENSE files there. The rweather Crypto
library and ascon-c used by firmware/mac_bench_emulated are not included and
keep their own licences. The datasets keep their own licences.
