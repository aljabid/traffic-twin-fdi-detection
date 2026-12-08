# Pre-registration of experiments E1 and E2 (written 6 December 2026, before any result was seen)

> This is the pre-registration as it was written during the second revision, copied word for word. The only
> change: the local data folder is written as `<data dir>` (the `SCS_DATA_DIR` folder). Copies of the unit files
> are in `results/ml/attacker_audit_units` and `results/ml/attacker_audit_matched_units`. Table numbers are those
> of the manuscript on the day each section was written. The analyses are in `scripts/round2_unit_comparisons.py`
> (E1, E2, E5), `scripts/round2_signal_tables.py` (E3) and `scripts/round2_matched_table.py` (M3).

Data: the 26 independent streams of the attacker audit (10 SUMO, 6 NGSIM, 10 pNEUMA), same split,
rehearsal families, seeds and 5% budget as Table 8. Code: integration/attacker_audit.py
(DiverseFusion, surrogate_unit). Units: <data dir>/revision/attacker_audit.

## E1: forest_lstm (plausibility forest + LSTM, percentile fusion, one 5% budget)

Design fixed before running: Hybrid+'s fusion with LOF replaced by the LSTM of Table 8 (8 messages);
forest reference = out-of-bag benign scores, LSTM reference = held-out-fold benign scores; threshold =
95th percentile of the fused reference. No tuning on the test portions.

Primary criterion: against the surrogate attacker of Table 8 (plausibility-forest surrogate), F1 over
all 15 families, forest_lstm minus plausibility forest, paired over 26 streams: mean > 0 and bootstrap
95% CI (within-source resampling, as in Table 8) excluding 0.

Secondary criteria (all must hold to recommend forest_lstm):
- planned attackers, all 15 families: forest_lstm not worse than the plausibility forest by more than 0.02;
- benign false alarms on test traffic at most 5.5%.

Reported whatever the outcome: informed attacker, joint and coordinated devices (Table 9 cells),
comparison with the LSTM alone and with Hybrid+, and the second surrogate of E2.

Decision rule: all criteria met -> the paper recommends forest_lstm; otherwise the plausibility forest
stays the recommendation and E1 is reported as tested and not adopted.

## E2: a surrogate of another kind

Surrogate = supervised forest without the plausibility checks, trained on the same slice as the first
surrogate (seed + 500). Scored against: plausibility forest, Hybrid+, LSTM, transformer, forest without
checks, forest with calibrated-twin innovations, forest_lstm. Descriptive: the ranking of detectors
under both surrogates is reported as it comes out.

## E3: corroboration coverage and bounded liars (added 7 December 2026, 01:20, before any E3 result)

Code: integration/corroboration_experiment.py --coverage. Same scenario, test seeds 201-210, attack
cases and response policy as the 50% run already reported. Spot sensors on 25% and 100% of the roads;
each coverage gets its own flag threshold and count rule from calibration runs 102-104 (0.5% honest
service budget), exactly as for 50%. No setting is changed after test results are seen.

Conditions per coverage: clean, attack10/20/40, attack40 at strength 0.5 and 0.25, and bounded liars
(attack40~b, every lie within that coverage's flag threshold), with spot alone; clean, attack40 and
attack40@0.25 with forest+spot. Also bounded liars against forest+spot at 50% (attack40~b/forest+spot).

Reported whatever the outcome (descriptive, no pass/fail): delay added to the twin with SD over the
10 seeds, honest vehicles revoked or limited (clean), liars contained. Expected direction, stated
before running: added delay under attack falls as coverage rises, and the honest cost stays near the
budget at every coverage. If either fails, it is reported as found.

## E5: does the twin help, and does a better twin help more? (added 7 December 2026, before any E5 number was computed)

Question (R2 point 1): the paper says the twin's prediction residuals added little. The audit already
holds three twins as features of the plausibility forest: window twin (inside forest_plus, columns 7-8),
Kalman innovations (plus_kalman) and calibrated-twin innovations (plus_motion). A forest without any twin
residual was never run.

New run: forest_plus_no_twin = plausibility forest with the two window-twin divergence columns set to 0,
everything else unchanged (same streams, seeds, families, 5% budget, attackers). Run against the planned,
surrogate (plausibility-forest surrogate) and informed attackers, and against the forest surrogate of E2.

Analysis (descriptive, no pass/fail, all numbers reported as they come out):
1. Ladder per attacker tier: no twin -> window twin -> + Kalman -> + calibrated twin; source-balanced F1
   and paired differences over 26 streams with the within-source bootstrap of Table 8.
2. Twin quality vs gain: per stream, twin error (results/ml/revision-twin-accuracy-round2.json,
   per_stream, speed error of each twin) against the F1 gain of that twin's residuals over the forest
   without them; Spearman correlation over streams, reported with n. Expected direction, stated before
   looking: lower twin error goes with larger gain against the surrogate attackers. If not, reported as found.
3. Per attack family: gain of the calibrated-twin residuals per family and attacker tier, descriptive.
No detector, threshold or setting is changed after these numbers are seen.

## M3: comparisons at a matched false-alarm rate (added 8 December 2026, before any M3 number was computed)

Question (editorial read, R2 point 4): every detector is set to a nominal 5% budget on its training
data, but the realised benign false-alarm rate on the test part differs (4.9-7.3% in Table 8), so
F1 differences of a few hundredths may partly be differences in alarm cost.

New run: `attacker_audit --matched` (code: MatchedCut). For each stream, the detector is fitted as
before; its cut is then moved to the 95th percentile of its own scores on the genuine test stream,
so every detector flags 5% of benign test messages (ties may leave it slightly below). Checked
before the run on ngsim-2: every audited detector flags exactly the messages above a cut, so only
the cut moves. Attackers (planned static/gradient/grid, surrogate, informed) then run against the
moved cut. Units in <data dir>/revision/attacker_audit_matched. This is a sensitivity analysis
(the cut uses test scores), not a deployable threshold, and is reported as such.

Detectors: forest_plus, hybrid_plus, forest, forest_plus_no_twin, plus_motion (CPU); lstm and
transformer if GPU time allows. All 26 streams, same seeds.

Expected direction, stated before looking (reported whichever way it comes out):
1. Realised benign test FPR of every detector is within 4.5-5.0%.
2. Planned attackers: forest_plus >= hybrid_plus (source-balanced F1 over all 15 families).
3. Planned attackers: forest_plus > forest on at least 20 of 26 streams (the checks help).
4. Planned attackers: lstm and transformer stay behind forest_plus (if run).
5. Surrogate attacker: forest_plus_no_twin - forest_plus keeps its positive sign.
No detector, setting or stream is changed after these numbers are seen.

### M3 addendum (8 December 2026, written after the seven named detectors were seen)

The seven detectors named above gave expectations 1-5 as stated (results/ml/attacker-audit-matched.json).
To cover every row of Table 8, the same matched run is extended to the three remaining rows:
hardened (own test rate 5.8%), plus_kalman (5.0%) and forest_plus_no_occupancy (4.9%). Same code,
streams and seeds; no expectation is stated for them, and nothing about the first seven changes.
