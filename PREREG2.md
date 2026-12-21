# PREREG2.md — second transfer test, written and committed before test set 2 was first loaded

Date: 2026-12-21T02:09:49Z (UTC). Code: src/transfer.py in this commit.

## What happened to test set 1 (PREREG.md, commit 967590f)
Run once on 21 Dec 2026 (finished 02:07 UTC). Pooled clean 2009-2013 F1 over groups 3-7 of subsystem_6: B2 0.129, E (submitted) 0.019, E-clean 0.008; E-clean minus B2: -0.121, 95% month-bootstrap interval [-0.251, -0.069]. The pre-registered claim "E-clean beats B2" is **rejected**. Both frozen E variants use statistics fixed on 2000-2004; their false alerts in 2009-2013 (0.26 and 0.77 per day per group) are far above what the threshold rule allowed in 2005-2008, consistent with slow level drift that fixed statistics do not follow. Test set 1 is from now on development data.
Mistake in PREREG.md: its rule ("every subsystem_6 group with >= 4 target channels") also covers group 13 (channels 57-60), which the list left out. Group 13 was never loaded; it goes into test set 2.

## Test set 2
Every remaining Mission1 target group with >= 3 channels that no run of ours has loaded (from channels.csv; we have read only per-subsystem label counts, no telemetry and no detector output for these channels):
- group 9 (subsystem_6): channels 47, 48, 49
- group 10 (subsystem_6): channels 50, 51, 52
- group 13 (subsystem_6): channels 57, 58, 59, 60
- group 14 (subsystem_1): channels 61, 62, 63
- group 18 (subsystem_3): channels 70, 71, 72, 73, 74, 75, 76

## Detectors (frozen)
- E-roll (new, the primary): E with the rolling 7-day statistics that B2 uses, instead of fixed training statistics. Settings = the rolling-statistics variant with the best clean-validation F1 in the main notebook's grid (results/validation_variants.csv: norm roll, level only, 2-channel agreement, smoothing 0.6, noise scaling on; tie with the cross-check variant broken by mean validation F1). Chosen because of the drift seen on test set 1; no setting was tuned on any 2009-2013 data.
- E (submitted), E-clean: unchanged. Baselines B1, B2: unchanged.
- Per group: statistics and part scales on nominal 2000-2004; thresholds on clean 2005-2008 by the unchanged rule.

## Primary comparison
Pooled clean 2009-2013 event-F1 over the 5 groups of test set 2, E-roll minus B2, 95% bootstrap interval resampling the 60 calendar months (2000 draws, seed 7). "E-roll beats B2" is claimed only if the interval excludes 0. Secondary: all detectors, all 12 disruptions x 3 seeds. Test set 1 is re-run in the same notebook with E-roll added and reported as development data. All results are reported whatever they show.
