# PREREG.md — transfer test, written and committed before the transfer notebook first ran on held-out data

Date: 2026-12-21T01:14:01Z (UTC). Code: src/transfer.py in this commit.

Status of data before this commit:
- Channels 41-46 (subsystem_5): fully used in development; their 2009-2013 evaluation labels were scored by the main notebook (v1-v4) and are exposed.
- Mission1 subsystem_6: never loaded by any detector of ours. Read so far: channels.csv (group membership) and the count of labelled events per subsystem and split (metadata only, no telemetry, no detector output).

Held-out groups (rule: every physical group of subsystem_6 with >= 4 target channels in channels.csv):
- group 3: channels 12, 13, 19, 20, 27, 28, 36, 37
- group 4: channels 14, 21, 29, 30, 38
- group 5: channels 17, 18, 25, 26, 34, 35
- group 6: channels 16, 24, 32, 33, 40
- group 7: channels 15, 22, 23, 31, 39

Frozen detectors (no re-selection):
- E-clean: fixed training statistics, level + jump + cross-check, 2-channel agreement, smoothing 0.6, noise scaling on. Picked in the main notebook by best clean-validation F1 (2005-2008). It also scored better than E on the exposed 41-46 evaluation period (disclosed).
- E (submitted): same but level only (picked by the submitted rule: best mean validation F1 over clean + 4 disrupted copies).
- Baselines B1 (last-value-held z-score) and B2 (rolling 7-day z-score), unchanged.

Fitted per group, never on 2009-2013: training statistics and E part scales on nominal 2000-2004; each detector's threshold on clean 2005-2008 by the unchanged rule (highest validation recall with <= 1 false-alert episode per 7 days).

Evaluation 2009-2013: clean + 12 disruptions x seeds 0, 1, 2 (missing 20/50/80%; blackouts 0.5/3/12 h, 25% dark; noise 0.25/0.5/1 x robust spread; channels lost: 1, floor(n/2), n-1). Metrics, alert episodes and event matching unchanged from the main notebook.

Primary comparison: pooled event-F1 (sum over the 5 groups) of E-clean minus B2, clean 2009-2013, 95% bootstrap interval resampling the 60 calendar months (2000 draws, seed 7). "E-clean beats B2" is claimed only if the interval excludes 0.
Secondary: E minus B2 clean; both minus B2 per disruption (seed-averaged counts). Everything else descriptive.
A run on channels 41-46 is included only to check the code reproduces the main notebook; it is not part of the transfer result.
Whatever the outcome, all of it is reported.
