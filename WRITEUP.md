## Summary
A causal anomaly detector for real ESA spacecraft telemetry. Every 30 s it outputs **ALERT**, **NORMAL** or **CAN'T TELL**, and it never outputs NORMAL when no channel has reported in the last 5 minutes. We developed it on 6 channels of ESA Mission1, then froze it and tested it twice on channel groups it had never seen. Each test plan was published before its data were loaded (PREREG.md, PREREG2.md).

- **Test set 2, untouched (20 channels, 5 groups, 3 subsystems; 71 group-events = 28 unique labelled events, 2009-2013):** the pre-registered detector **E-roll** finds 0.39 of events and the rolling z-score baseline B2 0.23, with fewer false alerts than B2 (0.041 vs 0.063 per day per group). Pooled event-F1 0.118 vs 0.048: +0.070 [+0.014, +0.148] (95% month-bootstrap interval). The pre-registered primary test passes.
- **Under disruption (12 settings × 3 seeds):** outside noise, E-roll is significantly better than B2 in 4 of 9 settings (blackouts 3 h, blackouts 12 h, 1 channel lost, half lost, 2 groups only), significantly worse in 2 (missing 80%, all but one lost), and not distinguishable in 3. Under added noise every detector fails on these channels (F1 ≤ 0.002).
- **B1 (last value held):** on these channels B1 has a higher clean F1 than B2 (0.106) and fewer false alerts (0.008/day/group) but finds only 0.11 of events. E-roll − B1: +0.012 [−0.172, +0.132], not significant (comparison added after the results).
- **Test set 1 (29 channels) failed first.** The two variants we submitted on 5 December lost to B2 (F1 0.019 and 0.008 vs 0.129). Their statistics are fixed on 2000-2004; on new channels levels drift and their false alerts rose to 0.26 and 0.77 per day per group. E-roll is the same detector with rolling 7-day statistics, a variant already in our validation grid.
- **Absolute level:** on test set 2 no detector's clean F1 exceeds 0.12; E-roll's precision is 0.070.

## Data
ESA Anomaly Dataset v1.0 (Kotowski, Haskamp, De Canio et al. 2024, arXiv:2406.17826, Zenodo 12528696, CC BY 3.0 IGO), Mission1, from the Kaggle mirror sammahoney/esa-anomaly-dataset. Targets: labels of category "Anomaly" and "Rare Event"; alerts inside "Communication Gap" labels are not counted as false. 30 s grid keeping the last reading per bin, no interpolation. Split: train 2000-2004, validation 2005-2008, evaluation 2009-2013. All telemetry and labels are real; every disruption is artificial and applied by our code.

|Set|Channels (physical groups, channels.csv)|Events 2009-2013|
|---|---|---|
|Development|41-46 (subsystem_5)|45|
|Test set 1 (29 ch)|subsystem_6 groups 3-7: 12, 13, 19, 20, 27, 28, 36, 37 / 14, 21, 29, 30, 38 / 17, 18, 25, 26, 34, 35 / 16, 24, 32, 33, 40 / 15, 22, 23, 31, 39|77 group-events (36 unique)|
|Test set 2 (20 ch)|subsystem_6 groups 9 (47-49), 10 (50-52), 13 (57-60); subsystem_1 group 14 (61-63); subsystem_3 group 18 (70-76)|71 group-events (28 unique)|

Each group runs its own detector; an event labelled on several groups is scored once per group.

## Method
- **B1:** z-score against training statistics; a missing reading is replaced by the last value received. Score = largest channel |z|.
- **B2:** z-score against causal rolling statistics (median and MAD of the previous 7 days, current day excluded), on channels that reported at this step.
- **E family (ours):** each channel is scored only on fresh readings by its level z-score (E-clean adds a jump score scaled by the time since that channel's previous reading, and a cross-check against the sibling median). Parts are divided by their 99.9th percentile on nominal training data and by the channel's current step-to-step noise relative to training (on 41-46 this kept E quiet under added noise; on the test sets it does not). Alarm score = second-highest channel score (two channels must agree), causally smoothed (EMA 0.6). No fresh reading in the last 5 minutes → CAN'T TELL.
- **E**, **E-clean** (submitted 5 December): statistics fixed on 2000-2004. **E-roll**: B2's rolling 7-day statistics. It is the rolling variant with the best clean-validation F1 in the original 41-46 grid (also the best rolling variant by mean F1), and it has exactly E's parts (level only).

## Validation
- **Causal:** at step t only readings at or before t are used; rolling statistics use previous days only; no centred smoothing or interpolation; each period gets only 8 days of past history, so no window crosses a split.
- **Thresholds:** one rule for every detector and group: the highest validation recall with at most 1 false-alert episode per 7 days on clean 2005-2008 data. Statistics and part scales come from nominal 2000-2004 data of the same group.
- **Pre-registration:** PREREG.md (commit 967590f) was pushed before test set 1 was loaded, PREREG2.md (commit f5a2d7f) before test set 2. Each fixed the groups, the frozen detectors and one primary comparison.
- **Exposure:** we saw the 41-46 evaluation labels during development (an early version was scored on them on 3 December). Test set 1 became development data once it had run. Test set 2 was scored once. Before each test we had read channels.csv and the number of labels per subsystem, nothing else. PREREG.md's rule also covered group 13, which its list left out; group 13 stayed unloaded and is in test set 2.
- **Uncertainty:** 2000 bootstrap draws of the 60 months of 2009-2013; every detector's pooled F1 is recomputed on each draw; 2.5-97.5 percentiles of the difference. Disruptions use 3 seeds.

## Experiments
Disruptions apply only to the evaluation period, independent of the labels (labels unchanged):
- **Missing readings:** each reading removed independently, p = 0.2 / 0.5 / 0.8.
- **Blackouts:** all channels removed in blocks of 0.5 / 3 / 12 h until 25% of the period is dark.
- **Sensor noise:** Gaussian, sd = 0.25 / 0.5 / 1 × the channel's robust training spread.
- **Channels unavailable:** one, half (rounded down) or all but one of the group's channels for the whole period (1 / 3 / 5 on 41-46; for 3-channel groups "half" equals "one").
- Seeds 0, 1, 2; the clean run is the reference.

**Metrics.** Alert steps less than 10 min apart form one episode; an episode longer than 6 h counts again every 6 h. An event is detected when an episode overlaps [start, end + 30 min] and counts once however long it lasts. Delay = first alert in that window minus event start. False alert = episode overlapping no event window. Precision = detected events / (detected events + false-alert episodes). Coverage = share of channel-steps with a reading.

## Results
**Test set 2, clean 2009-2013 (pooled over 5 groups, 71 group-events):**

|Detector|Recall|Precision|F1|False alerts / 24 h / group|Median delay (min)|F1 − B2 [95% CI]|
|---|---|---|---|---|---|---|
|B1 z-score, last value held|0.11|0.100|0.106|0.008|984|+0.058 [−0.024, +0.227]|
|B2 rolling 7-day z-score|0.23|0.027|0.048|0.063|111|—|
|E (submitted 5 Dec)|0.27|0.005|0.011|0.378|0|−0.037 [−0.089, −0.006]|
|E-clean (submitted variant)|0.31|0.004|0.009|0.529|1|−0.039 [−0.092, −0.007]|
|**E-roll (pre-registered)**|0.39|0.070|0.118|0.041|56|+0.070 [+0.014, +0.148]|

E-roll misses 43 of 71 group-events (B2 55); its mean delay is 41 h because some labelled events last days and are caught late. Raw coverage is 67%: some channels report less often than every 5 minutes, so even on clean data E-roll says CAN'T TELL 14% of the time.

Figures: the E-roll timeline on test set 2 (group 13 under 3 h blackouts) and pooled F1 per condition for both test sets.

**Test set 2, disrupted.** F1 from seed-averaged pooled counts (± sd of per-seed pooled F1); interval = month bootstrap of E-roll − B2. Lost channels are a different random subset for each seed. The half-lost row covers only groups 13 and 18; its false-alert rate is per day per affected group.

|Condition|B1 F1|B2 F1 (±sd)|E-roll F1 (±sd)|E-roll recall (% clean)|E-roll FA/24h/group|E-roll missed|E-roll median delay (min)|Coverage|E-roll − B2 [95% CI]|
|---|---|---|---|---|---|---|---|---|---|
|missing 20%|0.106|0.054 ±0.005|0.105 ±0.004|0.42 (106%)|0.051|41.33|56|53%|+0.051 [−0.001, +0.106]|
|missing 50%|0.106|0.068 ±0.003|0.057 ±0.006|0.44 (111%)|0.108|40.00|59|33%|−0.011 [−0.071, +0.025]|
|missing 80%|0.106|0.093 ±0.010|0.015 ±0.002|0.48 (121%)|0.476|37.00|64|13%|−0.078 [−0.168, −0.016]|
|blackouts 0.5 h|0.106|0.057 ±0.003|0.081 ±0.003|0.40 (101%)|0.066|42.67|59|50%|+0.024 [−0.033, +0.092]|
|blackouts 3 h|0.106|0.057 ±0.005|0.129 ±0.008|0.39 (98%)|0.035|43.67|132|50%|+0.073 [+0.015, +0.154]|
|blackouts 12 h|0.102|0.056 ±0.005|0.139 ±0.007|0.37 (93%)|0.030|45.00|94|50%|+0.083 [+0.024, +0.171]|
|noise 0.25×spread|0.001|0.000 ±0.000|0.000 ±0.000|0.29 (74%)|17.359|50.33|63|67%|−0.000 [−0.000, +0.000]|
|noise 0.5×spread|0.001|0.001 ±0.000|0.000 ±0.000|0.28 (71%)|20.171|51.00|3|67%|−0.000 [−0.001, −0.000]|
|noise 1×spread|0.001|0.001 ±0.000|0.000 ±0.000|0.18 (46%)|20.077|58.00|1|67%|−0.000 [−0.001, −0.000]|
|1 channel lost|0.116|0.060 ±0.089|0.137 ±0.008|0.37 (94%)|0.031|44.67|59|50%|+0.077 [+0.011, +0.182]|
|half lost (2 groups, 13 group-events)|0.227|0.039 ±0.271|0.188 ±0.006|0.54 (other events)|0.015|6.00|119|53%|+0.150 [+0.047, +0.766]|
|all but one lost|0.113|0.153 ±0.011|0.005 ±0.001|0.59 (150%)|1.934|29.00|32|17%|−0.148 [−0.402, −0.042]|

- **Blackouts:** under 3 h blackouts E-roll says CAN'T TELL 35% of the time, where B1 and B2 keep reporting on data they do not have. About 9 group-events per run lie entirely inside 12 h blackouts and are lost by every detector.
- **B1** holds the last value, so removing readings barely changes its alerts here (F1 0.106 in every missing setting). Against B1, E-roll is higher under 3 h and 12 h blackouts and with one channel lost, lower in the other non-noise settings; we did not test these differences.
- **Noise:** at sd 0.25 × spread B2 raises 23.84 false alerts per day per group, E-roll 17.36, E 1.40; no detector is usable. We have not isolated why; a likely cause (unverified) is that some of these channels are quantised, so their robust spreads are near zero and small added noise produces very large z-scores (B2's validation threshold on group 13 is 57).
- **Missing readings, channel loss:** recall can exceed the clean value because alerts multiply; precision falls. With one channel left, two-channel agreement is impossible and E-roll relies on that channel alone (1.93 false alerts per day per group).

**Test set 1 (pre-registered; development data since it ran):** clean F1 B1 0.006, B2 0.129, E 0.019, E-clean 0.008. Primary comparison E-clean − B2: −0.121 [−0.251, −0.069], rejected. E-roll (designed after this run): 0.120, −0.009 [−0.124, +0.044]; under disruption it is below B2 in most test set 1 settings.

**Development channels 41-46 (labels exposed; full tables, seeds and delays in the main notebook):**

|Detector|clean F1|missing 50%|3 h blackouts|noise 0.5×|5 of 6 lost|clean FA/24h|
|---|---|---|---|---|---|---|
|B1|0.02|0.03|0.02|0.00|0.33|1.667|
|B2|0.52|0.52|0.46|0.52|0.45|0.000|
|E|0.46|0.08|0.37|0.56|0.34|0.016|
|E-clean|0.74|0.34|0.63|0.56|0.49|0.002|

## Efficiency
Python + Numba, one thread per group, Kaggle CPU (Intel(R) Xeon(R) CPU @ 2.20GHz, 4 vCPU, 31.3 GB). Scoring the clean 5-year evaluation period of all 20 test set 2 channels takes 34.94 s for E-roll (rolling statistics included), 15.12 s for B2, 8.11 s for B1. The transfer notebook runs about 60 min with 4 worker processes, at most 2.73 GB per worker. No GPU.

## Limitations
- Weak in absolute terms: E-roll's precision 0.070 means about 13 false-alert episodes per detected event (one per 24 days per group).
- 28 unique events in test set 2: wide intervals; the primary test's lower bound is +0.014.
- E-roll was designed after test set 1 failed; only test set 2 tests it untouched. The B1 comparison and delay medians were added after the results.
- No detector copes with added noise on new channels; E-roll is worse than B2 at 80% missing and with one channel left.
- One mission. Events entirely inside a blackout are lost. NORMAL always rests on fresh evidence, but with one channel left, on that channel alone.

## Reproduction
- Transfer tests (test sets 1 and 2, every number above except the 41-46 table): https://www.kaggle.com/code/toukoursin/blackout-transfer-test-unseen-esa-telemetry , version 6 (code = src/transfer.py at commit 8f8b54d).
- Development study on 41-46: https://www.kaggle.com/code/toukoursin/blackout-evidence-aware-anomaly-detection , version 4 (commit 4ecb820).
- Run All with the dataset attached; no internet, GPU, credentials or paid API. Seeds: disruptions 0, 1, 2; bootstrap 7.
- Code, PREREG.md, PREREG2.md: https://github.com/ToukoUrsin/blackout-satellite-anomaly (Apache-2.0). Python 3.13.18, numpy 2.1.3, pandas 2.3.3, numba 0.61.2, matplotlib 3.10.0.

## Attribution
Data: European Space Agency, ESA Anomaly Dataset (Kotowski et al. 2024), CC BY 3.0 IGO; Kaggle mirror by its uploader. Libraries: numpy, pandas, numba, matplotlib. No pretrained models or external model code. AI assistance: built by AI agents (Claude) run by Touko Ursin; the agents wrote the code and drafted this text.