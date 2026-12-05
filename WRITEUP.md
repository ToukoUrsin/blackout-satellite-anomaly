## Summary
A causal anomaly detector for real spacecraft telemetry that outputs **ALERT**, **NORMAL** or **CAN'T TELL** every 30 s and never outputs NORMAL when no channel has reported in the last 5 minutes. Trained on 2000-2004; variant and thresholds chosen on 2005-2008; scored on 2009-2013 (45 labelled events), clean and under 12 disruption settings × 3 seeds.

- **Clean data:** the pre-declared detector **E** finds 0.49 of events with precision 0.43 and 0.016 false alerts per day. Its F1 (0.46) is lower than the rolling baseline B2 (0.52). **E-clean** (best on clean validation) reaches F1 0.74 (recall 0.64, precision 0.88), but our selection rule did not pick it. The naive baseline B1 raises 1.67 false alerts per day; on 2005-2008 the same threshold raised 0.014.
- **Blackouts:** with 3 h blackouts covering 25% of time, B1 and B2 output NORMAL with no fresh telemetry during 24% of the period. E outputs CAN'T TELL there instead. (By design: the same 5-minute rule defines both.)
- **Noise:** at sd 0.5 × channel spread, B1 raises 31.0 false alerts per day; E and B2 raise none. Without E's noise scaling (ablation, own validation threshold) false alerts are 0.006/day at 0.5× and 5.13/day at 1×. The ablation also has higher clean precision (1.00 vs 0.43) and fewer false alerts with missing readings, so on these data the scaling is a net cost except under heavy noise.
- **Negative results:** E beats B2 on F1 in 4 of 12 disrupted settings (E-clean in 10). E-clean beats E in 10 of 12, so validation picked the less robust variant.

## Data
ESA Anomaly Dataset v1.0 (Kotowski et al., 2024, arXiv:2406.17826, https://zenodo.org/records/12528696), **licence CC BY 3.0 IGO**, read from the Kaggle mirror https://www.kaggle.com/datasets/sammahoney/esa-anomaly-dataset. **Mission1, channels 41-46** (one subsystem; values anonymised and normalised by ESA), 2000-01-01 to 2014-01-01 UTC. Each channel is placed on a 30 s grid by keeping the last raw reading in each bin (about 5% of raw readings share a bin with a later reading and are dropped); empty bins stay missing. Grid coverage: 99.4% overall. Targets: the labelled "Anomaly" and "Rare Event" annotations on these channels: train 34, validation 35, evaluation 45 (21 anomalies, 24 rare events). The 4 labelled communication gaps (training) are not scored. All telemetry and labels are real; every disruption is artificial and added by the notebook.

## Method
All detectors use only data at or before t (no interpolation, no centred smoothing).
- **B1 hold-z:** largest channel |z| against the training median and robust spread; a missing reading is replaced by the last value received.
- **B2 rolling-z:** |z| against the median and spread of the previous 7 days; channels with no reading are skipped.
- **E evidence-aware.** Per channel, on fresh readings only: (1) a level z-score (training or previous-7-day statistics); optionally (2) a *jump* score, the change since the channel's previous reading divided by the typical training change over the same elapsed time; (3) a *cross-check*, the distance from the median of the other channels. Each part is divided by its 99.9th percentile on nominal training data, then by a running (~3 h) ratio of the channel's current step-to-step noise to its training noise. The alarm score is the second-highest channel score (two channels must agree), causally smoothed. No reading from any channel in the last 5 minutes gives **CAN'T TELL**.
- Validation chose **E** = level part + two-channel agreement + smoothing. Noise scaling was on in all 32 variants (fixed by design, not selected). **E-clean** adds the jump and cross-check parts. The ablation is E with noise scaling off.

## Validation
Chronological split: train 2000-2004, validation 2005-2008, evaluation 2009-2013; each period sees only 8 days of earlier history. Medians, spreads and part scales come from training data outside labelled events. **Threshold rule:** the highest validation recall with at most one false-alert episode per 7 days. **Variant rule:** 32 E variants were scored on clean validation data plus one middle-severity copy of each disruption (seed 100, never used for evaluation); best mean F1 wins. Evaluation labels were used only to compute the final numbers. Fixed by hand, not tuned: the 5-minute freshness, ~3 h noise window, 99.9% scale, 10-minute merge, 30-minute tolerance and the false-alert budget. **Disclosure:** an earlier, different version (3 Dec 2026) was scored on 2009-2013; its false-alert flood led us to add the rolling-statistics option and this protocol, so 2009-2013 is not an untouched test set. No detector setting or threshold was changed after the final design's first evaluation run; later notebook versions added reporting, the ablation and distinct lost-channel sets per seed. No pretrained models.

## Experiments
Applied to the evaluation period only, independent of labels (unchanged), seeds 0, 1, 2. **Missing observations:** each reading removed with probability 0.2, 0.5, 0.8. **Blackouts:** all channels removed in contiguous 0.5, 3 or 12 h blocks until 25% of the period is dark. **Sensor noise:** Gaussian, sd 0.25, 0.5, 1 × the channel's robust spread. **Unavailable channels:** 1, 3 or 5 of 6 removed for the whole period, a different set per seed (results_runs.csv).

**Metrics.** Alert steps less than 10 min apart form one episode; an alarm that stays on counts again every 6 h. An event is detected if an episode overlaps [start, end + 30 min]; each event counts once. We also report recall counting only alarms that start inside the window. Delay = first alert in the window minus event start. A false alert is an episode overlapping no event window. Precision = detected / (detected + false alerts). "No evidence" = no fresh reading anywhere in the event window. Coverage = share of channel-steps with a reading.

## Results
Clean evaluation, 45 events:

| Detector (clean 2009-2013) | Recall | Recall, alarm starts in window | Precision | F1 | False alerts / 24 h | Delay median / mean (min) | Missed |
|---|---|---|---|---|---|---|---|
| B1 z-score, last value held | 0.60 | 0.56 | 0.01 | 0.02 | 1.67 | 0 / 21 | 18 |
| B2 rolling 7-day z-score | 0.36 | 0.36 | 1.00 | 0.52 | 0.000 | 0 / 0 | 29 |
| **E evidence-aware (pre-declared)** | 0.49 | 0.47 | 0.43 | 0.46 | 0.016 | 0 / 17 | 23 |
| E-clean (best on clean validation) | 0.64 | 0.62 | 0.88 | 0.74 | 0.002 | 0 / 11 | 16 |
| E without noise scaling (ablation) | 0.49 | 0.47 | 1.00 | 0.66 | 0.000 | 0 / 44 | 23 |

Disrupted, mean±sd over 3 seeds (B2 raised 0 false alerts in every condition):

| Condition | B1 recall | B1 FA/24h | B2 recall | E recall (% of clean) | E FA/24h | E-clean recall (% of clean) | E-clean FA/24h |
|---|---|---|---|---|---|---|---|
| missing 20% | 0.60 | 1.35±0.008 | 0.36 | 0.49 (100%) | 0.072±0.004 | 0.63±0.03 (98%) | 0.006±0.000 |
| missing 50% | 0.55±0.03 | 0.87±0.012 | 0.35±0.01 | 0.51±0.04 (105%) | 0.28±0.026 | 0.54±0.06 (84%) | 0.040±0.006 |
| missing 80% | 0.44±0.06 | 0.36±0.015 | 0.24±0.07 | 0.32±0.05 (65%) | 0.35±0.012 | 0.30±0.05 (47%) | 0.081±0.007 |
| blackouts 0.5 h | 0.46±0.05 | 1.25±0.004 | 0.26±0.05 | 0.40±0.04 (82%) | 0.072±0.005 | 0.52±0.07 (80%) | 0.015±0.002 |
| blackouts 3 h | 0.51±0.02 | 1.26±0.005 | 0.30±0.01 | 0.41±0.01 (85%) | 0.020±0.002 | 0.54±0.03 (84%) | 0.005±0.001 |
| blackouts 12 h | 0.45±0.03 | 1.26±0.016 | 0.26±0.01 | 0.39±0.01 (79%) | 0.015±0.001 | 0.48±0.05 (75%) | 0.002±0.001 |
| noise 0.25×spread | 0.70±0.03 | 7.30±0.027 | 0.36 | 0.43±0.01 (88%) | 0.000 | 0.46±0.01 (71%) | 0.000 |
| noise 0.5×spread | 0.93±0.02 | 31.0±0.16 | 0.36 | 0.39±0.01 (80%) | 0.000 | 0.39±0.01 (61%) | 0.000 |
| noise 1×spread | 1.00 | 12.3±0.016 | 0.36 | 0.38 (77%) | 0.000 | 0.38 (59%) | 0.001±0.000 |
| 1 of 6 channels lost | 0.58±0.02 | 1.25±0.40 | 0.36 | 0.49 (100%) | 0.011±0.005 | 0.57±0.01 (89%) | 0.001 |
| 3 of 6 channels lost | 0.58 | 1.05±0.038 | 0.36 | 0.47±0.01 (97%) | 0.007±0.006 | 0.50±0.03 (77%) | 0.000±0.000 |
| 5 of 6 channels lost | 0.50±0.01 | 0.090±0.098 | 0.30±0.08 | 0.50±0.05 (102%) | 0.17±0.27 | 0.50±0.03 (78%) | 0.027±0.042 |

E per condition (others: results_summary.csv):

| Condition | E precision | E delay median / mean (min) | E missed (no evidence) | Coverage | E CAN'T TELL |
|---|---|---|---|---|---|
| clean | 0.43 | 0 / 17 | 23.0 (0.0) | 99% | 0% |
| missing 20% | 0.14 | 0 / 11 | 23.0 (0.0) | 79% | 0% |
| missing 50% | 0.04 | 0 / 108 | 22.0 (0.0) | 49% | 0% |
| missing 80% | 0.02 | 2 / 134 | 30.7 (0.0) | 20% | 0% |
| blackouts 0.5 h | 0.12 | 0 / 46 | 27.0 (0.0) | 74% | 21% |
| blackouts 3 h | 0.33 | 0 / 23 | 26.3 (5.7) | 74% | 24% |
| blackouts 12 h | 0.38 | 0 / 58 | 27.7 (8.7) | 74% | 25% |
| noise 0.25×spread | 1.00 | 0 / 210 | 25.7 (0.0) | 99% | 0% |
| noise 0.5×spread | 1.00 | 0 / 3 | 27.3 (0.0) | 99% | 0% |
| noise 1×spread | 1.00 | 0 / 0 | 28.0 (0.0) | 99% | 0% |
| 1 of 6 channels lost | 0.55 | 0 / 23 | 23.0 (0.0) | 82% | 0% |
| 3 of 6 channels lost | 0.69 | 0 / 79 | 23.7 (0.0) | 49% | 0% |
| 5 of 6 channels lost | 0.42 | 0 / 103 | 22.7 (0.0) | 16% | 0% |

- B1's recall rises under noise only because it alarms constantly. B2 never false-alarms but stays at recall 0.36.
- **Blackouts:** 5.7 (3 h) and 8.7 (12 h) events lie entirely inside missing telemetry; no detector can see them.
- **Noise:** E stays quiet at the cost of recall (77-88% of clean): a noisier channel needs a larger deviation to alarm.
- **Missing readings:** at 50% removed, E raises 0.28 false alerts/day (precision 0.04), above our one-per-week budget; the ablation 0.001/day. The noise multiplier is never below 1, so scaling only lowers E's scores, and validation gave E a lower threshold (1.11 vs 1.28); the extra alerts cross that lower threshold where the scaling does not engage. As the ablation's threshold also differs, the cause is not isolated. Missing channels are not it: at those steps all 6 channel scores were fresh.
- **Channel loss:** with 5 lost, two-channel agreement is impossible and E falls back to the one remaining channel; false alerts per day by remaining channel: channel 45: 0.001, channel 42: 0.032, channel 44: 0.49.
- **Missed events (clean, E-clean):** 3 of 21 anomalies, 13 of 24 rare events. Missed rare events last 1.3 h at the median (detected: 0.5 h). Median delay is near 0 because most detected events are one-step labels; the means show the tail.

## Efficiency
Python + Numba on a Kaggle CPU session (Intel(R) Xeon(R) CPU @ 2.20GHz, 4 vCPU, 31.3 GB). Scoring the 5-year evaluation period (~5.3 million steps × 6 channels, one thread) takes 3.76 s for E (0.711 µs per step), 7.22 s for E-clean and 1.42 s for B1. The whole notebook takes about 31 min (validation uses a 4-process pool). Peak memory 3.3 GB (main process), 2.5 GB (largest worker). No GPU.

## Limitations
- One subsystem of one mission; untested elsewhere.
- During long blackouts the detector knows nothing and says so. A NORMAL always rests on at least one reading from the last 5 minutes, but with one channel left it rests on that channel alone, with no warning. Events entirely inside a blackout are lost; single-channel faults cannot pass two-channel agreement.
- Where the spacecraft sampled less often than every 5 min, E alternates between a verdict and CAN'T TELL; the operator log holds non-ALERT states for 15 min.
- Noise scaling was never a validation choice; we did not add it to the grid after seeing the ablation, since that would select on evaluation data.
- Labelled windows overlap in places (id_34 lies inside the 681 h id_134), so an alarm there counts as a detection, not a false alert.
- Selection is noisy: with a threshold set on 2005-2006 only, F1 on 2007-2008 was 0.39 for E and 0.33 for E-clean (vs 0.73 and 0.80 on full validation).

## Reproduction
Public notebook, version 4: https://www.kaggle.com/code/toukoursin/blackout-evidence-aware-anomaly-detection . Run All with the dataset above attached; no internet, GPU, credentials or paid API. Seeds: evaluation 0, 1, 2; validation 100. Versions: Python 3.13.18, numpy 2.1.3, pandas 2.3.3, numba 0.61.2, matplotlib 3.10.0. Every number here comes from files written by that version. Code: https://github.com/ToukoUrsin/blackout-satellite-anomaly (commit 4ecb820, Apache-2.0).

## Attribution
Data: ESA Anomaly Dataset (European Space Agency; Kotowski, Haskamp, De Canio et al., 2024), CC BY 3.0 IGO; Kaggle mirror by its uploader. Libraries: numpy, pandas, numba, matplotlib. No external model code or pretrained models. AI assistance: built by Touko Ursin with AI agents (Claude), which wrote the code and drafted this text under his direction.
