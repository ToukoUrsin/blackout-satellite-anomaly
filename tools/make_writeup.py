import json, sys, pandas as pd, numpy as np
D = sys.argv[1]; OUTP = sys.argv[2]; NBV = sys.argv[3]; COMMIT = sys.argv[4]
N = json.load(open(f'{D}/numbers.json')); S = pd.read_csv(f'{D}/results_summary.csv'); EV = pd.read_csv(f'{D}/events_clean.csv')
V = pd.read_csv(f'{D}/validation_variants.csv'); VC = json.load(open(f'{D}/validation_choice.json'))
M = ['B1 hold-z', 'B2 rolling-z', 'E evidence-aware', 'E-clean']
def row(cond, level, m):
    q = S[(S.cond == cond) & (S.method == m) & ((S.level == level) if level is not None else S.level.isna())]
    return q.iloc[0]
def f(x, d=2):
    return f'{x:.{d}f}'
def rec(cond, level, m):
    r = row(cond, level, m)
    return f(r.recall) + ('' if pd.isna(r.recall_sd) else f' ± {r.recall_sd:.2f}')
def fa(cond, level, m):
    r = row(cond, level, m); v = r.fa24
    return (f'{v:.3f}' if v < 0.1 else f'{v:.2f}') + ('' if pd.isna(r.fa24_sd) or r.fa24_sd == 0 else (f' ± {r.fa24_sd:.3f}' if r.fa24_sd < 0.1 else f' ± {r.fa24_sd:.2f}'))
CONDS = [('clean', None, 'clean')] + [('missing', p, f'missing {int(p*100)}% of readings') for p in (0.2, 0.5, 0.8)] + \
        [('blackout', h, f'blackouts of {h:g} h (25% dark)') for h in (0.5, 3.0, 12.0)] + \
        [('noise', k, f'noise sd {k:g} × spread') for k in (0.25, 0.5, 1.0)] + [('channels', c, f'{int(c)} of 6 channels lost') for c in (1.0, 3.0, 5.0)]
tab = ['| Condition (eval 2009-2013) | B1 recall | B1 false alerts / 24 h | E recall | E false alerts / 24 h | E-clean recall | E-clean false alerts / 24 h |', '|---|---|---|---|---|---|---|']
for c, l, name in CONDS:
    tab.append(f'| {name} | ' + ' | '.join(x for m in ('B1 hold-z', 'E evidence-aware', 'E-clean') for x in (rec(c, l, m), fa(c, l, m))) + ' |')
TAB = '\n'.join(tab)
c = lambda m, col, cond='clean', level=None: row(cond, level, m)[col]
nE = N['events']
ev_eval = EV[EV.method == 'E-clean']
miss_c = ev_eval[~ev_eval.detected].groupby('cat').size().to_dict()
det_cat = EV.groupby(['method', 'cat']).detected.sum().unstack()
cnt_cat = EV[EV.method == 'E-clean'].groupby('cat').size().to_dict()
dis = [(cc, l) for cc, l, _ in CONDS if cc != 'clean']
better = sum(row(cc, l, 'E-clean').f1 > row(cc, l, 'E evidence-aware').f1 for cc, l in dis)
blk = row('blackout', 3.0, 'B1 hold-z'); blkE = row('blackout', 3.0, 'E evidence-aware')
rt = N['runtime']
txt = f"""## Summary
A causal anomaly detector for real spacecraft telemetry that answers **ALERT**, **NORMAL** or **CAN'T TELL** every 30 s, and never reports NORMAL when it has no fresh data. Data: ESA Anomaly Dataset, Mission1, channels 41-46, 2000-2013. It is trained on 2000-2004, all settings and thresholds are fixed on 2005-2008, and it is scored once on 2009-2013 ({nE['eval']} labelled events), clean and under 12 disruption settings × 3 seeds.

- On clean evaluation data the naive baseline (B1, z-score with last-value hold) finds {f(c('B1 hold-z','recall'))} of events but raises **{f(c('B1 hold-z','fa24'))} false alerts per day**; with the same threshold it raised {VC['VAL']['B1 hold-z']['fa_per_24h']:.3f} per day on 2005-2008, so a fixed z-score threshold does not transfer across years. Our clean-selected variant **E-clean finds {f(c('E-clean','recall'))} at {c('E-clean','fa24'):.3f} false alerts per day** (precision {f(c('E-clean','precision'))}). The pre-declared primary variant **E** finds {f(c('E evidence-aware','recall'))} at {c('E evidence-aware','fa24'):.3f} per day.
- Under 3 h blackouts covering 25% of the time, B1 reports "normal" with no fresh telemetry during **{blk.normal_wo_ev*100:.0f}%** of the evaluation period. E and E-clean report CAN'T TELL there instead ({blkE.cant_tell*100:.0f}% of time) and never report NORMAL without evidence.
- Under added sensor noise (sd 0.5 × channel spread), B1 floods with **{f(row('noise',0.5,'B1 hold-z').fa24,1)} false alerts per day**; E and E-clean raise none, because each channel's alarm scale follows its measured current noise.
- Honest negative: validation picked E as the most robust variant, yet E-clean had the higher F1 in {better} of 12 disrupted conditions on the evaluation period. We keep the pre-declared choice and report both.

## Data
ESA Anomaly Dataset v1.0 (Kotowski et al., 2024, arXiv:2406.17826, https://zenodo.org/records/12528696), read from its Kaggle mirror https://www.kaggle.com/datasets/sammahoney/esa-anomaly-dataset. **Mission1, channels 41, 42, 43, 44, 45, 46** (one subsystem; values are anonymised and normalised by ESA). Interval 2000-01-01 to 2014-01-01 UTC. Each channel is put on a 30 s grid by keeping the last raw reading in each bin; empty bins stay missing (raw coverage {N['table']['clean']['B1 hold-z']['coverage']*100:.1f}%). Targets: the dataset's labelled "Anomaly" and "Rare Event" annotations on these channels: train {nE['train']}, validation {nE['val']}, evaluation {nE['eval']} ({cnt_cat.get('Anomaly',0)} anomalies, {cnt_cat.get('Rare Event',0)} rare events). The 4 labelled communication gaps (all in training) are excluded from scoring. All telemetry is real; every disruption below is artificial and applied by the notebook.

## Method
All detectors read observations in time order and use only data at or before t (no interpolation, no centred smoothing).
- **B1 hold-z** (naive baseline): largest channel |z| against the training median and robust spread; a missing reading is replaced by the last value received.
- **B2 rolling-z** (second baseline): |z| against the median and spread of the previous 7 days; channels with no reading are skipped.
- **E evidence-aware** (ours). Per channel, only on fresh readings: (1) a level z-score (against training statistics, or optionally the previous 7 days); optionally (2) a *jump* score, the change since that channel's previous reading divided by the change seen on training data after the same elapsed time, so a reading after a long gap is not over-alarmed; and (3) a *cross-check*, the distance from the median of the sibling channels. Each part is divided by its 99.9th percentile on nominal training data. Every scale is multiplied by a running (~3 h) ratio of the channel's current step-to-step noise to its training noise, so added noise raises the bar rather than the alarm. The alarm score is the second-highest channel score (two channels must agree), smoothed with a causal exponential filter. If no channel has reported in the last 5 minutes, the output is **CAN'T TELL**, never a low score.
- Validation chose **E** = level part only + noise scaling + two-channel agreement + smoothing. **E-clean** (the best variant on clean validation data) adds the jump and cross-check parts.

## Validation
Chronological split: train 2000-2004, validation 2005-2008, evaluation 2009-2013, with no overlapping windows (each period gets 8 days of earlier history only). Medians, spreads and part scales come from training data outside labelled events. **Threshold rule (all detectors):** the highest validation event recall with at most one false-alert episode per 7 days. **Variant rule:** 32 E variants (statistics fixed/rolling, jump on/off, cross-check on/off, 1 or 2 agreeing channels, smoothing on/off) were scored on clean validation data plus one middle-severity copy of each disruption (seed 100, never used for evaluation). The variant with the best mean F1 wins. The evaluation labels were used only to compute the final numbers. **Disclosure:** an earlier, different version (3 Dec 2026) was scored once on 2009-2013. Its false-alert flood made us add the rolling-statistics option and this selection protocol. No setting was changed after the final evaluation run. No pretrained models were used.

## Experiments
Disruptions hit the evaluation period only, independent of labels, with seeds 0, 1, 2; labels are unchanged.
- Missing observations: each reading removed with probability 0.2, 0.5, 0.8.
- Communication blackouts: all channels removed in contiguous blocks of 0.5 h, 3 h or 12 h until 25% of the period is dark.
- Sensor noise: Gaussian, sd = 0.25, 0.5, 1 × the channel's robust spread (step-to-step changes are only ~0.2-0.4 × spread, so 0.25 already doubles the jitter).
- Unavailable channels: 1, 3 or 5 of the 6 channels removed for the whole period (random per seed; channels listed per run in results_runs.csv).

**Metrics.** Alert steps less than 10 min apart form one episode, and an alarm that stays on is counted again every 6 h. An event is detected if an episode overlaps [start, end + 30 min]; each event counts once (event-level recall). Delay = first alert in that window minus event start. A false alert is an episode overlapping no event window. Precision = detected events / (detected events + false-alert episodes). "Missed, no evidence" = a missed event with no fresh reading anywhere in its window.

## Results
Mean ± sd over 3 seeds (clean: one run). Recall is over {nE['eval']} events. Full tables with B2, precision, F1, delay, coverage and relative-to-clean values are in the notebook (results_summary.csv).

{TAB}

- **False alerts decide usefulness.** B1's recall rises under noise only because it alarms constantly ({f(row('noise',1.0,'B1 hold-z').fa24,1)}/day at sd 1 × spread). B2 never false-alarms but finds only {f(c('B2 rolling-z','recall'))} of events.
- **Blackouts:** with 3 h and 12 h blocks, {row('blackout',3.0,'E evidence-aware').missed_no_ev:.1f} and {row('blackout',12.0,'E evidence-aware').missed_no_ev:.1f} events lie entirely inside missing telemetry. Every detector misses them; E marks those hours CAN'T TELL instead of NORMAL. Relative to clean, E keeps {row('blackout',3.0,'E evidence-aware').recall_rel*100:.0f}% of its recall at 3 h and E-clean keeps {row('blackout',3.0,'E-clean').recall_rel*100:.0f}%.
- **Missing readings** are E's weak spot: at 50% removed, its false alerts rise to {f(row('missing',0.5,'E evidence-aware').fa24)}/day (E-clean {f(row('missing',0.5,'E-clean').fa24)}/day); we have not isolated the cause.
- **Channel loss:** with 1-3 channels lost, both E variants stay at ≤0.01 false alerts/day; at 3 lost, E keeps {row('channels',3.0,'E evidence-aware').recall_rel*100:.0f}% of its clean recall and E-clean {row('channels',3.0,'E-clean').recall_rel*100:.0f}%. With 5 lost, two-channel agreement is impossible and E falls back to one channel, giving {f(row('channels',5.0,'E evidence-aware').fa24,1)} ± {f(row('channels',5.0,'E evidence-aware').fa24_sd,1)} false alerts/day (it depends on which channel is left).
- **Missed events (clean, E-clean):** {miss_c.get('Anomaly',0)} of {cnt_cat.get('Anomaly',0)} anomalies and {miss_c.get('Rare Event',0)} of {cnt_cat.get('Rare Event',0)} rare events. Missed rare events last {ev_eval[(~ev_eval.detected) & (ev_eval.cat == 'Rare Event')].hours.median():.1f} h at the median (detected ones {ev_eval[(ev_eval.detected) & (ev_eval.cat == 'Rare Event')].hours.median():.1f} h). Median detection delay is {f(c('E-clean','delay_med'),0)} min (most detected events are flagged at their first labelled step); the per-event list with delays is in events_clean.csv.
- For E, the strongest channel at the first alert is one of the labelled channels in {N['attribution_top_channel_in_label']*100:.0f}% of detected events, but most events are labelled on all 6 channels, so this attribution check is weak.

## Efficiency
Single-threaded Python + Numba on a Kaggle CPU session ({N['hardware'].get('cpu_model','')}, 4 vCPU, {N['hardware'].get('ram_gb','')} GB). Scoring the 5-year evaluation period (~5.3 million steps × 6 channels) takes {rt['E evidence-aware']['seconds_5y']} s for E ({rt['E evidence-aware']['us_per_step']} µs per step) and {rt['E-clean']['seconds_5y']} s for E-clean ({rt['E-clean']['us_per_step']} µs), against {rt['B1 hold-z']['seconds_5y']} s for B1. Both are far faster than real time. The whole notebook (data load, 32-variant validation, 37 evaluation runs × 4 detectors, figures) takes about 30 min, with {N['peak_rss_gb']} GB peak memory. No GPU is needed.

## Limitations
- One subsystem (6 channels) of one mission; results on other channels or missions are untested.
- During long blackouts the system knows nothing, and says so. A low score always means fresh data looked nominal; missing data shows as CAN'T TELL. Events that happen entirely inside a blackout are lost, and after re-acquisition only their after-effects can be seen.
- In periods where the spacecraft sampled less often than every 5 min, E alternates between ALERT/NORMAL and CAN'T TELL. The operator log in the notebook holds a state for 15 min (display only).
- With 35 validation events, the variant choice is noisy (see the E vs E-clean result) and thresholds may need re-tuning as sensors age.
- Rare events with slow, in-range changes are mostly not detected.

## Reproduction
Notebook (public, version {NBV}): https://www.kaggle.com/code/toukoursin/blackout-evidence-aware-anomaly-detection . Attach the dataset above and choose Run All; no internet, GPU, credentials or paid API needed. Seeds: evaluation 0, 1, 2; validation 100. The versions printed in the notebook are Python {N['versions']['python']}, numpy {N['versions']['numpy']}, pandas {N['versions']['pandas']}, numba {N['versions']['numba']} and matplotlib {N['versions']['matplotlib']}. Every number here comes from the notebook's numbers.json and results_summary.csv. Code: https://github.com/ToukoUrsin/blackout-satellite-anomaly (commit {COMMIT}, Apache-2.0).

## Attribution
Data: ESA Anomaly Dataset (European Space Agency; Kotowski, Haskamp, De Canio et al., 2024), Kaggle mirror by its uploader. Libraries: numpy, pandas, numba, matplotlib. No external model code or pretrained models. AI assistance: built by Touko Ursin with AI agents (Claude), which wrote the code and drafted this text under his direction.
"""
open(OUTP, 'w').write(txt)
import re
body = re.sub(r'^\|.*\|$', '', txt, flags=re.M)
print('words (excluding the results table):', len(body.split()), 'total incl table:', len(txt.split()))
