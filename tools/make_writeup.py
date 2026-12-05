import json, sys, re, pandas as pd, numpy as np
D = sys.argv[1]; OUTP = sys.argv[2]; NBV = sys.argv[3]; COMMIT = sys.argv[4]
N = json.load(open(f'{D}/numbers.json')); S = pd.read_csv(f'{D}/results_summary.csv'); EV = pd.read_csv(f'{D}/events_clean.csv')
V = pd.read_csv(f'{D}/validation_variants.csv'); VC = json.load(open(f'{D}/validation_choice.json'))
B1, B2, EE, EC, NA = 'B1 hold-z', 'B2 rolling-z', 'E evidence-aware', 'E-clean', 'E no noise scaling'
def row(cond, level, m):
    q = S[(S.cond == cond) & (S.method == m) & ((S.level == level) if level is not None else S.level.isna())]
    return q.iloc[0]
def f(x, d=2): return f'{x:.{d}f}'
def fa_(v): return f'{v:.3f}' if v < 0.1 else (f'{v:.2f}' if v < 10 else f'{v:.1f}')
def pm(r, col, sdcol, fmt):
    v = fmt(r[col]); sd = r[sdcol]
    return v if pd.isna(sd) or sd == 0 else v + '±' + fmt(sd)
c = lambda m, col: row('clean', None, m)[col]
CONDS = [('clean', None, 'clean')] + [('missing', p, f'missing {int(p*100)}%') for p in (0.2, 0.5, 0.8)] + \
        [('blackout', h, f'blackouts {h:g} h') for h in (0.5, 3.0, 12.0)] + \
        [('noise', k, f'noise {k:g}×spread') for k in (0.25, 0.5, 1.0)] + [('channels', x, f'{int(x)} of 6 channels lost') for x in (1.0, 3.0, 5.0)]
dis = [(cc, l) for cc, l, _ in CONDS if cc != 'clean']
# Table 1: clean
t1 = ['| Detector (clean 2009-2013) | Recall | Recall, alarm starts in window | Precision | F1 | False alerts / 24 h | Delay median / mean (min) | Missed |', '|---|---|---|---|---|---|---|---|']
for m, nm in ((B1, 'B1 z-score, last value held'), (B2, 'B2 rolling 7-day z-score'), (EE, '**E evidence-aware (pre-declared)**'), (EC, 'E-clean (best on clean validation)'), (NA, 'E without noise scaling (ablation)')):
    r = row('clean', None, m)
    t1.append(f'| {nm} | {f(r.recall)} | {f(r.recall_onset)} | {f(r.precision)} | {f(r.f1)} | {fa_(r.fa24)} | {f(r.delay_med,0)} / {f(r.delay_mean,0)} | {int(r.missed)} |')
# Table 2: disrupted, recall and false alerts
t2 = ['| Condition | B1 recall | B1 FA/24h | B2 recall | E recall (% of clean) | E FA/24h | E-clean recall (% of clean) | E-clean FA/24h |', '|---|---|---|---|---|---|---|---|']
for cc, l, nm in CONDS[1:]:
    cells = []
    for m in (B1, B2, EE, EC):
        r = row(cc, l, m)
        rc = pm(r, 'recall', 'recall_sd', lambda v: f(v))
        if m in (EE, EC) and cc != 'clean': rc += f' ({r.recall_rel*100:.0f}%)'
        cells += [rc] if m == B2 else [rc, pm(r, 'fa24', 'fa24_sd', fa_)]
    t2.append(f'| {nm} | ' + ' | '.join(cells) + ' |')
# Table 3: E details per condition
t3 = ['| Condition | E precision | E delay median / mean (min) | E missed (no evidence) | Coverage | E CAN\'T TELL |', '|---|---|---|---|---|---|']
for cc, l, nm in CONDS:
    r = row(cc, l, EE); b1 = row(cc, l, B1); b2 = row(cc, l, B2)
    dm = '-' if pd.isna(r.delay_med) else f'{f(r.delay_med,0)} / {f(r.delay_mean,0)}'
    t3.append(f'| {nm} | {f(r.precision)} | {dm} | {r.missed:.1f} ({r.missed_no_ev:.1f}) | {r.coverage*100:.0f}% | {r.cant_tell*100:.0f}% |')
TAB = '\n'.join(t1) + '\n\n' + '\n'.join(t2) + '\n\n' + '\n'.join(t3)
nE = N['events']; ev = EV[EV.method == EC]; cnt = ev.groupby('cat').size().to_dict(); miss = ev[~ev.detected].groupby('cat').size().to_dict()
better_c = sum(row(cc, l, EC).f1 > row(cc, l, EE).f1 for cc, l in dis)
e_vs_b2 = sum(row(cc, l, EE).f1 > row(cc, l, B2).f1 for cc, l in dis)
ec_vs_b2 = sum(row(cc, l, EC).f1 > row(cc, l, B2).f1 for cc, l in dis)
blk1 = row('blackout', 3.0, B1); blkE = row('blackout', 3.0, EE)
rt = N['runtime']; DG = N['diag_missing']
cfgm = lambda cfg: V[(V.norm == cfg['norm']) & (V.jump == cfg['jump']) & (V.x == cfg['x']) & (V.agg_k == cfg['agg_k']) & (V.smooth == cfg['smooth'])].iloc[0]
stabE = cfgm(N['E_variant']).f1_valB_from_valA; stabC = cfgm(N['E_clean_variant']).f1_valB_from_valA
cmp = lambda a, b: 'higher than' if a > b + 1e-9 else ('lower than' if a < b - 1e-9 else 'equal to')
nz = lambda k: row('noise', k, NA)
RR = pd.read_csv(f'{D}/results_runs.csv')
r5 = RR[(RR.cond == 'channels') & (RR.level == 5.0) & (RR.method == EE)]
CH5 = ', '.join(f"channel {sorted(set([41,42,43,44,45,46]) - set(json.loads(i)['dropped']))[0]}: {fa_(v)}" for i, v in zip(r5['info'], r5.fa_per_24h))
txt = f"""## Summary
A causal anomaly detector for real spacecraft telemetry that outputs **ALERT**, **NORMAL** or **CAN'T TELL** every 30 s and never outputs NORMAL when no channel has reported in the last 5 minutes. Trained on 2000-2004; variant and thresholds chosen on 2005-2008; scored on 2009-2013 ({nE['eval']} labelled events), clean and under 12 disruption settings × 3 seeds.

- **Clean data:** the pre-declared detector **E** finds {f(c(EE,'recall'))} of events with precision {f(c(EE,'precision'))} and {fa_(c(EE,'fa24'))} false alerts per day. Its F1 ({f(c(EE,'f1'))}) is {cmp(c(EE,'f1'), c(B2,'f1'))} the rolling baseline B2 ({f(c(B2,'f1'))}). **E-clean** (best on clean validation) reaches F1 {f(c(EC,'f1'))} (recall {f(c(EC,'recall'))}, precision {f(c(EC,'precision'))}), but our selection rule did not pick it. The naive baseline B1 raises {fa_(c(B1,'fa24'))} false alerts per day; on 2005-2008 the same threshold raised {VC['VAL'][B1]['fa_per_24h']:.3f}.
- **Blackouts:** with 3 h blackouts covering 25% of time, B1 and B2 output NORMAL with no fresh telemetry during {blk1.normal_wo_ev*100:.0f}% of the period. E outputs CAN'T TELL there instead. (By design: the same 5-minute rule defines both.)
- **Noise:** at sd 0.5 × channel spread, B1 raises {fa_(row('noise',0.5,B1).fa24)} false alerts per day; E and B2 raise none. Without E's noise scaling (ablation, own validation threshold) false alerts are {fa_(nz(0.5).fa24)}/day at 0.5× and {fa_(nz(1.0).fa24)}/day at 1×. The ablation also has higher clean precision ({f(c(NA,'precision'))} vs {f(c(EE,'precision'))}) and fewer false alerts with missing readings, so on these data the scaling is a net cost except under heavy noise.
- **Negative results:** E beats B2 on F1 in {e_vs_b2} of 12 disrupted settings (E-clean in {ec_vs_b2}). E-clean beats E in {better_c} of 12, so validation picked the less robust variant.

## Data
ESA Anomaly Dataset v1.0 (Kotowski et al., 2024, arXiv:2406.17826, https://zenodo.org/records/12528696), **licence CC BY 3.0 IGO**, read from the Kaggle mirror https://www.kaggle.com/datasets/sammahoney/esa-anomaly-dataset. **Mission1, channels 41-46** (one subsystem; values anonymised and normalised by ESA), 2000-01-01 to 2014-01-01 UTC. Each channel is placed on a 30 s grid by keeping the last raw reading in each bin (about 5% of raw readings share a bin with a later reading and are dropped); empty bins stay missing. Grid coverage: {N['raw_coverage']*100:.1f}% overall. Targets: the labelled "Anomaly" and "Rare Event" annotations on these channels: train {nE['train']}, validation {nE['val']}, evaluation {nE['eval']} ({cnt.get('Anomaly',0)} anomalies, {cnt.get('Rare Event',0)} rare events). The 4 labelled communication gaps (training) are not scored. All telemetry and labels are real; every disruption is artificial and added by the notebook.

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
Clean evaluation, {nE['eval']} events:

{{t1_}}

Disrupted, mean±sd over 3 seeds (B2 raised 0 false alerts in every condition):

{{t2_}}

E per condition (others: results_summary.csv):

{{t3_}}

- B1's recall rises under noise only because it alarms constantly. B2 never false-alarms but stays at recall {f(c(B2,'recall'))}.
- **Blackouts:** {row('blackout',3.0,EE).missed_no_ev:.1f} (3 h) and {row('blackout',12.0,EE).missed_no_ev:.1f} (12 h) events lie entirely inside missing telemetry; no detector can see them.
- **Noise:** E stays quiet at the cost of recall ({row('noise',1.0,EE).recall_rel*100:.0f}-{row('noise',0.25,EE).recall_rel*100:.0f}% of clean): a noisier channel needs a larger deviation to alarm.
- **Missing readings:** {{MISS_}}
- **Channel loss:** with 5 lost, two-channel agreement is impossible and E falls back to the one remaining channel; false alerts per day by remaining channel: {CH5}.
- **Missed events (clean, E-clean):** {miss.get('Anomaly',0)} of {cnt.get('Anomaly',0)} anomalies, {miss.get('Rare Event',0)} of {cnt.get('Rare Event',0)} rare events. Missed rare events last {ev[(~ev.detected) & (ev['cat'] == 'Rare Event')].hours.median():.1f} h at the median (detected: {ev[(ev.detected) & (ev['cat'] == 'Rare Event')].hours.median():.1f} h). Median delay is near 0 because most detected events are one-step labels; the means show the tail.

## Efficiency
Python + Numba on a Kaggle CPU session ({N['hardware'].get('cpu_model','')}, 4 vCPU, {N['hardware'].get('ram_gb','')} GB). Scoring the 5-year evaluation period (~5.3 million steps × 6 channels, one thread) takes {rt[EE]['seconds_5y']} s for E ({rt[EE]['us_per_step']} µs per step), {rt[EC]['seconds_5y']} s for E-clean and {rt[B1]['seconds_5y']} s for B1. The whole notebook takes about 31 min (validation uses a 4-process pool). Peak memory {N['peak_rss_gb']} GB (main process), {N['peak_rss_largest_worker_gb']} GB (largest worker). No GPU.

## Limitations
- One subsystem of one mission; untested elsewhere.
- During long blackouts the detector knows nothing and says so. A NORMAL always rests on at least one reading from the last 5 minutes, but with one channel left it rests on that channel alone, with no warning. Events entirely inside a blackout are lost; single-channel faults cannot pass two-channel agreement.
- Where the spacecraft sampled less often than every 5 min, E alternates between a verdict and CAN'T TELL; the operator log holds non-ALERT states for 15 min.
- Noise scaling was never a validation choice; we did not add it to the grid after seeing the ablation, since that would select on evaluation data.
- Labelled windows overlap in places (id_34 lies inside the 681 h id_134), so an alarm there counts as a detection, not a false alert.
- Selection is noisy: with a threshold set on 2005-2006 only, F1 on 2007-2008 was {stabE:.2f} for E and {stabC:.2f} for E-clean (vs {cfgm(N['E_variant']).f1_clean:.2f} and {cfgm(N['E_clean_variant']).f1_clean:.2f} on full validation).

## Reproduction
Public notebook, version {NBV}: https://www.kaggle.com/code/toukoursin/blackout-evidence-aware-anomaly-detection . Run All with the dataset above attached; no internet, GPU, credentials or paid API. Seeds: evaluation 0, 1, 2; validation 100. Versions: Python {N['versions']['python']}, numpy {N['versions']['numpy']}, pandas {N['versions']['pandas']}, numba {N['versions']['numba']}, matplotlib {N['versions']['matplotlib']}. Every number here comes from files written by that version. Code: https://github.com/ToukoUrsin/blackout-satellite-anomaly (commit {COMMIT}, Apache-2.0).

## Attribution
Data: ESA Anomaly Dataset (European Space Agency; Kotowski, Haskamp, De Canio et al., 2024), CC BY 3.0 IGO; Kaggle mirror by its uploader. Libraries: numpy, pandas, numba, matplotlib. No external model code or pretrained models. AI assistance: built by Touko Ursin with AI agents (Claude), which wrote the code and drafted this text under his direction.
"""
MISS = sys.argv[5] if len(sys.argv) > 5 else 'TODO'
txt = txt.replace('{t1_}', '\n'.join(t1)).replace('{t2_}', '\n'.join(t2)).replace('{t3_}', '\n'.join(t3)).replace('{MISS_}', MISS)
open(OUTP, 'w').write(txt)
tab_lines = [l for l in txt.split('\n') if l.startswith('|')]
body = re.sub(r'^\|.*\|$', '', txt, flags=re.M)
print('words: prose', len(body.split()), 'tables', len(' '.join(tab_lines).replace('|', ' ').split()), 'total', len(txt.replace('|', ' ').split()))
print('DIAG', json.dumps(DG))
for cc, l in [('missing', 0.2), ('missing', 0.5), ('missing', 0.8)]:
    print(cc, l, {m: (round(row(cc, l, m).fa24, 3), round(row(cc, l, m).precision, 3)) for m in (B1, B2, EE, EC, NA)})
