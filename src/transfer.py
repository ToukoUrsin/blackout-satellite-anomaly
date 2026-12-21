# %% [markdown]
# # BLACKOUT transfer test: the frozen detector on ESA telemetry it has never seen
# Companion to the main notebook (https://www.kaggle.com/code/toukoursin/blackout-evidence-aware-anomaly-detection).
# The main study developed the detector on Mission1 channels 41-46 (subsystem_5). Its 2009-2013 evaluation labels are now exposed to us, so they
# cannot be an untouched test any more. Here both detector variants are **frozen** (settings copied from the main notebook, written down in
# PREREG.md and committed before this notebook first ran) and applied once to five channel groups of a **different subsystem (subsystem_6)**
# that no earlier run of ours ever loaded. Only statistics (training 2000-2004) and alert thresholds (validation 2005-2008, same rule) are fitted
# per group; nothing is tuned on the 2009-2013 period.
#
# * Data: ESA Anomaly Dataset v1.0 (Kotowski et al. 2024, arXiv:2406.17826, Zenodo 12528696; CC BY 3.0 IGO), Mission1. Real telemetry and annotations; disruptions are artificial.
# * Code licence: Apache-2.0. Built by Touko Ursin with AI agents (Claude). Kaggle CPU session, no GPU, no internet, no credentials.

# %%
import os, sys, glob, json, time, platform, resource, warnings
import numpy as np, pandas as pd
import numba
from numba import njit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import multiprocessing as mp
T_START = time.time()
def tick(msg):
    print(f'[{time.time()-T_START:7.1f}s] {msg}', flush=True)
OUT = '/kaggle/working' if os.path.exists('/kaggle/working') else os.path.abspath('out')
os.makedirs(OUT, exist_ok=True)
SMOKE = False            # True: one small group, one seed (pipeline check only)
SEEDS = [0, 1, 2]
np.random.seed(0)
VERSIONS = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
            'numba': numba.__version__, 'matplotlib': matplotlib.__version__}
HW = {'machine': platform.machine(), 'cpus': os.cpu_count()}
try:
    HW['cpu_model'] = [l.split(':')[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][0]
    HW['ram_gb'] = round(int([l.split()[1] for l in open('/proc/meminfo') if l.startswith('MemTotal')][0]) / 2**20, 1)
except Exception:
    pass
print(VERSIONS, HW)

# %% [markdown]
# ## 1. Pre-registered design (copied from PREREG.md)
# * **Groups.** Every physical group of Mission1 subsystem_6 with at least 4 target channels, as listed in the dataset's channels.csv: group 3 (channels 12, 13, 19, 20, 27, 28, 36, 37),
#   group 4 (14, 21, 29, 30, 38), group 5 (17, 18, 25, 26, 34, 35), group 6 (16, 24, 32, 33, 40), group 7 (15, 22, 23, 31, 39). Chosen from channels.csv alone, before any detector ran on them.
#   Channels 41-46 (the development group) are re-run as a reproduction check of the main notebook and are **excluded** from the transfer results.
# * **Frozen detectors** (settings from the main notebook, not re-selected):
#   **E-clean** = level + jump + cross-check, fixed training statistics, two-channel agreement, smoothing 0.6, noise scaling on. In the main notebook this is the variant with the best clean-validation F1 (2005-2008).
#   **E (submitted)** = level only, otherwise the same. In the main notebook this is the variant the submitted rule picked (best mean validation F1 over clean + 4 disrupted copies).
#   Disclosure: E-clean also scored higher than E on the (now exposed) 41-46 evaluation period; that is why both are frozen and both are reported.
# * **Baselines**: B1 (z-score, last value held) and B2 (rolling 7-day z-score), unchanged.
# * **Per group**: statistics on nominal 2000-2004 data; each detector's threshold = highest validation recall with at most one false-alert episode per 7 days on clean 2005-2008 data (unchanged rule).
# * **Evaluation**: 2009-2013, clean and 12 disruptions x 3 seeds (missing 20/50/80%; blackouts 0.5/3/12 h covering 25% of time; noise 0.25/0.5/1 x spread; channels lost: 1, half (rounded down), all but one).
#   Event matching, episodes, precision and false-alert rate exactly as in the main notebook.
# * **Primary comparison** (stated before the run): pooled event-F1 of E-clean minus B2 on clean 2009-2013 data over the five held-out groups, with a 95% bootstrap interval
#   (resampling calendar months, 2000 draws). Secondary: the same for E, and for each disruption condition (seed-averaged). All other numbers are descriptive.
# * **Pooling**: a labelled event that spans channels of several groups is scored once per group (it is a separate detection task for each group's detector); unique event counts are reported too.

# %%
GROUPS = {'dev 41-46': [41, 42, 43, 44, 45, 46],
          'g3': [12, 13, 19, 20, 27, 28, 36, 37], 'g4': [14, 21, 29, 30, 38], 'g5': [17, 18, 25, 26, 34, 35],
          'g6': [16, 24, 32, 33, 40], 'g7': [15, 22, 23, 31, 39]}
HELD_OUT = ['g3', 'g4', 'g5', 'g6', 'g7']
CFG_E = dict(norm='fixed', cal=0.999, jump=False, x=False, agg_k=2, smooth=0.6, adapt=True)
CFG_EC = dict(norm='fixed', cal=0.999, jump=True, x=True, agg_k=2, smooth=0.6, adapt=True)
if SMOKE:
    GROUPS = {'dev 41-46': GROUPS['dev 41-46']}; HELD_OUT = ['dev 41-46']; SEEDS = [0]   # smoke uses the already-exposed development group only
BASE = (glob.glob('/kaggle/input/**/ESA-Mission1/ESA-Mission1', recursive=True) + glob.glob('data/ESA-Mission1'))[0]
STEP = 30
DAY = 86400 // STEP
T0 = pd.Timestamp('2000-01-01', tz='UTC'); T1 = pd.Timestamp('2014-01-01', tz='UTC')
N = int((T1 - T0).total_seconds() // STEP)
SPLITS = {'train': ('2000-01-01', '2005-01-01'), 'val': ('2005-01-01', '2009-01-01'), 'eval': ('2009-01-01', '2014-01-01')}
SPL = {k: (int((pd.Timestamp(a, tz='UTC') - T0).total_seconds() // STEP), int((pd.Timestamp(b, tz='UTC') - T0).total_seconds() // STEP))
       for k, (a, b) in SPLITS.items()}
a_tr, b_tr = SPL['train']; a_v, b_v = SPL['val']; a_e, b_e = SPL['eval']
LAB = pd.read_csv(f'{BASE}/labels.csv', parse_dates=['StartTime', 'EndTime']).merge(pd.read_csv(f'{BASE}/anomaly_types.csv'), on='ID')
for col in ('StartTime', 'EndTime'):
    if LAB[col].dt.tz is None:
        LAB[col] = LAB[col].dt.tz_localize('UTC')
def split_of(s):
    for k in ('train', 'val', 'eval'):
        a, b = SPL[k]
        if a <= s < b:
            return k

# %% [markdown]
# ## 2. Detector, metric and disruption code (verbatim from the main notebook, version 4)
# One change: `evaluate` also returns, for the bootstrap, each event's start and detection flag and each false-alert episode's start.
# `disrupt` and the statistics use the current group's channels (globals set per group below).

# %%
RW = 7
def roll_stats(Xs):
    n = Xs.shape[0]; nd = -(-n // DAY)
    P = np.full((nd * DAY, C), np.nan, np.float32); P[:n] = Xs
    R = P.reshape(nd, DAY, C)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        dm = np.nanmedian(R, 1)
        dmad = 1.4826 * np.nanmedian(np.abs(R - dm[:, None, :]), 1)
    rm = pd.DataFrame(dm).shift(1).rolling(RW, min_periods=1).median().values
    rs = pd.DataFrame(dmad).shift(1).rolling(RW, min_periods=1).median().values
    rm = np.where(np.isnan(rm), MED, rm)
    rs = np.where(np.isnan(rs), MAD, np.maximum(rs, 0.5 * MAD))
    roff = rm - np.median(rm, 1, keepdims=True)
    return rm.astype(np.float64), rs.astype(np.float64), roff.astype(np.float64)

def fixed_stats(Xs):
    nd = -(-Xs.shape[0] // DAY)
    return np.tile(MED, (nd, 1)), np.tile(MAD, (nd, 1)), np.tile(OFF0, (nd, 1))

# %% [markdown]
# ## 4. Detectors
# * **B1 hold-z** (naive baseline): z-score against the training median and spread; a missing reading is replaced by the last value received (causal hold). Score = largest channel |z|.
# * **B2 rolling-z** (stronger naive baseline): z-score against the causal 7-day rolling statistics, on channels that reported at this step; no reading -> score 0.
# * **E evidence-aware** (ours). Per channel, on fresh readings only:
#   1. *level*: rolling z-score (as B2);
#   2. *jump*: change since that channel's previous reading, divided by the change expected for that much elapsed time (learned on training data, so a reading after a long gap is not over-alarmed);
#   3. *cross-check*: distance from the median of the sibling channels, after removing each channel's rolling offset.
#   Each part is scaled by its 99.9th percentile on nominal training data. Scales are multiplied by a running (~3 h) estimate of the
#   channel's current step-to-step noise relative to training, so added sensor noise raises the bar instead of raising alarms.
#   When no channel has a reading in the last 5 minutes the output is **CAN'T TELL** (NaN), never NORMAL.

# %%
@njit(cache=True)
def interp_spread(dt, sdt, ssp, c):
    if dt <= sdt[0]:
        return ssp[0, c]
    for i in range(1, sdt.shape[0]):
        if dt <= sdt[i]:
            w = (np.log(dt) - np.log(sdt[i - 1])) / (np.log(sdt[i]) - np.log(sdt[i - 1]))
            return ssp[i - 1, c] * (1 - w) + ssp[i, c] * w
    return ssp[-1, c]

@njit(cache=True)
def score_E(X, rmed, rsc, roff, s2, sdt, ssp, d1, q, fresh, agg_k, smooth, use_jump, use_x, adapt, day, out_comp, top):
    n, C = X.shape
    last_v = np.full(C, np.nan); last_t = np.full(C, -10**9, np.int64)
    ch_score = np.zeros(C); ch_t = np.full(C, -10**9, np.int64)
    ew = d1.copy()
    a_ad = 1.0 - np.exp(-1.0 / 360.0)
    score = np.full(n, np.nan); nfresh = np.zeros(n, np.int32)
    sm = np.nan
    d = np.empty(C); tmp = np.empty(C)
    for t in range(n):
        dd = t // day
        m = 0
        for c in range(C):
            v = X[t, c]
            if not np.isnan(v):
                d[m] = v - roff[dd, c]; m += 1
            elif t - last_t[c] < fresh and not np.isnan(last_v[c]):
                d[m] = last_v[c] - roff[dd, c]; m += 1
        medv = np.nan
        if use_x and m >= 3:
            tmp[:m] = np.sort(d[:m])
            medv = tmp[(m - 1) // 2] if m % 2 == 1 else 0.5 * (tmp[m // 2 - 1] + tmp[m // 2])
        for c in range(C):
            v = X[t, c]
            if np.isnan(v):
                continue
            mult = 1.0
            if adapt:
                if t - last_t[c] == 1 and not np.isnan(last_v[c]):
                    ew[c] = (1 - a_ad) * ew[c] + a_ad * abs(v - last_v[c])
                mult = max(1.0, ew[c] / d1[c])
            r0 = abs(v - rmed[dd, c]) / (rsc[dd, c] * mult) / q[0]
            r1 = 0.0
            if use_jump and not np.isnan(last_v[c]):
                r1 = abs(v - last_v[c]) / (interp_spread(float(t - last_t[c]), sdt, ssp, c) * mult) / q[1]
            r2 = 0.0
            if not np.isnan(medv):
                r2 = abs((v - roff[dd, c]) - medv) / (s2[c] * mult) / q[2]
            if out_comp.shape[0] > 1:
                out_comp[t, c, 0] = r0; out_comp[t, c, 1] = r1; out_comp[t, c, 2] = r2
            ch_score[c] = max(r0, max(r1, r2)); ch_t[c] = t
            last_v[c] = v; last_t[c] = t
        k = 0; best = -1.0; bc = -1
        for c in range(C):
            if t - ch_t[c] < fresh:
                tmp[k] = ch_score[c]; k += 1
                if ch_score[c] > best:
                    best = ch_score[c]; bc = c
        nfresh[t] = k
        top[t] = bc
        if k == 0:
            sm = np.nan
            continue
        srt = np.sort(tmp[:k])
        a = srt[k - agg_k] if k >= agg_k else srt[k - 1]
        if np.isnan(sm) or smooth <= 0:
            sm = a
        else:
            sm = smooth * sm + (1 - smooth) * a
        score[t] = sm
    return score, nfresh

FRESH = 10  # steps: a reading counts as fresh for 5 minutes (raw sampling is sparser than 30 s in some periods)
def run_E(Xs, cfg, stats=None, comp=False):
    if stats is None:
        stats = roll_stats(Xs) if cfg['norm'] == 'roll' else fixed_stats(Xs)
    rm, rs, roff = stats
    oc = np.full((Xs.shape[0], C, 3), np.nan, np.float32) if comp else np.zeros((1, 1, 1), np.float32)
    top = np.full(Xs.shape[0], -1, np.int8)
    s, nf = score_E(Xs.astype(np.float64), rm, rs, roff, S2, STALE_DT, STALE_SP, D1, np.asarray(cfg['q'], np.float64),
                    FRESH, cfg['agg_k'], cfg['smooth'], cfg['jump'], cfg['x'], cfg['adapt'], DAY, oc, top)
    return (s, nf, top, oc) if comp else (s, nf, top)

def run_B1(Xs, stats=None):
    H = pd.DataFrame(Xs).ffill().values
    Z = np.abs(H - MED) / MAD
    return np.nanmax(np.where(np.isnan(Z), -np.inf, Z), 1).clip(0), None, np.nanargmax(np.where(np.isnan(Z), -np.inf, Z), 1)

def run_B2(Xs, stats=None):
    rm, rs, _ = stats if stats is not None else roll_stats(Xs)
    dd = np.arange(Xs.shape[0]) // DAY
    Z = np.abs(Xs - rm[dd]) / rs[dd]
    Zf = np.where(np.isnan(Z), -np.inf, Z)
    s = Zf.max(1); s[~np.isfinite(s)] = 0.0
    return s, None, Zf.argmax(1)



# %%
MERGE, TOL, CHUNK = 20, 60, 720
def episodes(alert):
    a = np.flatnonzero(alert)
    if a.size == 0:
        return np.zeros((0, 2), np.int64)
    br = np.flatnonzero(np.diff(a) > MERGE)
    st = np.r_[a[0], a[br + 1]]; en = np.r_[a[br], a[-1]]
    out = []
    for s0, e0 in zip(st, en):
        for c0 in range(s0, e0 + 1, CHUNK):
            out.append((c0, min(e0, c0 + CHUNK - 1)))
    return np.array(out, np.int64)

def _cover(intervals, lo, hi):
    n = hi - lo
    d = np.zeros(n + 1, np.int64)
    for s, e in intervals:
        s = max(s, lo) - lo; e = min(e, hi - 1) - lo
        if e >= s:
            d[s] += 1; d[e + 1] -= 1
    return np.r_[0, np.cumsum(np.cumsum(d[:-1]) > 0)]

def evaluate(score, lo, hi, thr, evs=None, gaps=None, nfresh=None, top=None, detail=False):
    evs = TARGET if evs is None else evs; gaps = GAPS if gaps is None else gaps
    s = np.where(np.isnan(score), -np.inf, score)
    ep = episodes(s >= thr) + lo
    E = evs[(evs.s >= lo) & (evs.s < hi)]
    win = np.stack([E.s.values, np.minimum(E.e.values + TOL, hi - 1)], 1).astype(np.int64) if len(E) else np.zeros((0, 2), np.int64)
    gw = gaps[(gaps.s < hi) & (gaps.e >= lo)][['s', 'e']].values
    det = np.zeros(len(win), bool); onset = np.zeros(len(win), bool); delays = []; noev = np.zeros(len(win), bool); first = np.full(len(win), -1)
    for i, (ws, we) in enumerate(win):
        j = np.searchsorted(ep[:, 1], ws, 'left') if len(ep) else 0
        if j < len(ep) and ep[j, 0] <= we:
            det[i] = True; onset[i] = ep[j, 0] >= ws; delays.append(max(0, int(ep[j, 0]) - int(ws)) * STEP / 60.0); first[i] = max(ep[j, 0], ws)
        elif nfresh is not None and nfresh[ws - lo:we - lo + 1].max() == 0:
            noev[i] = True
    cw = _cover(win, lo, hi); cg = _cover(gw, lo, hi)
    es = ep[:, 0] - lo; ee = ep[:, 1] - lo
    matched = (cw[ee + 1] - cw[es]) > 0
    ingap = (cg[ee + 1] - cg[es]) > 0
    fa = int((~matched & ~ingap).sum())
    days = (hi - lo) * STEP / 86400.0
    n_ep = int((~ingap).sum())
    rec = float(det.mean()) if len(det) else 0.0
    prec = float(det.sum() / (det.sum() + fa)) if det.sum() + fa > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    m = {'events': int(len(det)), 'detected': int(det.sum()), 'missed': int((~det).sum()), 'missed_no_evidence': int(noev.sum()),
         'recall': rec, 'recall_onset': float(onset.mean()) if len(onset) else 0.0, 'precision': prec, 'f1': f1, 'false_alerts': fa, 'fa_per_24h': fa / days, 'episodes': n_ep,
         'delay_median_min': float(np.median(delays)) if delays else np.nan, 'delay_mean_min': float(np.mean(delays)) if delays else np.nan}
    m['_ev_s'] = win[:, 0].copy(); m['_det'] = det.copy(); m['_fa_s'] = (ep[:, 0][~matched & ~ingap]).copy()
    if detail:
        rows = []
        for i, (_, r) in enumerate(E.iterrows()):
            tc = CH[int(top[first[i] - lo])] if (top is not None and det[i] and top[first[i] - lo] >= 0) else None
            rows.append({'ID': r['ID'], 'cat': r['cat'], 'start': str(r.start)[:16], 'hours': round((r.e - r.s) * STEP / 3600, 2),
                         'label_channels': r['chans'], 'detected': bool(det[i]), 'alarm_started_in_window': bool(onset[i]),
                         'delay_min': round(max(0, int(first[i]) - int(win[i, 0])) * STEP / 60, 1) if det[i] else None,
                         'top_channel': tc, 'top_in_label': (tc in r['chans']) if tc is not None else None, 'no_evidence': bool(noev[i])})
        m['detail'] = rows
    return m

FA_BUDGET = 1 / 7  # false-alert episodes per 24 h that an operator is assumed to tolerate: one per week
def pick_threshold(score, lo, hi):
    """Highest event recall whose false-alert rate stays within FA_BUDGET on the given (validation) period; ties -> higher threshold."""
    s = score[~np.isnan(score)]
    cands = np.unique(np.quantile(s, np.r_[np.linspace(0.9, 0.999, 60), np.linspace(0.999, 0.99999, 80)]))
    best = None
    for th in cands:
        m = evaluate(score, lo, hi, th)
        if m['fa_per_24h'] > FA_BUDGET:
            continue
        key = (m['recall'], th)
        if best is None or key > best[0]:
            best = (key, th, m)
    if best is None:
        th = float(cands[-1]); return th, evaluate(score, lo, hi, th)
    return float(best[1]), best[2]


# %%
def disrupt(Xe, kind, level, seed):
    rng = np.random.default_rng(seed)
    Y = Xe.copy(); n = Y.shape[0]
    info = {}
    if kind == 'missing':
        Y[rng.random(Y.shape) < level] = np.nan
    elif kind == 'blackout':
        D = int(level * 3600 / STEP)
        nb = int(round(0.25 * n / D)); free = n - nb * D
        starts = np.sort(rng.choice(free, nb, replace=False)) + np.arange(nb) * D
        for s0 in starts:
            Y[s0:s0 + D] = np.nan
        info['blocks'] = int(nb)
    elif kind == 'noise':
        Y = Y + (rng.normal(0, 1, Y.shape) * (level * MAD)).astype(np.float32)
    elif kind == 'channels':
        if seed in SEEDS:   # evaluation: a different channel subset for each seed
            from itertools import combinations
            combos = list(combinations(range(C), int(level)))
            drop = np.array(combos[np.random.default_rng(int(level)).permutation(len(combos))[SEEDS.index(seed) % len(combos)]])
        else:               # validation (seed 100): random subset
            drop = rng.choice(C, int(level), replace=False)
        Y[:, drop] = np.nan
        info['dropped'] = [CH[i] for i in sorted(drop)]
    return Y, info


WARM = (RW + 1) * DAY
def seg(Xfull, lo, hi):
    return Xfull[lo - WARM:hi]

# %% [markdown]
# ## 3. One group, end to end
# Loads the group's channels onto the 30 s grid (last reading in each bin, empty bins stay missing), fits training statistics and the E part scales on
# nominal 2000-2004 data, sets every detector's threshold on clean 2005-2008 data, then scores 2009-2013 clean and under every disruption.

# %%
_tt = pd.DatetimeIndex(T0 + pd.to_timedelta(np.arange(a_e, b_e, dtype=np.int64) * STEP, unit='s'))
EV_MONTH = ((_tt.year - 2009) * 12 + _tt.month - 1).values.astype(np.int16)  # month index 0..59 of each evaluation step
del _tt

def run_group(gname):
    global CH, C, X, MED, MAD, OFF0, S2, STALE_DT, STALE_SP, D1, TARGET, GAPS
    t_g = time.time()
    CH = GROUPS[gname]; C = len(CH)
    X = np.full((N, C), np.nan, dtype=np.float32)
    for j, c in enumerate(CH):
        df = pd.read_pickle(f'{BASE}/channels/channel_{c}/channel_{c}')
        idx = df.index
        if idx.tz is None:
            idx = idx.tz_localize('UTC')
        k = ((idx - T0).total_seconds().values // STEP).astype(np.int64)
        ok = (k >= 0) & (k < N)
        X[k[ok], j] = df.iloc[:, 0].values[ok]
        del df
    lab = LAB[LAB.Channel.isin([f'channel_{c}' for c in CH])]
    ev = lab.groupby('ID').agg(start=('StartTime', 'min'), end=('EndTime', 'max'), cat=('Category', 'first')).reset_index()
    ev['s'] = ((ev.start - T0).dt.total_seconds() // STEP).astype(int)
    ev['e'] = ((ev.end - T0).dt.total_seconds() // STEP).astype(int)
    ev['split'] = ev.s.map(split_of)
    TARGET = ev[ev.cat.isin(['Anomaly', 'Rare Event'])].sort_values('s').reset_index(drop=True)
    GAPS = ev[ev.cat == 'Communication Gap'].sort_values('s').reset_index(drop=True)
    nev = {k: int((TARGET.split == k).sum()) for k in ('train', 'val', 'eval')}
    # training statistics (nominal steps: outside every labelled event of this group, 6 h margin)
    nominal = np.ones(N, bool)
    for s, e in zip(ev.s, ev.e):
        nominal[max(0, s - 720):e + 720] = False
    trn = np.zeros(N, bool); trn[a_tr:b_tr] = True
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        Xtr = X[trn & nominal]
        MED = np.nanmedian(Xtr, 0).astype(np.float64)
        MAD = np.maximum(1.4826 * np.nanmedian(np.abs(Xtr - MED), 0), 1e-4).astype(np.float64)
        OFF0 = MED - np.median(MED)
        dev = (Xtr - OFF0) - np.nanmedian(Xtr - OFF0, 1, keepdims=True)
        S2 = np.maximum(1.4826 * np.nanmedian(np.abs(dev - np.nanmedian(dev, 0)), 0), 1e-4).astype(np.float64)
        del dev, Xtr
        dts = np.array([1, 2, 4, 10, 30, 120, 480, 1440, 2880])
        Xn = np.where((nominal & trn)[:, None], X, np.nan)
        spread = np.array([1.4826 * np.nanmedian(np.abs(Xn[d:] - Xn[:-d]), 0) for d in dts])
        STALE_DT = dts.astype(np.float64)
        STALE_SP = np.maximum.accumulate(np.maximum(np.nan_to_num(spread, nan=1e-4), 1e-4), axis=0).astype(np.float64)
        D1 = np.nan_to_num(np.nanmean(np.abs(Xn[1:] - Xn[:-1]), 0), nan=1e-4).astype(np.float64)
        D1 = np.maximum(D1, 1e-6)
        del Xn
    # E part scales: 99.9th percentile of each part on nominal training data (fixed statistics)
    c0 = {'q': [1.0, 1.0, 1.0], 'agg_k': 1, 'smooth': 0.0, 'jump': True, 'x': True, 'adapt': False, 'norm': 'fixed'}
    _, _, _, comp = run_E(X[a_tr:b_tr], c0, comp=True)
    nm = nominal[a_tr:b_tr]
    q = [float(np.nanquantile(comp[nm][:, :, i], 0.999)) for i in range(3)]
    q = [v if np.isfinite(v) and v > 0 else 1.0 for v in q]
    del comp
    cE = dict(CFG_E, q=q); cEC = dict(CFG_EC, q=q)
    METHODS = {'B1 hold-z': run_B1, 'B2 rolling-z': run_B2,
               'E (submitted)': lambda Xs, st: run_E(Xs, cE, fixed_stats(Xs)),
               'E-clean': lambda Xs, st: run_E(Xs, cEC, fixed_stats(Xs))}
    ROLL_USERS = {'B2 rolling-z'}
    # thresholds on clean validation 2005-2008
    Xv = seg(X, a_v, b_v); stv = roll_stats(Xv)
    THR, VALM = {}, {}
    for name, fn in METHODS.items():
        s = fn(Xv, stv)[0][WARM:]
        THR[name], m = pick_threshold(s, a_v, b_v)
        VALM[name] = {k: v for k, v in m.items() if not k.startswith('_')}
    del Xv, stv
    # evaluation 2009-2013
    chan_levels = sorted({1, C // 2, C - 1})
    conds = [('clean', None)] + [('missing', p) for p in (0.2, 0.5, 0.8)] + [('blackout', h) for h in (0.5, 3, 12)] + \
            [('noise', k) for k in (0.25, 0.5, 1.0)] + [('channels', m) for m in chan_levels]
    rows, recs, timing = [], [], {}
    ev_month = {}
    for kind, level in conds:
        for seed in (SEEDS if kind != 'clean' else [0]):
            Xd = X.copy(); info = {}
            if kind != 'clean':
                Xd[a_e:b_e], info = disrupt(X[a_e:b_e], kind, level, seed)
            Xs = seg(Xd, a_e, b_e); del Xd
            obs = ~np.isnan(Xs[WARM:])
            t0 = time.perf_counter(); st = roll_stats(Xs); t_roll = time.perf_counter() - t0
            for name, fn in METHODS.items():
                t0 = time.perf_counter()
                s, nf, top = fn(Xs, st)
                dt = time.perf_counter() - t0 + (t_roll if name in ROLL_USERS else 0.0)
                s = s[WARM:]
                nf_eval = nf[WARM:] if nf is not None else obs.sum(1)
                m = evaluate(s, a_e, b_e, THR[name], nfresh=nf_eval)
                if kind == 'clean':
                    timing[name] = dt
                lvl = level if kind != 'channels' else {1: 'one', C // 2: 'half', C - 1: 'all but one'}[level]
                for es_, d_ in zip(m.pop('_ev_s'), m.pop('_det')):
                    recs.append((gname, kind, str(lvl), seed, name, 'ev', int(EV_MONTH[es_ - a_e]), int(d_)))
                fcount = np.bincount(EV_MONTH[m.pop('_fa_s') - a_e], minlength=60)
                for mo_ in np.flatnonzero(fcount):
                    recs.append((gname, kind, str(lvl), seed, name, 'fa', int(mo_), int(fcount[mo_])))
                rows.append({'group': gname, 'n_channels': C, 'method': name, 'cond': kind, 'level': str(lvl), 'level_value': level, 'seed': seed,
                             'info': json.dumps(info), 'coverage_cells': float(obs.mean()), 'cant_tell_frac': float(np.isnan(s).mean()), **m})
            del Xs, st
    res = {'group': gname, 'channels': CH, 'events': nev, 'event_ids_eval': sorted(TARGET[TARGET.split == 'eval'].ID.tolist()),
           'thresholds': THR, 'val': VALM, 'q': q, 'runtime_clean_s': timing, 'raw_coverage': float((~np.isnan(X)).mean()),
           'seconds': round(time.time() - t_g, 1), 'peak_rss_gb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)}
    del X
    return res, rows, recs

# %% [markdown]
# ## 4. Run every group (3 worker processes; each group is independent)

# %%
order = sorted(GROUPS, key=lambda g: -len(GROUPS[g]))
with mp.get_context('fork').Pool(min(3, len(order)), maxtasksperchild=1) as pool:
    outs = pool.map(run_group, order, chunksize=1)
INFO = {o[0]['group']: o[0] for o in outs}
RES = pd.DataFrame([r for o in outs for r in o[1]])
REC = pd.DataFrame([r for o in outs for r in o[2]], columns=['group', 'cond', 'level', 'seed', 'method', 'kind', 'month', 'n'])
RES.to_csv(f'{OUT}/transfer_runs.csv', index=False); REC.to_csv(f'{OUT}/transfer_event_records.csv', index=False)
for g, i in INFO.items():
    print(g, 'channels', i['channels'], 'events', i['events'], 'thresholds', {k: round(v, 3) for k, v in i['thresholds'].items()}, 'seconds', i['seconds'], 'peak GB', i['peak_rss_gb'])
tick('all groups done')

# %% [markdown]
# ## 5. Reproduction check: channels 41-46 must give the main notebook's numbers
# Main notebook v4, clean 2009-2013: E recall 0.49 / precision 0.43 / F1 0.46; E-clean 0.64 / 0.88 / 0.74; B2 0.36 / 1.00 / 0.52; B1 0.60 / 0.01 / 0.02.

# %%
if 'dev 41-46' in INFO:
    print(RES[(RES.group == 'dev 41-46') & (RES.cond == 'clean')][['method', 'recall', 'precision', 'f1', 'fa_per_24h']].round(3).to_string())

# %% [markdown]
# ## 6. Transfer results on the five held-out groups
# Per group (clean), then pooled over groups (sum of detected events, events and false-alert episodes; disrupted conditions averaged over seeds),
# with month-block bootstrap 95% intervals.

# %%
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
H = RES[RES.group.isin(HELD_OUT)]
print(H[H.cond == 'clean'][['group', 'n_channels', 'method', 'events', 'detected', 'false_alerts', 'recall', 'precision', 'f1', 'fa_per_24h', 'delay_median_min', 'delay_mean_min']].round(3).to_string())
uniq = sorted({e for g in HELD_OUT for e in INFO[g]['event_ids_eval']})
print('held-out evaluation events: group-event pairs', sum(INFO[g]['events']['eval'] for g in HELD_OUT), '; unique labelled events', len(uniq))

R = REC[REC.group.isin(HELD_OUT)]
CONDKEYS = [('clean', 'None')] + [(k, str(l)) for k, ls in (('missing', (0.2, 0.5, 0.8)), ('blackout', (0.5, 3, 12)), ('noise', (0.25, 0.5, 1.0))) for l in ls] + \
           [('channels', l) for l in ('one', 'half', 'all but one')]
MNAMES = ['B1 hold-z', 'B2 rolling-z', 'E (submitted)', 'E-clean']
NM = 60
def month_counts(cond, level, method):
    r = R[(R.cond == cond) & (R.level == level) & (R.method == method)]
    seeds = sorted(r.seed.unique()) or [0]
    det = np.zeros(NM); nev = np.zeros(NM); fa = np.zeros(NM)
    for sd in seeds:
        q_ = r[r.seed == sd]
        e_ = q_[q_.kind == 'ev']; f_ = q_[q_.kind == 'fa']
        nev += np.bincount(e_.month, minlength=NM)[:NM]; det += np.bincount(e_.month, weights=e_.n, minlength=NM)[:NM]
        fa += np.bincount(f_.month, weights=f_.n, minlength=NM)[:NM]
    k = len(seeds)
    return det / k, nev / k, fa / k
def f1_of(det, nev, fa):
    D, Nn, F = det.sum(-1), nev.sum(-1), fa.sum(-1)
    rec = np.where(Nn > 0, D / np.maximum(Nn, 1e-9), 0); pre = np.where(D + F > 0, D / np.maximum(D + F, 1e-9), 0)
    return np.where(rec + pre > 0, 2 * rec * pre / np.maximum(rec + pre, 1e-9), 0), rec, pre
rng = np.random.default_rng(7)
BOOT = rng.integers(0, NM, size=(2000, NM))
POOL, rows_ = {}, []
for cond, level in CONDKEYS:
    cnt = {m: month_counts(cond, level, m) for m in MNAMES}
    if cnt['B2 rolling-z'][1].sum() == 0:
        continue
    point = {m: f1_of(*cnt[m]) for m in MNAMES}
    boot = {m: f1_of(*(c[BOOT] for c in cnt[m]))[0] for m in MNAMES}
    days = 0
    for g in HELD_OUT:
        days += (b_e - a_e) * STEP / 86400.0
    for m in MNAMES:
        f1, rec, pre = point[m]
        d = boot[m] - boot['B2 rolling-z']
        lo_, hi_ = (np.percentile(d, [2.5, 97.5]) if m != 'B2 rolling-z' else (0.0, 0.0))
        row = {'cond': cond, 'level': level, 'method': m, 'events': float(cnt[m][1].sum()), 'detected': float(cnt[m][0].sum()), 'false_alerts': float(cnt[m][2].sum()),
               'recall': float(rec), 'precision': float(pre), 'f1': float(f1), 'fa_per_24h_per_group': float(cnt[m][2].sum() / days),
               'f1_minus_B2': float(f1 - point['B2 rolling-z'][0]), 'ci_lo': float(lo_), 'ci_hi': float(hi_)}
        rows_.append(row)
POOLED = pd.DataFrame(rows_)
POOLED.to_csv(f'{OUT}/transfer_pooled.csv', index=False)
print(POOLED.round(3).to_string())

# %% [markdown]
# ## 7. Figure: pooled event-F1 on unseen groups, clean and disrupted (bars: 95% month-bootstrap interval of the difference to B2, drawn around each detector's F1)

# %%
COL = {'B1 hold-z': '#9aa0a6', 'B2 rolling-z': '#5f6b7a', 'E (submitted)': '#d9480f', 'E-clean': '#f59f00'}
labels = [f'{c}' if l == 'None' else f'{c}\n{l}' for c, l in CONDKEYS if ((POOLED.cond == c) & (POOLED.level == l)).any()]
keys = [(c, l) for c, l in CONDKEYS if ((POOLED.cond == c) & (POOLED.level == l)).any()]
fig, ax = plt.subplots(figsize=(16, 5.5))
w = 0.2
for i, m in enumerate(MNAMES):
    ys, lo_, hi_ = [], [], []
    for c, l in keys:
        r = POOLED[(POOLED.cond == c) & (POOLED.level == l) & (POOLED.method == m)].iloc[0]
        ys.append(r.f1)
        b2 = POOLED[(POOLED.cond == c) & (POOLED.level == l) & (POOLED.method == 'B2 rolling-z')].iloc[0].f1
        lo_.append(max(0, r.f1 - (b2 + r.ci_lo)) if m != 'B2 rolling-z' else 0); hi_.append(max(0, (b2 + r.ci_hi) - r.f1) if m != 'B2 rolling-z' else 0)
    xs = np.arange(len(keys)) + (i - 1.5) * w
    ax.bar(xs, ys, w, color=COL[m], label=m)
    if m != 'B2 rolling-z':
        ax.errorbar(xs, ys, yerr=[lo_, hi_], fmt='none', ecolor='#212529', capsize=2, lw=1)
ax.set_xticks(np.arange(len(keys))); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel('pooled event F1, 2009-2013\n(5 unseen channel groups)'); ax.set_ylim(0, 1); ax.legend(ncol=4, loc='upper right')
ax.set_title('Frozen detectors on ESA Mission1 subsystem_6 (never used in development); thresholds from 2005-2008 only; disrupted = mean of 3 seeds')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_transfer.png', dpi=130); plt.close(fig)

# %% [markdown]
# ## 8. numbers_transfer.json (every transfer number quoted in the Writeup comes from here)

# %%
def pr(c, l, m, col):
    r = POOLED[(POOLED.cond == c) & (POOLED.level == l) & (POOLED.method == m)]
    return None if r.empty else round(float(r.iloc[0][col]), 4)
NUMT = {'dataset': 'ESA Anomaly Dataset v1.0 Mission1 subsystem_6 groups 3-7 (held out) + channels 41-46 (reproduction check)',
        'versions': VERSIONS, 'hardware': HW, 'groups': {g: {k: v for k, v in INFO[g].items() if k != 'event_ids_eval'} for g in INFO},
        'held_out_unique_eval_events': len(uniq), 'held_out_group_event_pairs': int(sum(INFO[g]['events']['eval'] for g in HELD_OUT)),
        'pooled': {f'{c}' if l == 'None' else f'{c}_{l}': {m: {col: pr(c, l, m, col) for col in ('recall', 'precision', 'f1', 'events', 'detected', 'false_alerts', 'fa_per_24h_per_group', 'f1_minus_B2', 'ci_lo', 'ci_hi')} for m in MNAMES} for c, l in keys},
        'dev_reproduction_clean': {m: {k: round(float(v), 4) for k, v in RES[(RES.group == 'dev 41-46') & (RES.cond == 'clean') & (RES.method == m)][['recall', 'precision', 'f1', 'fa_per_24h']].iloc[0].items()} for m in MNAMES} if 'dev 41-46' in INFO else None,
        'per_group_clean': {g: {m: {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else int(v)) for k, v in RES[(RES.group == g) & (RES.cond == 'clean') & (RES.method == m)][['events', 'detected', 'false_alerts', 'recall', 'precision', 'f1', 'fa_per_24h']].iloc[0].items()} for m in MNAMES} for g in HELD_OUT},
        'total_seconds': round(time.time() - T_START, 1)}
json.dump(NUMT, open(f'{OUT}/numbers_transfer.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
tick('done')
