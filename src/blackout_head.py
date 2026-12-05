# %% [markdown]
# # BLACKOUT: an evidence-aware anomaly detector for ESA Mission1 telemetry
# At every 30 s step it says **ALERT**, **NORMAL** or **CAN'T TELL**, using only observations available at or before that step.
#
# * Data: ESA Anomaly Dataset v1.0 (Zenodo record 12528696), Mission1, channels 41-46 (one subsystem), 2000-01-01 to 2014-01-01. Real telemetry, real expert annotations. Disruptions are artificial and applied by this notebook.
# * Code licence: Apache-2.0. Built by Touko Ursin with AI agents (Claude). Runs on a Kaggle CPU session, no GPU, no internet, no credentials.

# %%
import os, sys, glob, json, time, platform, resource
import numpy as np, pandas as pd
import numba
from numba import njit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
T_START = time.time()
def tick(msg):
    print(f'[{time.time()-T_START:7.1f}s] {msg}', flush=True)
OUT = '/kaggle/working' if os.path.exists('/kaggle/working') else os.path.abspath('out')
os.makedirs(OUT, exist_ok=True)
SEEDS = [0, 1, 2]        # evaluation disruption seeds
VAL_SEED = 100           # validation disruption seed (never used on the evaluation period)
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
# ## 1. Data
# ESA Anomaly Dataset v1.0, Kotowski et al. 2024 (arXiv:2406.17826), https://zenodo.org/records/12528696 , read from the Kaggle mirror
# https://www.kaggle.com/datasets/sammahoney/esa-anomaly-dataset (attach it as input; same files as ESA-Mission1.zip).
# Channels 41-46 of Mission1 are resampled to a 30 s grid: each grid step keeps the last raw reading in its 30 s bin, an empty bin stays missing (no interpolation).

# %%
CH = [41, 42, 43, 44, 45, 46]
C = len(CH)
BASE = (glob.glob('/kaggle/input/**/ESA-Mission1/ESA-Mission1', recursive=True) + glob.glob('data/ESA-Mission1'))[0]
STEP = 30
DAY = 86400 // STEP
T0 = pd.Timestamp('2000-01-01', tz='UTC'); T1 = pd.Timestamp('2014-01-01', tz='UTC')
N = int((T1 - T0).total_seconds() // STEP)
X = np.full((N, C), np.nan, dtype=np.float32)
n_raw = {}
for j, c in enumerate(CH):
    df = pd.read_pickle(f'{BASE}/channels/channel_{c}/channel_{c}')
    idx = df.index
    if idx.tz is None:
        idx = idx.tz_localize('UTC')
    k = ((idx - T0).total_seconds().values // STEP).astype(np.int64)
    ok = (k >= 0) & (k < N)
    X[k[ok], j] = df.iloc[:, 0].values[ok]
    n_raw[c] = int(ok.sum())
    del df
print('grid steps', N, 'raw readings', n_raw, 'coverage per channel', np.round((~np.isnan(X)).mean(0), 4))
RAW_COV = float((~np.isnan(X)).mean())
tick('data loaded')

# %%
lab = pd.read_csv(f'{BASE}/labels.csv', parse_dates=['StartTime', 'EndTime'])
typ = pd.read_csv(f'{BASE}/anomaly_types.csv')
lab = lab.merge(typ, on='ID')
lab = lab[lab.Channel.isin([f'channel_{c}' for c in CH])]
for col in ('StartTime', 'EndTime'):
    if lab[col].dt.tz is None:
        lab[col] = lab[col].dt.tz_localize('UTC')
ev = lab.groupby('ID').agg(start=('StartTime', 'min'), end=('EndTime', 'max'), cat=('Category', 'first')).reset_index()
_ch = lab.groupby('ID').Channel.apply(lambda s: sorted({int(x.split('_')[1]) for x in s}))
ev['chans'] = ev.ID.map(_ch)
ev['n_channels'] = ev.chans.map(len)
ev['s'] = ((ev.start - T0).dt.total_seconds() // STEP).astype(int)
ev['e'] = ((ev.end - T0).dt.total_seconds() // STEP).astype(int)
SPLITS = {'train': ('2000-01-01', '2005-01-01'), 'val': ('2005-01-01', '2009-01-01'), 'eval': ('2009-01-01', '2014-01-01'),
          'valA': ('2005-01-01', '2007-01-01'), 'valB': ('2007-01-01', '2009-01-01')}
SPL = {k: (int((pd.Timestamp(a, tz='UTC') - T0).total_seconds() // STEP), int((pd.Timestamp(b, tz='UTC') - T0).total_seconds() // STEP))
       for k, (a, b) in SPLITS.items()}
def split_of(s):
    for k in ('train', 'val', 'eval'):
        a, b = SPL[k]
        if a <= s < b:
            return k
ev['split'] = ev.s.map(split_of)
TARGET = ev[ev.cat.isin(['Anomaly', 'Rare Event'])].sort_values('s').reset_index(drop=True)
GAPS = ev[ev.cat == 'Communication Gap'].sort_values('s').reset_index(drop=True)
print(TARGET.groupby(['split', 'cat']).size().unstack(fill_value=0))
print('labelled communication gaps (excluded from scoring):', len(GAPS), list(GAPS.split))
print('event length (hours) quantiles:', ((TARGET.e - TARGET.s) * STEP / 3600).quantile([0, .25, .5, .75, 1]).round(2).to_dict())

# %% [markdown]
# ## 2. Statistics fitted on the training period only (2000-2004)
# "Nominal" training steps are those outside every labelled event (with a 6 h margin). Only training labels are used here.

# %%
a_tr, b_tr = SPL['train']
nominal = np.ones(N, bool)
for s, e in zip(ev.s, ev.e):
    nominal[max(0, s - 720):e + 720] = False
trn = np.zeros(N, bool); trn[a_tr:b_tr] = True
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
STALE_SP = np.maximum.accumulate(np.maximum(spread, 1e-4), axis=0).astype(np.float64)
D1 = np.nanmean(np.abs(Xn[1:] - Xn[:-1]), 0).astype(np.float64)
del Xn
print('MED', np.round(MED, 4), 'MAD', np.round(MAD, 5), 'S2', np.round(S2, 5), 'D1', np.round(D1, 5))
yr = pd.DataFrame(X[:SPL['val'][1]:20]).groupby(pd.DatetimeIndex(T0 + pd.to_timedelta(np.arange(0, SPL['val'][1], 20) * STEP, unit='s')).year)
print('per-year median (train+val years only):'); print(yr.median().round(4).to_string())
tick('training stats')

# %% [markdown]
# ## 3. Causal rolling statistics
# For each day, the median and robust spread of each channel are taken over the **previous 7 days** of whatever telemetry was received
# (the current day is never included). This follows slow drift over the 14-year mission without looking ahead.
# Days without history fall back to the training statistics.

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

# %% [markdown]
# Calibrate the three parts of E on nominal training data, separately for fixed and rolling statistics: each part is divided by its
# 99.9th percentile there, so the parts are on a common scale (1.0 = rarer than 999 of 1000 nominal training steps).

# %%
QS = {}
for norm in ('fixed', 'roll'):
    c0 = {'q': [1.0, 1.0, 1.0], 'agg_k': 1, 'smooth': 0.0, 'jump': True, 'x': True, 'adapt': False, 'norm': norm}
    _, _, _, comp = run_E(X[a_tr:b_tr], c0, comp=True)
    nm = nominal[a_tr:b_tr]
    for cal in (0.999,):
        QS[(norm, cal)] = [float(np.nanquantile(comp[nm][:, :, i], cal)) for i in range(3)]
    del comp
print('99.9% part quantiles on nominal training data:', QS)
tick('calibrated')

# %% [markdown]
# ## 5. Alerts, events and metrics (identical code for every detector)
# * **Alert step**: score >= threshold. Alert steps less than 10 min apart are merged into one **alert episode**. An episode that stays on longer than 6 h is counted again every 6 h (a stuck alarm is not free).
# * **Detected event**: an episode overlaps [event start, event end + 30 min]. Each labelled event counts once, however many steps it lasts (event-level recall; a long event detected at one step is still one event).
# * **Detection delay**: first alert step inside that window minus event start (0 if an episode was already on).
# * **False-alert episode**: an episode overlapping no event window and no labelled communication gap. Rate = per 24 h of evaluated time.
# * **Precision** = detected events / (detected events + false-alert episodes), so splitting one long alarm into many pieces cannot raise it.
# * **Threshold** (every detector, same rule): the highest validation event recall with at most **one false-alert episode per 7 days** on clean validation data.
# * **Missed, no evidence**: a missed event during which the detector had no fresh reading at any step of its window.
# * Labelled targets: categories "Anomaly" and "Rare Event" of the dataset's labels on these channels.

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

# %% [markdown]
# ## 6. Telemetry disruptions (applied to one period at a time, independent of labels; annotations unchanged)
# * **missing**: each reading of each channel removed independently with probability p in {0.2, 0.5, 0.8}.
# * **blackout**: all channels removed in contiguous blocks of 30 min, 3 h or 12 h, placed at random until 25% of the period is dark.
# * **noise**: Gaussian noise with sd = k x the channel's training robust spread (1.4826 x MAD), k in {0.25, 0.5, 1}. Since step-to-step changes on nominal data are ~0.2-0.4 x that spread, k = 0.25 already doubles the native jitter and k = 1 is severe.
# * **channels**: 1, 3 or 5 of the 6 channels unavailable for the whole period (chosen at random per seed).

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

WARM = (RW + 1) * DAY  # history before each period (past data only; disruptions start at the period start)
def seg(Xfull, lo, hi):
    return Xfull[lo - WARM:hi]

# %% [markdown]
# ## 7. Validation (2005-2008). Design choices for E are made here only.
# Each E variant gets its threshold on clean 2005-2008 data (rule above), then is scored at that threshold on the clean period and on one
# middle-severity copy of each disruption (seed 100, never used for evaluation). The variant with the best mean event-F1 over these five
# copies is kept. As a stability check we also report each variant's F1 on 2007-2008 when its threshold is chosen on 2005-2006 only.

# %%
a_v, b_v = SPL['val']; aA, bA = SPL['valA']; aB, bB = SPL['valB']
VAL_DIS = [('missing', 0.5), ('blackout', 3), ('noise', 0.5), ('channels', 3)]
val_sets = {('clean', None): seg(X, a_v, b_v)}
for kind, level in VAL_DIS:
    Xd = X.copy(); Xd[a_v:b_v], _ = disrupt(X[a_v:b_v], kind, level, VAL_SEED); val_sets[(kind, level)] = seg(Xd, a_v, b_v); del Xd
val_stats = {k: {'roll': roll_stats(v), 'fixed': fixed_stats(v)} for k, v in val_sets.items()}
tick('validation sets ready')

def cut(s, lo, hi):  # slice a validation-segment score to [lo, hi)
    o = a_v - WARM
    return s[lo - o:hi - o]

GRID = [dict(norm=nm_, cal=cal, jump=j, x=xx, agg_k=k, smooth=sm, adapt=True)
        for nm_ in ('fixed', 'roll') for cal in (0.999,) for j in (False, True) for xx in (False, True) for k in (1, 2) for sm in (0.0, 0.6)]
def eval_variant(g):
    cfg = dict(g, q=QS[(g['norm'], g['cal'])])
    sc = {key: run_E(Xs, cfg, val_stats[key][g['norm']])[0] for key, Xs in val_sets.items()}
    th, _ = pick_threshold(sc[('clean', None)][WARM:], a_v, b_v)
    row = {**g, 'thr': th}
    f1s = []
    for key, s in sc.items():
        m = evaluate(s[WARM:], a_v, b_v, th)
        row[f'f1_{key[0]}'] = m['f1']; row[f'rec_{key[0]}'] = m['recall']; row[f'fa24_{key[0]}'] = m['fa_per_24h']
        f1s.append(m['f1'])
    row['f1_mean'] = float(np.mean(f1s))
    thA, _ = pick_threshold(cut(sc[('clean', None)], aA, bA), aA, bA)
    row['f1_valB_from_valA'] = evaluate(cut(sc[('clean', None)], aB, bB), aB, bB, thA)['f1']
    return row
import multiprocessing as mp
with mp.get_context('fork').Pool(os.cpu_count()) as pool:   # variants are independent; 4 workers on a Kaggle CPU session
    vrows = pool.map(eval_variant, GRID, chunksize=1)
tick(f'{len(GRID)} variants scored')
val_df = pd.DataFrame(vrows).sort_values(['f1_mean', 'f1_clean'], ascending=False).reset_index(drop=True)
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40)
print(val_df.round(3).to_string())
val_df.to_csv(f'{OUT}/validation_variants.csv', index=False)

# baselines through the same protocol, for reference
for name, fn in (('B1 hold-z', run_B1), ('B2 rolling-z', run_B2)):
    sc = {key: fn(Xs, val_stats[key]['roll'])[0] for key, Xs in val_sets.items()}
    th, _ = pick_threshold(sc[('clean', None)][WARM:], a_v, b_v)
    ms = [evaluate(s[WARM:], a_v, b_v, th) for s in sc.values()]
    print(name, 'thr', round(th, 3), 'F1 per condition (clean, missing, blackout, noise, channels)', [round(m['f1'], 3) for m in ms],
          'recall', [round(m['recall'], 3) for m in ms], 'fa24', [round(m['fa_per_24h'], 3) for m in ms], 'mean F1', round(np.mean([m['f1'] for m in ms]), 3))

best = val_df.iloc[0]
CFG = dict(norm=best.norm, cal=float(best.cal), jump=bool(best.jump), x=bool(best.x), agg_k=int(best.agg_k), smooth=float(best.smooth), adapt=True)
CFG['q'] = QS[(CFG['norm'], CFG['cal'])]
print('chosen E variant (best mean F1 over the five validation copies):', CFG)
# For an informative comparison we also carry the variant with the best *clean* validation F1 (same threshold rule).
bc = val_df.sort_values(['f1_clean', 'f1_mean'], ascending=False).iloc[0]
CFG_C = dict(norm=bc.norm, cal=float(bc.cal), jump=bool(bc.jump), x=bool(bc.x), agg_k=int(bc.agg_k), smooth=float(bc.smooth), adapt=True)
CFG_C['q'] = QS[(CFG_C['norm'], CFG_C['cal'])]
print('best clean-validation variant (reported as E-clean):', CFG_C)
tick('validation grid done')

# %%
CFG_NA = {**CFG, 'adapt': False}
METHODS = {'B1 hold-z': run_B1, 'B2 rolling-z': run_B2,
           'E evidence-aware': lambda Xs, st: run_E(Xs, CFG, st if CFG['norm'] == 'roll' else fixed_stats(Xs)),
           'E-clean': lambda Xs, st: run_E(Xs, CFG_C, st if CFG_C['norm'] == 'roll' else fixed_stats(Xs)),
           # ablation, reported only (not a candidate): E with the noise scaling switched off, threshold by the same validation rule
           'E no noise scaling': lambda Xs, st: run_E(Xs, CFG_NA, st if CFG_NA['norm'] == 'roll' else fixed_stats(Xs))}
ROLL_USERS = {'B2 rolling-z'} | {n for n, c_ in (('E evidence-aware', CFG), ('E-clean', CFG_C), ('E no noise scaling', CFG_NA)) if c_['norm'] == 'roll'}
THR, VALM = {}, {}
for name, fn in METHODS.items():
    s = fn(val_sets[('clean', None)], val_stats[('clean', None)]['roll'])[0][WARM:]
    THR[name], m = pick_threshold(s, a_v, b_v)
    VALM[name] = m
    print(f'{name:18s} threshold={THR[name]:.3f}', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()})
del val_sets, val_stats
json.dump({'CFG': CFG, 'CFG_C': CFG_C, 'THR': THR, 'QS': {f'{k[0]}_{k[1]}': v for k, v in QS.items()}, 'VAL': VALM}, open(f'{OUT}/validation_choice.json', 'w'), indent=1, default=float)
