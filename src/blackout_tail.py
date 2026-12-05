
# %% [markdown]
# ## 8. Evaluation (2009-2013): clean reference and disrupted telemetry
# **Disclosure.** An earlier development version of this detector (3 Dec 2026, different design) was once scored on this period; its many false alerts led
# us to add the rolling-statistics option and the validation-only selection in section 7. After that, every setting came from the rules in section 7;
# the evaluation labels were used only to compute the numbers below. Versions 2-3 changed only figure and display code. Version 4 changed no detector setting or threshold; it added reporting (alarm onset inside the event window, mean delay, a no-noise-scaling ablation, a missing-data diagnostic), gave each evaluation seed a different set of lost channels (before, two seeds could drop the same channel), and fixed figure details.
#
# Thresholds and the E variant are frozen from section 7. Disruptions hit the evaluation period only, seeds 0, 1, 2 (clean: one run, nothing random).

# %%
a_e, b_e = SPL['eval']
CONDS = [('clean', None)] + [('missing', p) for p in (0.2, 0.5, 0.8)] + [('blackout', h) for h in (0.5, 3, 12)] + \
        [('noise', k) for k in (0.25, 0.5, 1.0)] + [('channels', m) for m in (1, 3, 5)]
rows, details, timing, keep, DIAG = [], [], {}, {}, {}
INWIN = np.zeros(b_e - a_e, bool)   # labelled event windows [start, end + 30 min], used only for the diagnostic below
for _, r_ in TARGET[(TARGET.s >= a_e) & (TARGET.s < b_e)].iterrows():
    INWIN[r_.s - a_e:min(r_.e + TOL, b_e - 1) - a_e + 1] = True
for kind, level in CONDS:
    for seed in (SEEDS if kind != 'clean' else [0]):
        Xd = X.copy(); info = {}
        if kind != 'clean':
            Xd[a_e:b_e], info = disrupt(X[a_e:b_e], kind, level, seed)
        Xs = seg(Xd, a_e, b_e); del Xd
        obs = ~np.isnan(Xs[WARM:])
        # "no evidence" steps: no channel has a reading within the last FRESH steps (5 minutes)
        last_any = pd.Series(np.where(obs.any(1), np.arange(obs.shape[0]), np.nan)).ffill().values
        no_ev = np.isnan(last_any) | (np.arange(obs.shape[0]) - np.nan_to_num(last_any, nan=-1e9) >= FRESH)
        t0 = time.perf_counter(); st = roll_stats(Xs); t_roll = time.perf_counter() - t0
        for name, fn in METHODS.items():
            t0 = time.perf_counter()
            s, nf, top = fn(Xs, st)
            dt = time.perf_counter() - t0 + (t_roll if name in ROLL_USERS else 0.0)
            s = s[WARM:]; top = top[WARM:]
            nf_eval = nf[WARM:] if nf is not None else obs.sum(1)
            m = evaluate(s, a_e, b_e, THR[name], nfresh=nf_eval, top=top, detail=(kind == 'clean'))
            if kind == 'clean':
                timing[name] = dt
                for r in m.pop('detail'):
                    details.append({'method': name, **r})
            alert = np.nan_to_num(s, nan=-np.inf) >= THR[name]
            if name == 'E evidence-aware' and (kind, level, seed) in (('clean', None, 0), ('missing', 0.5, 0)):
                fa_st = alert & ~INWIN; ok_ = ~np.isnan(s)
                DIAG[f'{kind}_{level}'] = {'alert_steps_outside_events': int(fa_st.sum()),
                    'mean_fresh_channels_at_those_steps': float(nf_eval[fa_st].mean()) if fa_st.any() else None,
                    'mean_fresh_channels_all_steps': float(nf_eval[ok_].mean()),
                    'share_of_those_steps_with_fewer_than_6_fresh': float((nf_eval[fa_st] < C).mean()) if fa_st.any() else None,
                    'share_of_all_steps_with_fewer_than_6_fresh': float((nf_eval[ok_] < C).mean()),
                    'top_channel_share': {str(CH[k]): round(float((top[fa_st] == k).mean()), 3) for k in range(C)} if fa_st.any() else None}
            rows.append({'method': name, 'cond': kind, 'level': level, 'seed': seed, 'info': json.dumps(info),
                         'coverage_cells': float(obs.mean()), 'coverage_any': float(obs.any(1).mean()), 'no_evidence_frac': float(no_ev.mean()),
                         'cant_tell_frac': float(np.isnan(s).mean()),
                         'normal_without_evidence_frac': float((no_ev & ~np.isnan(s) & ~alert).mean()),
                         'alert_frac': float(alert.mean()), **m})
            if (kind, level, seed) in (('clean', None, 0), ('blackout', 3, 0)):
                keep[(kind, name)] = (s, top)
        if (kind, level, seed) == ('blackout', 3, 0):
            keep['blackout_X'] = Xs[WARM:].copy()
        tick(f'{kind} {level} seed {seed}')
res = pd.DataFrame(rows)
res.to_csv(f'{OUT}/results_runs.csv', index=False)
det_df = pd.DataFrame(details); det_df.to_csv(f'{OUT}/events_clean.csv', index=False)

# %%
agg = res.groupby(['cond', 'level', 'method'], dropna=False, sort=False).agg(
    recall=('recall', 'mean'), recall_sd=('recall', 'std'), fa24=('fa_per_24h', 'mean'), fa24_sd=('fa_per_24h', 'std'),
    precision=('precision', 'mean'), precision_sd=('precision', 'std'), f1=('f1', 'mean'), f1_sd=('f1', 'std'),
    recall_onset=('recall_onset', 'mean'), delay_mean=('delay_mean_min', 'mean'), missed=('missed', 'mean'), missed_no_ev=('missed_no_evidence', 'mean'), delay_med=('delay_median_min', 'mean'),
    coverage=('coverage_cells', 'mean'), cant_tell=('cant_tell_frac', 'mean'), normal_wo_ev=('normal_without_evidence_frac', 'mean')).reset_index()
clean = agg[agg.cond == 'clean'].set_index('method')
agg['recall_rel'] = agg.apply(lambda r: r.recall / clean.loc[r.method, 'recall'] if clean.loc[r.method, 'recall'] > 0 else np.nan, axis=1)
agg['f1_rel'] = agg.apply(lambda r: r.f1 / clean.loc[r.method, 'f1'] if clean.loc[r.method, 'f1'] > 0 else np.nan, axis=1)
agg.to_csv(f'{OUT}/results_summary.csv', index=False)
print(agg.round(3).to_string())
RUNTIME = {k: {'seconds_5y': round(v, 2), 'us_per_step': round(v / (b_e - a_e + WARM) * 1e6, 3)} for k, v in timing.items()}
print('runtime on the clean 5-year evaluation period (incl. rolling stats):', RUNTIME, HW)

# %% [markdown]
# ### Missed events and attribution (clean evaluation period)

# %%
pd.set_option('display.max_colwidth', 40)
print(det_df[det_df.method == 'E evidence-aware'].to_string())
dE = det_df[(det_df.method == 'E evidence-aware') & det_df.detected]
attr = float(dE.top_in_label.mean()) if len(dE) else float('nan')
print('E: top channel at first alert is one of the labelled channels for', round(attr, 3), 'of detected events')
EVe = TARGET[TARGET.split == 'eval']
print('caveat: share of evaluation events labelled on all 6 channels =', round(float((EVe.n_channels == C).mean()), 3), '(so this check is weak)')
by_cat = det_df.groupby(['method', 'cat']).detected.agg(['sum', 'count'])
print(by_cat)
print('diagnostic, E false-alert steps (outside labelled windows), clean vs 50% readings missing (seed 0):')
for k_, v_ in DIAG.items():
    print(' ', k_, v_)

# %% [markdown]
# ## 9. Figures

# %%
COL = {'B1 hold-z': '#9aa0a6', 'B2 rolling-z': '#5f6b7a', 'E evidence-aware': '#d9480f', 'E-clean': '#f59f00', 'E no noise scaling': '#4dabf7'}
LBL = {'missing': ('Missing readings', 'fraction of readings removed', lambda v: v),
       'blackout': ('Communication blackouts (25% of time dark)', 'blackout block length (hours)', lambda v: v),
       'noise': ('Sensor noise', 'added noise sd (x channel robust spread)', lambda v: v),
       'channels': ('Channels unavailable', 'channels removed (of 6)', lambda v: v)}
fig, axes = plt.subplots(2, 4, figsize=(17, 7.5), sharey='row')
for j, kind in enumerate(['missing', 'blackout', 'noise', 'channels']):
    for name in METHODS:
        c0 = agg[(agg.cond == 'clean') & (agg.method == name)].iloc[0]
        sub = agg[(agg.cond == kind) & (agg.method == name)].sort_values('level')
        xs = [0] + list(sub.level)
        for i, (met, sd) in enumerate((('recall', 'recall_sd'), ('fa24', 'fa24_sd'))):
            ys = [c0[met]] + list(sub[met]); es = [0] + list(sub[sd].fillna(0))
            axes[i, j].errorbar(xs, ys, yerr=[np.minimum(es, ys), es], marker='o', capsize=3, color=COL[name], label=name, lw=2)
    axes[0, j].set_title(LBL[kind][0]); axes[1, j].set_xlabel(LBL[kind][1] + '  (0 = clean)')
    axes[0, j].set_ylim(0, 1)
axes[0, 0].set_ylabel('event recall (eval 2009-2013)'); axes[1, 0].set_ylabel('false-alert episodes per 24 h')
for a_ in axes[1]:
    a_.set_yscale('symlog', linthresh=0.01); a_.set_ylim(0, 60)
axes[0, 0].legend(loc='lower left')
fig.suptitle('Detection kept as telemetry degrades: mean +- sd over 3 seeds, thresholds fixed on 2005-2008', fontsize=13)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_severity.png', dpi=130); plt.close(fig)

# %%
# Timeline: one evaluation event under the 3 h blackout condition (seed 0)
# Illustration only: an evaluation Anomaly with an injected blackout block nearby, no other labelled event in the window, detected by E.
Xb = keep['blackout_X']; sE, topE = keep[('blackout', 'E evidence-aware')]; sB1, _ = keep[('blackout', 'B1 hold-z')]
dark = np.isnan(Xb).all(1) & ~np.isnan(X[a_e:b_e]).all(1)   # injected blackout (telemetry existed but was removed)
EV = TARGET[(TARGET.s >= a_e) & (TARGET.s < b_e)]
cand = []
for _, r in EV.iterrows():
    lo_, hi_ = r.s - a_e, r.e - a_e
    w0, w1 = max(0, lo_ - 1440), min(len(sE), hi_ + 1440)
    others = EV[(EV.ID != r.ID) & (EV.e - a_e >= w0) & (EV.s - a_e <= w1)]
    if r['cat'] == 'Anomaly' and len(others) == 0 and hi_ - lo_ <= 720 and dark[w0:w1].any() and \
            np.any(np.nan_to_num(sE[lo_:hi_ + TOL + 1], nan=-1) >= THR['E evidence-aware']):
        cand.append((bool(dark[w0:lo_].any()), int(dark[w0:w1].sum()), r.ID, w0, w1, lo_, hi_))
cand.sort(reverse=True)
if cand:
    _, _, eid, w0, w1, lo_, hi_ = cand[0]
else:
    r = EV.iloc[0]; eid = r.ID; lo_, hi_ = r.s - a_e, r.e - a_e; w0, w1 = max(0, lo_ - 1440), hi_ + 1440
tt = (T0 + pd.to_timedelta((a_e + np.arange(w0, w1)) * STEP, unit='s')).tz_localize(None)
def shade(ax):
    d = dark[w0:w1]
    ax.fill_between(tt, 0, 1, where=d, transform=ax.get_xaxis_transform(), color='#cfd4da', alpha=0.7, lw=0, label='injected blackout')
    ax.axvspan(tt[lo_ - w0], tt[min(max(hi_ - w0, lo_ - w0 + 2), len(tt) - 1)], color='#f03e3e', alpha=0.25, label='labelled anomaly')
fig, ax = plt.subplots(3, 1, figsize=(14, 9), sharex=True, gridspec_kw={'height_ratios': [2, 1.3, 1.3]})
for j in range(C):
    ax[0].plot(tt, Xb[w0:w1, j], lw=0.8, label=f'channel {CH[j]}')
shade(ax[0]); ax[0].set_ylabel('telemetry (dataset units,\nanonymised)'); ax[0].legend(ncol=4, fontsize=8, loc='upper left')
thE = THR['E evidence-aware']; thB = THR['B1 hold-z']
ax[1].plot(tt, sE[w0:w1], color=COL['E evidence-aware'], lw=1)
ax[1].axhline(thE, color='k', ls='--', lw=1, label=f'threshold {thE:.2f} (from validation)')
aE = np.nan_to_num(sE[w0:w1], nan=-1) >= thE
ax[1].fill_between(tt, 0, 1, where=aE, transform=ax[1].get_xaxis_transform(), color='#d9480f', alpha=0.35, lw=0, label='ALERT')
ax[1].fill_between(tt, 0, 1, where=np.isnan(sE[w0:w1]), transform=ax[1].get_xaxis_transform(), color='none', hatch='///', edgecolor='#868e96', lw=0, label="CAN'T TELL")
ax[1].axvspan(tt[lo_ - w0], tt[min(max(hi_ - w0, lo_ - w0 + 2), len(tt) - 1)], color='#f03e3e', alpha=0.25)
ax[1].set_yscale('log'); ax[1].set_ylabel('E score\n(x training 99.9%)'); ax[1].legend(fontsize=8, loc='upper left')
ax[2].plot(tt, sB1[w0:w1], color='#495057', lw=1)
ax[2].axhline(thB, color='k', ls='--', lw=1, label=f'threshold {thB:.2f}')
aB = sB1[w0:w1] >= thB
ax[2].fill_between(tt, 0, 1, where=aB, transform=ax[2].get_xaxis_transform(), color='#495057', alpha=0.3, lw=0, label='ALERT')
shade(ax[2]); ax[2].set_yscale('log'); ax[2].set_ylabel('B1 hold-z score\n(|z|)'); ax[2].legend(fontsize=8, loc='upper left')
ax[2].set_xlabel('time (UTC)')
fig.suptitle(f'Event {eid} ({EV.set_index("ID").loc[eid, "cat"]}), evaluation period, 3 h blackouts covering 25% of time (seed 0)', fontsize=12)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_timeline.png', dpi=130); plt.close(fig)

# operator log for the same window
st_ = np.where(np.isnan(sE[w0:w1]), "CAN'T TELL", np.where(aE, 'ALERT', 'NORMAL'))
# operator view: an ALERT is reported at once; a change to NORMAL or CAN'T TELL is reported once it has lasted 15 minutes (display only; scores and metrics are unchanged)
chg, cur = [], None
for i in range(len(st_)):
    if st_[i] != cur and (st_[i] == 'ALERT' or (st_[i:i + 30] == st_[i]).all()):
        chg.append(i); cur = st_[i]
oplog = []
for i in chg:
    msg = st_[i]
    if msg == 'ALERT' and topE[w0 + i] >= 0:
        msg += f' (strongest channel {CH[int(topE[w0 + i])]})'
    oplog.append(f'{tt[i]:%Y-%m-%d %H:%M} UTC  {msg}')
print('\n'.join(oplog[:40]))
open(f'{OUT}/operator_log_example.txt', 'w').write('\n'.join(oplog))

# %%
# Cover image 560x280 (rendered at 2x): the same window as the timeline, telemetry on top, the detector's state strip below
fig = plt.figure(figsize=(11.2, 5.6), dpi=100)
axc = fig.add_axes([0.04, 0.22, 0.92, 0.42])
for j in range(C):
    axc.plot(tt, Xb[w0:w1, j], lw=0.9, color=plt.cm.Greys(0.45 + 0.08 * j))
axc.axvspan(tt[lo_ - w0], tt[min(max(hi_ - w0, lo_ - w0 + 2), len(tt) - 1)], color='#f03e3e', alpha=0.25)
axc.set_xticks([]); axc.set_yticks([]); [sp.set_visible(False) for sp in axc.spines.values()]
axs = fig.add_axes([0.04, 0.13, 0.92, 0.06])
stv = np.where(np.isnan(sE[w0:w1]), 2, np.where(aE, 1, 0))
from matplotlib.colors import ListedColormap
axs.imshow(stv[None, :], aspect='auto', cmap=ListedColormap(['#d3f9d8', '#d9480f', '#adb5bd']), vmin=0, vmax=2, interpolation='nearest')
axs.set_xticks([]); axs.set_yticks([]); [sp.set_visible(False) for sp in axs.spines.values()]
fig.text(0.04, 0.86, "BLACKOUT: alert, normal, or can't tell", fontsize=26, weight='bold', color='#212529')
fig.text(0.04, 0.75, 'Anomaly detection that says so when telemetry is missing. Real ESA Mission1 data.', fontsize=14, color='#495057')
fig.text(0.04, 0.05, "state strip:  green = NORMAL   orange = ALERT   grey = CAN'T TELL (no telemetry)   red band = labelled anomaly", fontsize=10.5, color='#868e96')
fig.savefig(f'{OUT}/cover.png', dpi=100); plt.close(fig)

# %% [markdown]
# ## 10. numbers.json: every number quoted in the Writeup comes from here

# %%
def g(cond, level, method, col):
    r = agg[(agg.cond == cond) & (agg.method == method) & ((agg.level == level) if level is not None else agg.level.isna())]
    return None if r.empty or pd.isna(r.iloc[0][col]) else round(float(r.iloc[0][col]), 4)
NUM = {'dataset': 'ESA Anomaly Dataset v1.0 Mission1 channels 41-46', 'splits': SPLITS, 'versions': VERSIONS, 'hardware': HW,
       'events': {k: int(((TARGET.split == k)).sum()) for k in ('train', 'val', 'eval')}, 'E_variant': {k: v for k, v in CFG.items()}, 'E_clean_variant': {k: v for k, v in CFG_C.items()},
       'thresholds': THR, 'runtime': RUNTIME, 'attribution_top_channel_in_label': round(attr, 4),
       'peak_rss_gb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2),
       'peak_rss_largest_worker_gb': round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20, 2), 'raw_coverage': round(RAW_COV, 4),
       'diag_missing': DIAG, 'E_no_noise_scaling_variant': CFG_NA, 'table': {}}
for kind, level in CONDS:
    key = kind if level is None else f'{kind}_{level}'
    NUM['table'][key] = {m: {c: g(kind, level, m, c) for c in ('recall', 'recall_sd', 'recall_onset', 'delay_mean', 'fa24', 'fa24_sd', 'precision', 'f1', 'f1_sd', 'missed', 'missed_no_ev',
                                                              'delay_med', 'coverage', 'cant_tell', 'normal_wo_ev', 'recall_rel')} for m in METHODS}
json.dump(NUM, open(f'{OUT}/numbers.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
tick('done')
