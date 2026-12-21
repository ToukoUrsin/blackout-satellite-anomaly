# BLACKOUT: evidence-aware anomaly detection for spacecraft telemetry

A causal anomaly detector for real ESA spacecraft telemetry that answers **ALERT**, **NORMAL** or **CAN'T TELL** every 30 s, and never reports NORMAL when it has no fresh data. Entry for the Kaggle hackathon "BLACKOUT: Save the Satellite" (Satellite Anomaly Detection track).

- **Notebook (public, reproduces every number):** https://www.kaggle.com/code/toukoursin/blackout-evidence-aware-anomaly-detection
- **Data:** ESA Anomaly Dataset v1.0 (Kotowski et al., 2024, arXiv:2406.17826, https://zenodo.org/records/12528696), Mission1, channels 41-46, 2000-2013, via the Kaggle mirror https://www.kaggle.com/datasets/sammahoney/esa-anomaly-dataset

## Results (evaluation 2009-2013, 45 labelled events, thresholds fixed on 2005-2008)

| Detector | Recall (clean) | False alerts / 24 h (clean) | 3 h blackouts: time reported NORMAL with no fresh data | Noise sd 0.5 x spread: false alerts / 24 h |
|---|---|---|---|---|
| B1 z-score, last value held (baseline) | 0.60 | 1.67 | 24% | 31 |
| E evidence-aware (validation-selected) | 0.49 | 0.016 | 0% (CAN'T TELL instead) | 0 |
| E-clean (best on clean validation) | 0.64 | 0.002 | 0% (CAN'T TELL instead) | 0 |
| E without noise scaling (ablation) | 0.49 | 0.000 | 0% (CAN'T TELL instead) | 0.006 |
| B2 rolling 7-day z-score | 0.36 | 0.000 | 24% | 0 |

Full tables (12 disruption settings x 3 seeds, B2 rolling baseline, precision, F1, delay, coverage, values relative to clean) are in the notebook output `results_summary.csv`. Honest negatives: E's clean F1 (0.46) is below the B2 baseline (0.52); its noise scaling causes most of its clean false alerts and its false alerts under missing readings (0.28/day at 50% missing; 0.001/day without the scaling), and only pays off at the strongest noise level (without it: 5.1 false alerts/day at sd 1 x spread). The writeup ([WRITEUP.md](WRITEUP.md)) has all tables.

## Pre-registered transfer tests on unseen ESA telemetry (21 Dec 2026)

The detector was frozen and tested on Mission1 channel groups it had never loaded. Each test plan was committed before the data were read: [PREREG.md](PREREG.md) (commit 967590f) and [PREREG2.md](PREREG2.md) (commit f5a2d7f). Notebook: https://www.kaggle.com/code/toukoursin/blackout-transfer-test-unseen-esa-telemetry (code: `src/transfer.py`).

- **Test set 1** (subsystem_6 groups 3-7, 29 channels): the two submitted variants E and E-clean lost to the rolling baseline B2 (pooled clean F1 0.019 and 0.008 vs 0.129). They use statistics fixed on 2000-2004, and those do not survive drift on new channels.
- **Test set 2** (groups 9, 10, 13, 14, 18; 20 channels, 3 subsystems; 28 unique events): **E-roll** is E with B2's rolling 7-day statistics, pre-registered as the primary. It scored pooled clean F1 0.118 vs 0.048 for B2, a difference of +0.070 with a 95% month-bootstrap interval of [+0.014, +0.148]. Recall was 0.39 vs 0.23, with fewer false alerts (0.041 vs 0.063 per day per group). E-roll is also better under 3 h and 12 h blackouts and with one channel lost. It is worse at 80% missing and with only one channel left. No detector survives added noise on these channels, and the absolute F1 stays low.

## How it works

- Per channel, only on fresh readings: a level z-score against training statistics; optionally a jump score scaled by the time since the previous reading, and a cross-check against the sibling channels.
- Each part is divided by its 99.9th percentile on nominal training data, and scaled by the channel's current noise relative to training, so added noise raises the bar instead of the alarm.
- Alarm score = second-highest channel score (two channels must agree), causally smoothed. No reading from any channel in the last 5 minutes -> CAN'T TELL.
- Chronological split: train 2000-2004, validation 2005-2008, evaluation 2009-2013. Thresholds and the variant are chosen on validation only.

## Reproduce

1. Open the notebook on Kaggle, attach the dataset above (already attached in the public version), Run All. CPU only, about 35 min, ~3.3 GB RAM (main process), no internet, credentials or paid API.
2. Or locally: `src/blackout.py` is the same code as a `# %%` script; `python tools/py2nb.py src/blackout.py out.ipynb` rebuilds the notebook. It expects the dataset under `/kaggle/input/esa-anomaly-dataset`.

Seeds: evaluation 0, 1, 2; validation disruptions 100. Versions are printed in the notebook (Python 3.13, numpy 2.1, pandas 2.3, numba 0.61, matplotlib 3.10).

## Real vs artificial

All telemetry and labels are real ESA data. Every disruption (missing readings, blackouts, noise, lost channels) is artificial and applied by the notebook to the evaluation period only, independent of the labels.

## Limitations

One subsystem of one mission; during blackouts the detector knows nothing and says so; events entirely inside a blackout are lost; slow in-range rare events are mostly missed; 35 validation events make the variant choice noisy. An earlier development version was once scored on the evaluation period (disclosed in the notebook).

## Credits

Built by Touko Ursin with AI agents (Claude), which wrote the code and text under his direction. Data: European Space Agency, ESA Anomaly Dataset (Kotowski, Haskamp, De Canio et al., 2024; terms on the Zenodo record). Code licence: Apache-2.0.
