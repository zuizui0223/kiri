# Kiri V1.8.1 and daytime ground fog — spatial transfer test

[Plan](../fog181-plan.md) · [ERA5 extraction](https://github.com/zuizui0223/kiri/actions/runs/52256155694) · [METAR acquisition](https://github.com/zuizui0223/kiri/actions/runs/52256204215) · [Scoring](https://github.com/zuizui0223/kiri/actions/runs/52256709355)

**Decision.** Keep the released low-cloud map unchanged. ERA5 reduces fog frequency error relative to calibrating Kiri alone. The combined model does not establish incremental skill over ERA5 in the Japanese mountain panel. The earlier [vertical profile diagnostic](../contact/) used matched cases and controls, so its hit counts cannot estimate prevalence.

## Design

Sample 09, 12 and 15 JST on days 3, 10, 17 and 24, May–October within August 2023–October 2025. Use the archived ISD fog flag where available (through August 2025, 13 months). Require 90 matched reports, 12 months and a valid Kiri total (3 by 3 window, at least four valid pixels). Average within year-month then equally across months. Ten sites including two airports qualify. Fuji has no usable labels. The auxiliary 61-airport METAR panel uses visibility below 1 km and a standalone FG code. It is a separate analysis and can overlap geographically. Neither panel certifies an untouched network.

At the nearest ERA5 grid cell use the pressure level nearest station elevation above model ground (5 m tolerance). Combine log-transformed specific cloud liquid water, RH derived from humidity and temperature, and exponential cloud-base proximity relative to station elevation (200 m scale, missing base contributes zero). Attenuate water and RH for height mismatch over 200 m. Five of ten sites have zero matched levels within 200 m. Use only paired timestamps for station predictors. Fit nonnegative ridge models on standardized predictors with a free intercept and equal site weights. All predictions estimate percent frequency, not event detection. The constant model is the training mean per fold.

## Excluding each site and its 125 km neighbourhood

| Model | Matched MAE (pp) | Spearman | Other dates MAE (pp) | Spearman |
|---|---:|---:|---:|---:|
| Calibrated V1.8.1 | 2.695 | −0.368 | 2.207 | −0.187 |
| ERA5 | 1.899 | −0.007 | 1.400 | 0.252 |
| Combined | 1.980 | −0.007 | 1.472 | 0.252 |

Matched reports contain 14 fog flags in 1,397 observations, eight at Unzendake. Other days contain 50 in 8,805 and reuse the same predictions and sites. Adding RH alone to Kiri gives 1.986 pp matched MAE, close to the full model. This is exploratory.

Training sets vary from 2 to 9 sites. Pooled held-out ranks are sensitive to fold intercepts. Raw Kiri ranks correlate at 0.576 and 0.472 respectively. When both sites and their neighbours are excluded together and one fit ranks each pair, concordance declines from 71.4% to 67.9% (28 comparable pairs, ties in prediction count half) and from 71.2% to 69.7% (33 pairs). These are cross-site comparisons, not a within-massif validation. Leaving only the station out gives a more optimistic combined matched rho of 0.576. The auxiliary airport panel improves from 0.429 to 0.384 pp and rho 0.250 to 0.431 on sampled dates, but other-date MAE barely changes (0.301 to 0.300 pp).

See metrics.csv for subsets and ablations, coverage.csv and predictions.csv for site diagnostics, pairs.csv for joint holdouts, paired.csv for combined minus reference differences and omit.csv for deletion sensitivity. The 10,000 site resamples and deletions condition on existing predictions without refitting and ignore spatial dependence. Treat intervals as descriptive. Inputs are pinned to Actions runs in the workflow and may expire.
