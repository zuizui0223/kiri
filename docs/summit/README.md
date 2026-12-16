# Cloud height and fog at high stations outside Izaña

[Design](design.md) fixed in af1289f6 before [acquisition](https://github.com/zuizui0223/kiri/actions/runs/49834799561). This exploratory 2023 analysis leaves the stopped 2019 study unchanged. No change to MCI, CNN or release settings.

## Coverage

48 candidates × 384 slots yielded 8,686 classified NOAA ISD reports at 31 sites (228 fog). Missing files, unmatched metadata, unavailable and ambiguous observations stay unknown. Only 2,001 reports at 9 sites bracket station height in the nearest ERA5 grid column. Of these, 208 fog reports at 6 sites had controls. Requiring 300 m of supported profile below station left 1,280 reports at 5 sites (205 fog). This severe terrain selection limits inference. See support.csv. No extrapolation through model ground.

## Matched comparison

Each fog report gets the mean of all available nonfog controls in the same site, month and UTC hour, with reuse. Average differences within each site, then equally across sites. All includes twilight. Day and night separately require both sides to meet the same solar elevation criterion (at least 10° or at most −5°). These strata, threshold sensitivities and the lower-cloud subset are exploratory.

* At station elevation + 2 m, interpolated cloud fraction reached 0.25 in 30.0% of fog vs 7.4% of controls (paired difference +22.5 percentage points before rounding, positive at 5 sites, tied at 1). Omitting any one site gives +20.2 to +27.0 points. Continuous fraction increased at all six. Cloud only below (threshold reached below, absent at height and above) differed by +1.7 points with mixed signs.
* When both sides required cloud below, 61 matched fog reports remained at five sites. Contact increased by 16.1 points and below-only decreased by 18.2 points. Other configurations are possible.
* Maximum warming over a 300 m interval below station (10 m grid of bases starting at or above 1,000 m and above model ground) differed by −0.164 K, decreasing at 4 of 5 sites. Warming ≥1 K was less frequent at all five, 8.3% vs 14.5%. Night difference −17.6 points (73 matched fog), day −1.7 (94). The immediate last 300 m gave mixed signs. This does not establish a universal inversion mechanism.

summary.csv includes descriptive site bootstrap percentiles (10,000 draws, fixed within-site samples), leave-one-site-out bounds, direction counts and event-weighted differences. Few sites and repeated times limit precision. contrasts.csv gives individual sites. All proportions are conditional on fog status.

## Exploratory held-out station prediction

After inspecting contrasts, fit L2 logistic regressions to four deep-profile sites and score the fifth, cycling through all five. All classified deep reports included without matching. Equal-site means follow.

| Cumulative predictors | AUC | Log loss | Brier |
|---|---:|---:|---:|
| Seasonal harmonics, solar elevation, maximum sampled cloud fraction | .7245 | .4584 | .1434 |
| Add station-height fraction | .7719 | .4295 | .1328 |
| Add separate maxima above and below | .7743 | .4286 | .1331 |
| Add ≥1 K inversion indicator | .7711 | .4267 | .1326 |

Height improved AUC and log loss at every site. Inversion gave mixed results, with night AUC .7470 to .7539 and three of five sites improving. See transfer.csv. This is a same-year diagnostic using simultaneous weather. Independent years and broader terrain coverage are needed before product changes.

## Reproduction

Extract all 13 run artifacts here, copy ../../scripts/summit_sites.csv here, run `sha256sum -c inputs.sha256` then `python audit.py`. Tested with Python 3.12, numpy 2.3.5, pandas 2.2.3 and scikit-learn 1.8.0. To reacquire after expiry use .github/workflows/summit.yml at af1289f6. Archive hashes apply to the original run only. Sources are NOAA Global Hourly ISD via scripts/global_visibility.py and modified Copernicus Climate Change Service ERA5 via ARCO levels 85–137. Analysis and interpretation are the authors' responsibility.
