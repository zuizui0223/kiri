# Do upstream cloud and forced ascent improve the fog-side hindcast?

The joint model did not improve on the previous wind baseline in either external region. Four-year mean AUC differences were −.081 in the Alps (paired date percentile interval −.120 to −.044) and −.002 in the Sudetes (−.025 to +.018). The 447 external observations come from two pairs. The primary comparison is conditional on discordant reports.

| Predictors | Alps AUC | Sudetes AUC |
|---|---:|---:|
| Previous wind baseline | .8104 | .9403 |
| Add local lags | .8147 | .9403 |
| Add upstream lags | .7942 | .9304 |
| Add reverse lags | .8133 | .9409 |
| Add ascent terms | .7789 | .9503 |
| Add upstream and ascent | .7295 | .9381 |

Joint balanced accuracy fell from .714 to .645 in the Alps and .855 to .812 in the Sudetes. Ascent alone improved Sudetes AUC in all four years but reduced balanced accuracy to .835 and lost AUC in three Alpine years. Upstream lags were weaker than local lags. Both upstream heights at both times were supported for 100% of Alpine and 96% of Sudetes observations. Complete-support refits preserved the joint losses (.812 to .733 and .938 to .934).

In an additional exploratory comparison, the instantaneous cloud contrast alone (cloud) scored .687 in the Alps and .743 in the Sudetes. Adding both processes directly (cloud_joint) gave .536 and .704. The cloud_adv and cloud_lift variants add one process each. These tests do not rule out advection with time-varying winds or cloud growth in transit. Keep the production index unchanged.
## Question and sampling

The [design](design.md) was fixed before extracting lagged fields. The outcome is which station reported fog **given that exactly one did**. The test measures the vertical cloud component of MCI at individual hours. It does not measure mapped 1991–2020 frequency, unconditional fog occurrence, forecast lead time or 90 m spatial accuracy. These regions were previously screened. All improvements are exploratory.

A = Alps (Villacher Alpe and Kredarica, 247 reports), S = Sudetes (Pec pod Sněžkou and Śnieżka, 200). C and P are the two Romanian training pairs, 740 reports together. Training uses Romania in 2021–23 excluding the target year and target pair. The two external pairs are never used for fitting. Models use training-only standardization, class-balanced logistic regression with C=1, and threshold .5. Means give the four years equal weight. For paired AUC differences, resample UTC dates 5,000 times within each pair-year with fits fixed, discarding one-class draws. Dates do not fully capture multiday dependence or geographic uncertainty. The codes sensitivity uses records with available codes at both stations.

## Predictors

* dry_flow is the previous [wind comparator](../humidity/README.md) with current cloud fraction and temperature contrasts, speeds and horizontal wind components at both heights, vector shear and a solar proxy. All 16 pair-year baseline AUC values must reproduce.
* For each height, trace back the current horizontal wind at that height for 1 and 3 hours from the shared ERA5 center, holding velocity and geometric height fixed. Interpolate archived cloud fraction vertically at station elevation +2 m on each surrounding grid column and then bilinearly at the displaced point. Upper minus lower contrasts at the two lags enter advection. These are approximate source locations, not observed cloud tracks. Reanalysis uses current weather and cannot be interpreted as an advance forecast.
* local retains the same time lags without movement. reverse traces in the opposite direction as a control. adv1h and adv3h are single-lag sensitivities. If either height lacks bilinear support at a lag, use the local contrast for that lag. Never extrapolate a profile below the model surface. support.csv gives fractions with valid displaced samples. supported.csv refits the models with complete support for both upstream lags (both), or both upstream and reverse lags (common).
* The local kinematic uplift proxy is the positive part of horizontal wind dotted with the 1 km DEM slope vector at each reference coordinate. uplift adds its upper minus lower difference. wetlift multiplies each site's proxy by its ERA5 specific humidity before differencing. lift includes both. These are potential upslope motion and moisture transport proxies. They do not resolve actual vertical air velocity, blocked flow or condensation. down and qflux are exploratory downslope and speed times specific humidity controls.
* joint adds both advection and lift to dry_flow. lag_lift substitutes stationary cloud lags. No feature selection on test outcomes.

## Reproduction

Restore [humidity inputs](../humidity/README.md) and their prerequisites, including reference terrain and the frozen list of hours. Unpack the [20 advection artifacts](https://github.com/zuizui0223/kiri/actions/runs/50012671096) here. Check each folder's inputs.sha256 and run `OPENBLAS_NUM_THREADS=1 python evaluate.py` here with NumPy, pandas and scikit-learn. See scripts/mountain_advection.py for 25 × 25 grid windows at 2,057 unique lag times and model levels 85–137. Sources are NOAA ISD, modified Copernicus ERA5 via ARCO and Copernicus DEM GLO-90. No production changes.
