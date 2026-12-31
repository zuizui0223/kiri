# RF31 and RF31b: native terrain support and cloud-relative switching

## RF31 (run 52882907027, completed successfully)

Published v1.2 unchanged. Verified SHA256 and 1,789 changed plus 880 conservatively protected buffer cells. 13 actual 90 m DEM tiles, 32,443 native samples, 902 release cells. All 462 prior band/hour rows retained; 171 wholly unprotected. 18/18 ERA5 profile workers and evaluator passed.

Region-balanced mean absolute error (percentage points; smaller is better).

| Panel | v1.2 old support | v1.2 native support | Coarse elevation | Subgrid elevation | Additive cloud | Adaptive signed cloud geometry |
|---|---:|---:|---:|---:|---:|---:|
| Old LOMO, 5 regions | 10.417 | 9.908 | 6.361 | 6.546 | 6.641 | 6.611 |
| Old fixed holdout, 3 regions | 9.048 | 8.480 | 5.139 | 4.735 | 5.050 | 4.957 |

Terrain support alone improves measurement matching, not the stored grid. The subgrid elevation-only model improves fixed-panel MAE 0.405 pp from coarse elevation model; it does not improve old LOMO. Combining elevation and cloud predictors does not beat subgrid-only on either panel. At Tateyama, native-support v1.2 4.567 pp, subgrid elevation 5.316 pp and adaptive signed cloud geometry 6.074 pp. No general adoption.

### New independent observation support

| Mountain | Observed elevation | Native DEM | 500 m elevation | Native distance |
|---|---:|---:|---:|---:|
| Tanzawa Oyama | 1252 m | 1244.95 m | 1144.94 m | 25.17 m |
| Akagi station | 1500 m | 1492.92 m | 1500.29 m | 40.99 m |

Tanzawa Oyama is now matched where RF30c could not match the actual summit because of grid-average height. Akagi is a second published observation benchmark, a fog sensor rather than visibility. Neither is used to fit the models. The original 1991-2020 annual/seasonal product climatology is compared with published observed-period aggregates; correction changes only May-Oct three sampled daytime hours, and the Akagi observation exposure by month is approximated by calendar durations. Thus not an exact same-period, all-hour point match.

| Benchmark | Observed | v1.2 approximate matching aggregate | Elevation-only subgrid | Adaptive cloud |
|---|---:|---:|---:|---:|
| Oyama 2009-2019 annual | 30.000% | 33.340% | 33.196% | 32.920% |
| Akagi 2009-2016 sensor period | 14.343% | 29.807% | 27.587% | 27.447% |

Both adaptive estimates are slightly closer to their published aggregate than subgrid-only, but differences are small and Akagi's instrument and temporal coverage differ; do not interpret as strict vision-frequency test. Oyama single-year 2019 observed 35% also illustrates interannual variation. Fresh matched daytime visibility: zero stations (Haigamine can now spatially match native terrain but has no balanced validated reports; Yahikoyama and Tsukubasan still have no native match). New direct visibility adoption test not satisfied.

## RF31b: explicitly switch the two expert models

Exploratory follow-on after RF31 results were inspected. Uses the exact fixed RF31 artifact and checks all RF31 prediction arms reproduce to 1e-8. Separately fit subgrid-elevation-only and cloud geometry-only residual experts. Compare a 50:50 mixture, weights from probability of lying above a cloud, native/coarse contact disagreement, combined relative position and region-averages, plus cloud-contact probability conditional on a cloud layer existing. The contact-conditional gate was added after inspecting the RF31 feature geometry and comparative performances, and must be treated as an exploratory candidate rather than a preregistered success. Also compare a strongly regularized learned mixing gate trained using inner, buffered leave-mountain-out counterfactual predictions from the outer training regions alone.

The same prior fixed holdout and externally sourced aggregate observations remain diagnostic. Neither fixed holdout outcomes nor external aggregate targets are used to fit the gate. No new matched visibility observations, no adoption and no release change.

Links: [RF31 run](https://github.com/zuizui0223/kiri/actions/runs/52882907027), [RF31b run](https://github.com/zuizui0223/kiri/actions/runs/52883755658), [plan and source registry](REALFOG31_PLAN.md).
