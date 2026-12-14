# ML-v0.8 completed — strong pooled AUC does not certify local discrimination

Run 49058320098, artifact 16653035181, completed. Exact archived V0.30
principal pair counts replayed, no new weather acquisition. Regional
model comparisons retain all 105 daytime and 103 nighttime distinct
GOES-pixel, discordant native ERA5 cell-time pairs. Augmented night
excludes 10 rows in potentially overlapping 2024 training geography
and retains 97 pairs. Do not compare scopes on different pairs.

Equal native-cell/time concordance:
| Candidate | Regional day | Regional night | Augmented night |
|---|---:|---:|---:|
| Archived ERA5 HGB | .52381 | .56796 | .55155 |
| Archived satellite-only | .57143 | .58252 | .58247 |
| Physical proximity calibrated | .52381 | .56796 | .55670 |
| Logistic | .44762 | .61650 | .64433 |
| Random forest | .55714 | .52913 | .44845 |
| HGB | .53333 | .53883 | .55670 |
| XGB | .52857 | .50485 | .51546 |
| XGB-offset | .51905 | .50485 | .52577 |
| Half physical + HGB | .56190 | .57282 | .60309 |

Primary regional night half physical vs HGB gain +.03398; day-cluster
95% sensitivity [-.02830,.10185], block-cluster [-.03013,.08850].
Augmented night gain +.04639, both intervals include zero. Regional day
gain +.02857, both intervals include zero. On elevation-matched <=50m
night pairs, regional HGB/half physical .50595/.53571 (84 pairs);
augmented .53659/.57927 (82 pairs). Logistic night ranking is the
highest point estimate among these candidates (.6165/.6443), but
no prespecified paired contrast establishes its superiority; do not
choose it on this inspected challenge. XGB and offset XGB are close
to chance on these local comparisons. Earlier 2018/2019 pooled AUCs
address a different estimand and cannot be directly subtracted from
conditional pair concordance. Neither advanced nonlinear models nor
physical mixture have established subgrid fog discrimination here.

The local challenge conditions on opposite labels; no marginal AUC,
Brier, prevalence, area frequency or calibrated local probability
claim. All original challenge data were previously inspected.
Do not release 90m fog, vegetation-height or ecological exposure
products on the basis of station-level validation. Priority is
observationally constrained local contrast (terrain, drainage, cloud
contact/height and local observations) with a fresh dense-site test,
not additional complexity on the same pooled predictors.
