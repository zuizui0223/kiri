# RF39 full seasons and RF40 follow-up

Released RealFog Japan v1.2 remains unchanged. RF39B run 52950381426 and RF39E run 52951199087 succeeded. 2018+2019 May–October, 2,944 three-hour slots, 448 reused + 2,496 new, 753 representative elevation strata of 251 20-km regions, 32 matched shuffles. Source photometeorology reconstruction preserves released warm-hour group frequencies. Rain and shortwave are preceding-hour values, not complete 3-hour accumulations.

## Completed RF39B/E
Joint held-out block and genus species-weighted choice NLL, lower better:
| Panel | Static | Weather | Shuffle two | Chronological two |
|---|---:|---:|---:|---:|
| 343 taxa | 1.153662 | 1.156769 | 1.157214 | 1.157293 |
| anatomy 40 | 1.064846 | 1.071727 | 1.080739 | 1.079069 |
| LMA/N 89 | 0.947815 | 0.953861 | 0.956278 | 0.955365 |

Chronological vs shuffle deltas: morphology +0.000079 (block bootstrap -0.000759,+0.000918), anatomy -0.001669 (-0.006113,+0.003664), LMA/N -0.000912 (-0.001843,+0.000133). No chronology model improves pooled static NLL across these three panels. Separate 2018/2019 analyses likewise do not improve on static.

Regional unweighted average diagnostics:
| State proxy | Rain-only | Reconstructed chronological | Frequency-/rain-matched shuffle |
|---|---:|---:|---:|
| Fraction of samples after 48h dry-state threshold | 0.158654 | 0.130999 | 0.083406 |
| Potential wetness-weighted daylight | 0.293050 | 0.315719 | 0.337267 |

Chronological fog improves dry-state burden by 2.765 pp and daylight wetness by 2.267 pp vs rain only; shuffled fog improves by 7.525 and 4.422 pp. Both chronological gains smaller than matched shuffle in 251/251 regions; modeled wetness proxy, not observed leaf dehydration or photosynthesis. Mean modeled fog contact fraction 0.74015, max regional reconstructed-target discrepancy 0.00103, no zero-cloud-score assignments.

## RF40A — fixed static model + orthogonalized exposure
[Run 52974463536](https://github.com/zuizui0223/kiri/actions/runs/52974463536). Keep RF39's choice sets, taxa, grouped CV and static ridge coefficients as locked offsets. Add six weather residuals from a training-grid-only ridge, then expose two fog benefits (dry48 reduction and daylight wetness increment vs rain-only), and both upper-tail opportunities (maximum across three altitude strata minus weighted mean). Residualize new features against static and weather predictors using training grids only. Compare actual vs matched shuffle, means vs opportunity, then add only two trait interactions. Evaluate pooled joint held-out region and genus, report regional/genus splits and apply pooled fitted coefficients to each year's weather predictors (not a biological temporal holdout). No map or release modification.

## RF40B — direct dated photo validation
[Run 52974214731](https://github.com/zuizui0223/kiri/actions/runs/52974214731). Reuse 71,030 archived fractional slope-obscuration observations on 1,867 unique 3-hour timestamps through 2025, 154 camera altitude bands and 10 mountain regions. Exclude 2026 to use complete historical ERA5. Join exactly on camera, altitude and JST hour to RF33 archived v1.2 geometry/rates; use representative native elevation. Obtain ERA5 on actual photo dates, not climatological surrogate. Evaluate fixed cloud proximity, cloud / humidity / sampled rain with nonnegative constrained slopes trained on other mountain regions; balance predicted rate exactly to v1.2's archived camera-height-hour marginal on sampled dates, without using held-out photo labels. Assess fractional Brier/MSE, cross-entropy, and 3-hour adjacent photo-change errors. The previously examined camera sites are not completely untouched independent mountains; dated evaluation is new. Slopes are photo proxies, not point visibility; sparse daytime observations do not validate nocturnal wetness or uninterrupted event duration. Baseline and new predictions have identical mean within camera-height-hour, so this is timing rather than marginal-frequency improvement. No published release modification.
