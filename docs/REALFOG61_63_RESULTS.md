# RF61–RF63: physical-context tests and the biological-vs-common-bias distinction

The public RealFog Japan v1.2 release is unchanged. All camera comparisons use the original RF48 groups, a held mountain region and 80 km grid-centre exclusion; the stricter panel also removes the held observation year. No external station outcomes enter coefficient fitting or hyperparameter selection. Comparisons are retrospective and use the original camera observations and already inspected RF55/RF60 site cohorts.

## RF61: strength gates

[Run 53142829871](https://github.com/zuizui0223/kiri/actions/runs/53142829871) reproduced in CI and locally. RF54 biological direction and RF57 relative probability cap remain fixed. The new gate is a bounded linear strength estimated from inner held-region predictions with a fixed coefficient grid and penalty. Static variables are camera/station elevation relative to cell mean/SD, winter/summer precipitation ratio and winter temperature. Dynamic variables are sampled ERA5 cloud contact and VPD; these arms are camera-only because equivalent station climatological inputs are absent.

| Camera MAE (pp) | v1.2 | RF57 | terrain gate | climate gate | static joint gate | contact gate | VPD gate | dynamic joint gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 held regions | 7.43 | 3.99 | 4.22 | 4.25 | 4.37 | 3.99 | 4.09 | 4.28 |
| 5 held regions + year | 7.91 | 5.18 | 5.41 | 5.45 | 5.57 | 5.18 | 5.18 | 5.38 |

The static gate very slightly improves 1991–2020 near-saturated low-visibility station MAE 1.51→1.47 but worsens 2025 2.58→2.62, and degrades camera folds. The selected climate effects change sign across folds; no transferable physical gate supported. The scalar recalibration reproduces RF57.

## RF62: direct interaction rather than strength attenuation

[Run 53143090770](https://github.com/zuizui0223/kiri/actions/runs/53143090770) reproduced in CI and locally. Direct relative-capped residual ridge uses cloud-contact minus baseline, VPD, near-saturated contact, relative elevation and static climate, residualized biological variables, and explicit biological × physical features. Alpha and strength selected by nested outer-training folds. Main results in MAE pp:

| Camera panel | v1.2 | RF57 fallback | physics only | additive | dynamic interaction | joint static+dynamic | biology + regularized intercept |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5 joint trait regions | 7.43 | 3.99 | 8.14 | 6.11 | 5.94 | 6.07 | **3.81** |
| 5 regions + year | 7.91 | 5.18 | 8.35 | 5.86 | 6.55 | 6.37 | **4.93** |
| 9 fern regions | 4.94 | 3.03 | 5.65 | 5.62 | 4.66 | 4.68 | 5.38 |
| 9 fern regions + year | 5.59 | 4.07 | 5.85 | 5.84 | 5.25 | 5.18 | 6.13 |

No interaction arm surpasses RF57. Nine-region joint physical/fern interactions modestly outperform v1.2, but RF57 already improves more with fallback. In the same-height/hour pair diagnostic, only one region and 27 eligible camera pairs exist; baseline ordering already 100% and most models unchanged, so no meaningful rank gain could be established. In the five supported regions, the biology-only arm with a regularized intercept improves RF57, motivating RF63.

## RF63: bias-only ablation and unchanged external transfer

[Run 53143295616](https://github.com/zuizui0223/kiri/actions/runs/53143295616). The RF62 joint-biology/no-physical recipe was frozen for station transfer. Contrast a common regularized intercept alone, fern + intercept, lichen + intercept, joint without intercept, and joint + intercept. Same eligibility, buffer and signed/relative cap; no external station label fit. The candidate was selected for this follow-up after camera results were examined. Results:

| MAE pp | v1.2 | RF57 | common bias only | fern + bias | lichen + bias | joint no bias | joint + bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5 held camera regions | 7.43 | 3.99 | 6.33 | 5.35 | 3.83 | 4.13 | **3.81** |
| 5 held regions + year | 7.91 | 5.18 | 6.64 | 6.19 | 5.05 | 5.34 | **4.93** |
| 1991–2020 low visibility | 2.19 | 1.71 | 1.49 | **1.48** | 1.62 | 1.74 | 1.60 |
| 1991–2020 near-saturated low visibility | 2.28 | 1.51 | 1.37 | **1.36** | 1.41 | 1.55 | 1.39 |
| 2025 low visibility | 3.07 | 2.55 | 2.44 | 2.44 | **2.38** | 2.58 | 2.40 |
| 2025 near-saturated low visibility | 3.28 | 2.58 | 2.47 | 2.47 | 2.48 | 2.62 | **2.43** |
| Tanzawa Oyama | 11.72 | 11.34 | **9.31** | 10.82 | 10.51 | 11.75 | 10.05 |

Akagi unchanged at 16.59 due to unsupported trait grid. In the long-term near-saturated panel, joint-bias improvement vs RF57 persists after excluding Nikko (1.59→1.43); bias-only 1.33 in that sensitivity. That suggests biology adds predictive information beyond a common bias in the mountain camera comparison, especially lichen traits, but much of the station-normal gain is obtainable by regularized bias alone. Lichen versus combined difference on the camera panel is small (3.83 vs 3.81), so no strong attribution of synergy. Weather proxy is not direct fog; new-to-model observations from genuinely unseen mountains remain needed.

Decision: RF63 joint + regularized intercept is a promising *research candidate* versus RF57; no promotion based on these retrospective results. The static/dynamic physical interactions and their extra parameters are not adopted. Frozen publicly corrected cells remain unchanged.
