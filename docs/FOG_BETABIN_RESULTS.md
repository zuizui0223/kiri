# Kiri | Annual count regression and environmental support

[Design](FOG_BETABIN_DESIGN.md) · [Count regression](https://github.com/zuizui0223/kiri/actions/runs/49484328067) · [Distance audit](https://github.com/zuizui0223/kiri/actions/runs/49484478987) · [Results](evidence/fog_betabin.json)

Do not replace the stack. Both outside night panels had higher beta-binomial (BB) RMSE than the stack. The intercept-only BB outperformed the full BB in both. Night precision was 100.14 and day precision 237.82 at three-hour cadence. These common dispersions do not separately identify time dependence and site heterogeneity. Nominal count intervals condition on fixed parameters and known observation counts. Day coverage fell to 44/58 in outside 2023 and 33/43 in extra 2024.

All four previously flagged errors occurred beyond the source distance cut in their original regimes. Yet overall Spearman correlations of absolute annual NN error with distance were only 0.133 and 0.040 on the outside and extra night panels. Distance flags unusual conditions without reliably ranking all errors. The post hoc NN guard retains the stack where standardized environmental distance exceeds the source cut. Outside-night RMSE fell from 5.900 to 2.498 points, close to the stack at 2.509. Removing the two previously identified outside stations changes the comparison to 2.214 versus 2.236. In extra night the guard scored 1.695 against the stack at 1.818 and NN at 1.690. These are exploratory diagnostics, not new independent panels. No product update.

## Three-hour station audit

| Regime | Panel | Sites | Annual NN | Guard NN | Stack | BB coverage near | BB coverage far |
|---|---|---:|---:|---:|---:|---:|---:|
| night | extra_full | 36 | 1.690 | 1.695 | 1.818 | 19/20 | 13/16 |
| night | extra_omit | 34 | 0.856 | 0.836 | 1.077 | 19/20 | 13/14 |
| night | outside_full | 50 | 5.900 | 2.498 | 2.509 | 14/15 | 28/35 |
| night | outside_omit | 48 | 2.214 | 2.236 | 2.249 | 14/15 | 28/33 |
| night | regional_full | 183 | 1.161 | 0.950 | 0.921 | 171/177 | 5/6 |
| day | extra_full | 43 | 1.674 | 1.549 | 1.560 | 21/26 | 12/17 |
| day | extra_omit | 41 | 0.865 | 0.958 | 0.978 | 20/25 | 12/16 |
| day | outside_full | 58 | 5.619 | 2.588 | 2.591 | 23/25 | 21/33 |
| day | outside_omit | 56 | 1.134 | 0.961 | 0.969 | 23/25 | 21/31 |
| day | regional_full | 185 | 0.383 | 0.389 | 0.429 | 174/177 | 7/8 |

Omit excludes the four previously named outliers where present. Regional is 2020, outside 2023 and extra 2024. Reference targets are annual off-date ISD report rates under the [prior protocol](FOG_ANNUAL_DESIGN.md). Predictors still use sampled dates. Hourly sensitivity changes station composition. JSON metrics are RMSE, MAE and bias in probability units. Rho arrays use all features, terrain, weather and reporting coverage. Influence lists station, SSE share, distance ratio, reference and prediction. Near/far arrays in audit give sites, covered sites and mean interval width.

## Station performance

Panel is regime / UTC cadence hours / geography. RMSE and predictive interval mean width in percentage points. Coverage is percent. Far is the number beyond the all-feature threshold.

| Panel | Sites | Far | Physics | Stack | Annual NN | BB intercept | Binomial | BB | Guard BB | Coverage | Width |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| night/3/extra | 36 | 16 | 1.874 | 1.818 | 1.690 | 1.793 | 1.979 | 1.917 | 1.804 | 88.889 | 2.960 |
| night/3/outside | 50 | 35 | 2.033 | 2.509 | 5.900 | 2.160 | 5.582 | 4.958 | 2.498 | 84.000 | 3.961 |
| night/3/regional | 183 | 6 | 0.977 | 0.921 | 1.161 | 0.907 | 1.028 | 1.073 | 0.992 | 96.175 | 3.846 |
| night/1/extra | 24 | 8 | 1.260 | 0.843 | 0.847 | 0.783 | 0.881 | 0.795 | 0.760 | 91.667 | 2.772 |
| night/1/outside | 22 | 14 | 1.061 | 0.769 | 0.670 | 0.660 | 2.123 | 1.940 | 0.755 | 90.909 | 3.205 |
| night/1/regional | 183 | 6 | 0.919 | 0.869 | 1.111 | 0.852 | 1.081 | 1.099 | 0.972 | 95.082 | 3.887 |
| day/3/extra | 43 | 17 | 1.788 | 1.560 | 1.674 | 1.566 | 1.916 | 1.899 | 1.634 | 76.744 | 1.964 |
| day/3/outside | 58 | 33 | 1.432 | 2.591 | 5.619 | 2.476 | 8.514 | 8.520 | 2.593 | 75.862 | 1.882 |
| day/3/regional | 185 | 8 | 0.569 | 0.429 | 0.383 | 0.415 | 0.429 | 0.448 | 0.406 | 97.838 | 1.593 |
| day/1/extra | 27 | 10 | 0.900 | 0.946 | 0.886 | 0.928 | 1.221 | 1.130 | 1.057 | 66.667 | 1.618 |
| day/1/outside | 25 | 15 | 0.538 | 0.692 | 0.447 | 0.626 | 1.309 | 1.534 | 0.706 | 76.000 | 1.588 |
| day/1/regional | 185 | 8 | 0.525 | 0.398 | 0.354 | 0.383 | 0.390 | 0.418 | 0.370 | 95.676 | 1.417 |

## Paired RMSE intervals

Comparator minus BB in percentage points. Positive favors BB. Separate 95% percentile intervals from 2000 two-degree block draws, conditional on trained models.

| Panel | Stack | Annual NN | BB intercept | Binomial |
|---|---|---|---|---|
| night/3/extra | -0.183 to 0.022 | -0.506 to -0.035 | -0.262 to -0.024 | 0.015 to 0.126 |
| night/3/outside | -5.354 to -0.139 | -0.575 to 1.817 | -5.699 to -0.320 | -0.138 to 1.935 |
| night/3/regional | -0.345 to 0.019 | -0.105 to 0.309 | -0.384 to 0.028 | -0.119 to 0.034 |
| night/1/extra | -0.149 to 0.233 | -0.139 to 0.231 | -0.161 to 0.106 | -0.002 to 0.174 |
| night/1/outside | -2.550 to 0.253 | -2.634 to 0.103 | -2.692 to 0.136 | -0.016 to 0.690 |
| night/1/regional | -0.464 to -0.030 | -0.190 to 0.194 | -0.509 to -0.022 | -0.076 to 0.042 |
| day/3/extra | -0.570 to -0.128 | -0.672 to -0.057 | -0.593 to -0.149 | -0.098 to 0.194 |
| day/3/outside | -10.421 to -0.357 | -5.028 to -0.183 | -10.647 to -0.348 | -0.138 to 0.039 |
| day/3/regional | -0.146 to 0.108 | -0.176 to 0.035 | -0.159 to 0.089 | -0.040 to 0.008 |
| day/1/extra | -0.449 to -0.003 | -0.535 to -0.066 | -0.478 to -0.023 | 0.022 to 0.178 |
| day/1/outside | -1.523 to 0.042 | -1.614 to -0.006 | -1.552 to 0.031 | -0.703 to 0.011 |
| day/1/regional | -0.148 to 0.106 | -0.176 to 0.038 | -0.161 to 0.086 | -0.065 to 0.012 |