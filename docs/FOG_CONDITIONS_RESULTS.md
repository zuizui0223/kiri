# Kiri station fog under changing weather

[Design](FOG_CONDITIONS_DESIGN.md) · [Fixed-prediction replay](https://github.com/zuizui0223/kiri/actions/runs/49453890053) · [Humidity sensitivity](https://github.com/zuizui0223/kiri/actions/runs/49454034028) · [Conditional metrics](evidence/fog_conditions.json) · [Humidity metrics](evidence/fog_humidity.json)

## Primary result

The prespecified outside-night advantage of rotating terrain in humid ascending versus humid nonascending flow was −0.002215 in Brier reduction. Both the paired two-degree block interval [−0.006450, 0.001756] and UTC-day interval [−0.005656, 0.001515] include zero. Seven of 20 sites with both conditions favored greater alignment gain in ascending flow. Reports were sparse (10/164 ascending and 15/177 nonascending). Both fall below support. Neither proxy is an observed mechanism. The fixed gate scored 0.010589 versus 0.010145 for calibrated proximity on all outside nights. Keep the current baseline.

## Secondary and post hoc evidence

At ERA5 surface RH ≥90% in regional nights, north-up multiscale terrain reduced tabular Brier from 0.046016 to 0.045361. The decrease in summed squared error on positives was 2.0423 while negatives increased by 0.5114. For fog-positive rows 56/74 sites improved and mean error fell 0.017456 (block interval 0.009321 to 0.028431). Below 1,500 m 55/73 improved. Outside the region, the much larger apparent 29.42% reduction was 99.8% attributable to negative reports. Only 8/19 positive sites improved on their positives. Their pooled positive gain interval crossed zero. Dates and geography differ together.

The humidity split contrast and cutoff sweep were added after inspection. At 90% the incremental gain above versus below the cutoff was positive under both block and date resampling regionally, while the outside block interval includes zero. Sensitivity to cutoffs does not identify a physical threshold. No test-year fit was performed. The findings concern sampled fog reports and cannot validate annual cloud immersion. The 40,239 rows matched by station and time and repeated all five source Brier scores by panel.

## Humidity diagnostics

Values are Brier reductions times 1,000 for north-up terrain against tabular predictions. LOO gives the range of pooled reductions after dropping one block at a time. The contrast subtracts the below-cutoff gain.

| Panel | RH | Positive / n | Humid gain | LOO blocks | Contrast | Contrast block CI | Contrast day CI |
|---|---:|---:|---:|---|---:|---|---|
| night/outside/all | 85% | 54/1991 | 11.6665 | 2.9354 to 12.2534 | 11.2659 | -0.1334 to 30.4800 | 8.2743 to 14.3480 |
| night/outside/all | 90% | 46/1140 | 17.3140 | 3.6823 to 18.5950 | 16.2685 | -0.2318 to 45.6281 | 10.9593 to 21.7731 |
| night/outside/all | 95% | 25/382 | 20.3289 | 1.3825 to 23.1063 | 17.3020 | -1.2494 to 55.6841 | 5.8318 to 29.3519 |
| night/outside/lt1500 | 85% | 54/1805 | 3.1585 | 1.4276 to 3.3625 | 3.0986 | -0.3002 to 8.2959 | 1.4419 to 5.1805 |
| night/outside/lt1500 | 90% | 46/994 | 4.0764 | 1.1581 to 4.4806 | 3.6779 | -0.4863 to 10.7053 | 0.8855 to 7.4025 |
| night/outside/lt1500 | 95% | 25/322 | 1.6112 | 0.0442 to 2.1010 | 0.6077 | -1.8967 to 4.5485 | -1.9555 to 4.4991 |
| night/regional/all | 85% | 135/4005 | 0.3777 | 0.3064 to 0.4071 | 0.3772 | 0.1697 to 0.6145 | -0.0132 to 0.8797 |
| night/regional/all | 90% | 117/2338 | 0.6548 | 0.5414 to 0.7154 | 0.6559 | 0.3022 to 1.0509 | 0.0273 to 1.4317 |
| night/regional/all | 95% | 64/661 | 1.6473 | 1.3986 to 1.8527 | 1.6170 | 0.7832 to 2.7299 | 0.0946 to 3.2344 |
| night/regional/lt1500 | 85% | 133/3994 | 0.3736 | 0.3021 to 0.4029 | 0.3731 | 0.1654 to 0.6084 | -0.0190 to 0.8790 |
| night/regional/lt1500 | 90% | 116/2332 | 0.6518 | 0.5380 to 0.7122 | 0.6536 | 0.2986 to 1.0648 | 0.0209 to 1.4304 |
| night/regional/lt1500 | 95% | 64/660 | 1.6498 | 1.4008 to 1.8558 | 1.6207 | 0.7662 to 2.6826 | 0.0966 to 3.2416 |

## Full conditional scores

All scores and gains below are multiplied by 1,000. Positive gains favor the second model. Groups overlap. The reference is humid nonascending flow. Stable means weak wind with a positive lowest-level minus 2 m temperature difference at night. Strong means ≥5 m/s. Other excludes ascending humid flow and weak stable nights. The JSON stores summed errors for negative, then positive reports. Intervals are unadjusted.

| Panel | Condition | Fog / n | Positive sites / sites | Supported | Tabular | North | Wind | Physical | Gate | North minus wind [95% block interval] | Tabular minus north [95% block interval] |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| day/outside/all | total | 53/6407 | 15/99 | yes | 8.813 | 8.924 | 7.928 | 7.989 | 7.910 | 0.997 [-0.123, 3.400] | -0.111 [-0.353, 0.089] |
| day/outside/all | up | 14/130 | 4/29 | no | 93.909 | 95.523 | 95.505 | 99.390 | 95.505 | 0.018 [-3.653, 3.761] | -1.614 [-6.468, 5.220] |
| day/outside/all | ref | 7/120 | 3/42 | no | 54.329 | 56.609 | 56.417 | 55.630 | 55.630 | 0.192 [-1.054, 1.437] | -2.280 [-5.178, 0.382] |
| day/outside/all | weak | 21/2099 | 9/94 | no | 10.493 | 10.606 | 9.814 | 9.898 | 9.898 | 0.792 [-0.256, 2.841] | -0.112 [-0.469, 0.148] |
| day/outside/all | strong | 19/1266 | 6/76 | no | 14.850 | 15.355 | 14.367 | 14.136 | 14.207 | 0.988 [-0.238, 3.340] | -0.505 [-1.401, 0.054] |
| day/outside/all | humid | 28/512 | 9/61 | no | 50.065 | 51.084 | 50.852 | 51.731 | 50.745 | 0.232 [-0.893, 1.390] | -1.019 [-3.319, 1.124] |
| day/outside/all | other | 39/6277 | 13/99 | yes | 7.051 | 7.131 | 6.114 | 6.096 | 6.096 | 1.017 [-0.091, 3.489] | -0.080 [-0.245, 0.042] |
| day/outside/lt1500 | total | 53/6105 | 15/94 | yes | 8.207 | 8.256 | 8.278 | 8.383 | 8.300 | -0.022 [-0.203, 0.129] | -0.049 [-0.254, 0.127] |
| day/outside/lt1500 | up | 14/130 | 4/29 | no | 93.909 | 95.523 | 95.505 | 99.390 | 95.505 | 0.018 [-3.653, 3.761] | -1.614 [-6.468, 5.220] |
| day/outside/lt1500 | ref | 7/119 | 3/41 | no | 54.782 | 57.013 | 56.877 | 56.097 | 56.097 | 0.136 [-1.188, 1.407] | -2.231 [-5.213, 0.396] |
| day/outside/lt1500 | weak | 21/1916 | 9/90 | no | 10.664 | 10.607 | 10.716 | 10.840 | 10.840 | -0.109 [-0.351, 0.062] | 0.058 [-0.065, 0.227] |
| day/outside/lt1500 | strong | 19/1257 | 6/74 | no | 13.976 | 14.505 | 14.462 | 14.237 | 14.308 | 0.043 [-0.350, 0.463] | -0.529 [-1.419, 0.023] |
| day/outside/lt1500 | humid | 28/493 | 9/59 | no | 51.991 | 53.005 | 52.806 | 53.723 | 52.699 | 0.199 [-1.006, 1.390] | -1.014 [-3.520, 1.130] |
| day/outside/lt1500 | other | 39/5975 | 13/94 | yes | 6.343 | 6.358 | 6.380 | 6.402 | 6.402 | -0.023 [-0.149, 0.094] | -0.015 [-0.121, 0.079] |
| day/regional/all | total | 63/12985 | 45/192 | yes | 4.700 | 4.681 | 4.672 | 4.790 | 4.789 | 0.010 [-0.026, 0.044] | 0.019 [-0.012, 0.053] |
| day/regional/all | up | 2/120 | 2/75 | no | 17.634 | 18.076 | 18.277 | 18.437 | 18.277 | -0.201 [-0.648, 0.185] | -0.442 [-0.933, 0.060] |
| day/regional/all | ref | 5/298 | 5/147 | no | 17.126 | 17.207 | 17.220 | 17.939 | 17.939 | -0.013 [-0.447, 0.444] | -0.081 [-0.383, 0.274] |
| day/regional/all | weak | 36/2919 | 30/191 | yes | 11.638 | 11.558 | 11.469 | 11.922 | 11.922 | 0.089 [-0.044, 0.249] | 0.079 [-0.052, 0.224] |
| day/regional/all | strong | 0/2569 | 0/192 | no | 0.157 | 0.162 | 0.191 | 0.118 | 0.132 | -0.030 [-0.060, -0.003] | -0.005 [-0.021, 0.010] |
| day/regional/all | humid | 42/961 | 34/183 | yes | 41.234 | 41.330 | 40.906 | 42.572 | 42.552 | 0.424 [-0.116, 0.971] | -0.095 [-0.382, 0.198] |
| day/regional/all | other | 61/12865 | 44/192 | yes | 4.580 | 4.556 | 4.545 | 4.663 | 4.663 | 0.011 [-0.026, 0.047] | 0.024 [-0.008, 0.055] |
| day/regional/lt1500 | total | 63/12888 | 45/189 | yes | 4.736 | 4.716 | 4.707 | 4.826 | 4.825 | 0.010 [-0.028, 0.045] | 0.019 [-0.014, 0.054] |
| day/regional/lt1500 | up | 2/119 | 2/74 | no | 17.781 | 18.226 | 18.430 | 18.591 | 18.430 | -0.203 [-0.651, 0.186] | -0.445 [-0.942, 0.061] |
| day/regional/lt1500 | ref | 5/297 | 5/146 | no | 17.182 | 17.263 | 17.271 | 17.999 | 17.999 | -0.008 [-0.446, 0.446] | -0.081 [-0.383, 0.276] |
| day/regional/lt1500 | weak | 36/2913 | 30/189 | yes | 11.662 | 11.582 | 11.493 | 11.947 | 11.947 | 0.089 [-0.044, 0.250] | 0.080 [-0.052, 0.224] |
| day/regional/lt1500 | strong | 0/2524 | 0/189 | no | 0.158 | 0.164 | 0.193 | 0.119 | 0.134 | -0.029 [-0.062, -0.001] | -0.006 [-0.022, 0.010] |
| day/regional/lt1500 | humid | 42/959 | 34/181 | yes | 41.320 | 41.415 | 40.989 | 42.660 | 42.640 | 0.426 [-0.114, 0.976] | -0.095 [-0.383, 0.198] |
| day/regional/lt1500 | other | 61/12769 | 44/189 | yes | 4.614 | 4.590 | 4.579 | 4.698 | 4.698 | 0.012 [-0.025, 0.047] | 0.024 [-0.009, 0.057] |
| night/outside/all | total | 62/6024 | 20/87 | yes | 14.722 | 10.597 | 10.871 | 10.145 | 10.589 | -0.274 [-0.958, 0.138] | 4.124 [-0.058, 11.299] |
| night/outside/all | up | 10/164 | 7/29 | no | 121.429 | 67.368 | 69.077 | 56.404 | 69.077 | -1.708 [-5.073, 1.308] | 54.061 [-0.668, 146.341] |
| night/outside/all | ref | 15/177 | 6/40 | no | 85.326 | 82.288 | 81.781 | 77.605 | 77.605 | 0.507 [-1.348, 3.013] | 3.038 [-1.422, 11.360] |
| night/outside/all | weak | 23/2436 | 14/78 | no | 15.390 | 9.934 | 10.489 | 9.651 | 9.894 | -0.555 [-1.931, 0.227] | 5.456 [0.112, 13.738] |
| night/outside/all | stable | 15/1236 | 9/75 | no | 19.039 | 12.273 | 13.543 | 11.794 | 12.273 | -1.270 [-3.821, 0.161] | 6.765 [0.008, 20.815] |
| night/outside/all | damp_stable | 13/237 | 7/47 | no | 82.653 | 54.080 | 60.684 | 52.012 | 54.080 | -6.604 [-17.723, 0.803] | 28.573 [0.069, 82.311] |
| night/outside/all | strong | 24/1045 | 7/57 | no | 23.880 | 22.684 | 22.575 | 21.789 | 22.047 | 0.110 [-0.013, 0.298] | 1.195 [-0.285, 4.784] |
| night/outside/all | humid | 46/1140 | 19/67 | yes | 58.858 | 41.544 | 42.994 | 38.537 | 40.790 | -1.450 [-5.051, 0.784] | 17.314 [-0.218, 49.013] |
| night/outside/all | other | 37/4624 | 12/87 | yes | 9.783 | 8.136 | 8.092 | 8.064 | 8.064 | 0.044 [-0.118, 0.205] | 1.647 [-0.103, 3.889] |
| night/outside/lt1500 | total | 62/5720 | 20/83 | yes | 11.662 | 10.625 | 10.602 | 10.672 | 10.608 | 0.023 [-0.167, 0.187] | 1.038 [-0.118, 2.892] |
| night/outside/lt1500 | up | 10/139 | 7/28 | no | 68.059 | 68.251 | 68.118 | 66.533 | 68.118 | 0.133 [-1.324, 1.878] | -0.192 [-0.862, 0.415] |
| night/outside/lt1500 | ref | 15/175 | 6/38 | no | 85.551 | 83.214 | 82.660 | 78.489 | 78.489 | 0.554 [-1.321, 3.240] | 2.337 [-1.744, 10.476] |
| night/outside/lt1500 | weak | 23/2195 | 14/74 | no | 13.104 | 10.466 | 10.501 | 10.681 | 10.413 | -0.035 [-0.491, 0.350] | 2.637 [-0.010, 6.472] |
| night/outside/lt1500 | stable | 15/1143 | 9/71 | no | 12.969 | 12.215 | 12.480 | 12.731 | 12.215 | -0.265 [-1.037, 0.247] | 0.754 [-0.086, 2.236] |
| night/outside/lt1500 | damp_stable | 13/200 | 7/43 | no | 62.649 | 58.897 | 60.456 | 61.538 | 58.897 | -1.558 [-5.887, 1.440] | 3.751 [-0.535, 9.630] |
| night/outside/lt1500 | strong | 24/1041 | 7/56 | no | 22.418 | 22.556 | 22.455 | 21.872 | 21.926 | 0.101 [-0.020, 0.275] | -0.139 [-0.347, -0.008] |
| night/outside/lt1500 | humid | 46/994 | 19/63 | yes | 48.931 | 44.855 | 44.777 | 44.149 | 43.839 | 0.078 [-1.061, 1.129] | 4.076 [-0.630, 10.973] |
| night/outside/lt1500 | other | 37/4438 | 12/83 | yes | 9.560 | 8.410 | 8.317 | 8.392 | 8.392 | 0.093 [-0.033, 0.252] | 1.149 [-0.172, 3.318] |
| night/regional/all | total | 144/14823 | 90/192 | yes | 9.079 | 8.977 | 9.001 | 9.134 | 9.095 | -0.024 [-0.059, 0.007] | 0.102 [0.047, 0.164] |
| night/regional/all | up | 13/350 | 13/101 | no | 32.431 | 31.217 | 31.584 | 32.794 | 31.584 | -0.368 [-0.766, -0.041] | 1.215 [0.411, 2.346] |
| night/regional/all | ref | 26/669 | 26/177 | no | 36.372 | 36.266 | 36.082 | 38.158 | 38.158 | 0.184 [-0.203, 0.623] | 0.106 [-0.277, 0.493] |
| night/regional/all | weak | 60/2936 | 49/190 | yes | 19.062 | 18.766 | 18.855 | 18.485 | 18.433 | -0.090 [-0.214, 0.034] | 0.296 [0.111, 0.528] |
| night/regional/all | stable | 37/1979 | 33/189 | yes | 17.371 | 17.198 | 17.297 | 17.275 | 17.198 | -0.099 [-0.278, 0.067] | 0.173 [-0.021, 0.406] |
| night/regional/all | damp_stable | 27/461 | 24/140 | no | 53.129 | 52.337 | 52.745 | 52.481 | 52.337 | -0.408 [-1.086, 0.282] | 0.792 [-0.045, 1.837] |
| night/regional/all | strong | 4/2465 | 3/187 | no | 1.616 | 1.626 | 1.616 | 2.181 | 2.128 | 0.010 [-0.009, 0.042] | -0.010 [-0.048, 0.018] |
| night/regional/all | humid | 117/2338 | 74/191 | yes | 46.016 | 45.361 | 45.537 | 45.667 | 45.457 | -0.175 [-0.374, 0.009] | 0.655 [0.302, 1.065] |
| night/regional/all | other | 94/12494 | 71/192 | yes | 7.112 | 7.052 | 7.055 | 7.182 | 7.182 | -0.003 [-0.030, 0.023] | 0.060 [0.023, 0.101] |
| night/regional/lt1500 | total | 141/14701 | 89/189 | yes | 8.957 | 8.856 | 8.881 | 9.025 | 8.975 | -0.025 [-0.058, 0.005] | 0.102 [0.047, 0.165] |
| night/regional/lt1500 | up | 12/348 | 12/100 | no | 29.787 | 28.598 | 28.976 | 30.678 | 28.976 | -0.378 [-0.781, -0.055] | 1.189 [0.373, 2.329] |
| night/regional/lt1500 | ref | 26/665 | 26/175 | no | 36.590 | 36.483 | 36.298 | 38.376 | 38.376 | 0.185 [-0.204, 0.627] | 0.107 [-0.279, 0.500] |
| night/regional/lt1500 | weak | 60/2931 | 49/188 | yes | 19.094 | 18.798 | 18.888 | 18.516 | 18.464 | -0.090 [-0.214, 0.034] | 0.297 [0.111, 0.529] |
| night/regional/lt1500 | stable | 37/1976 | 33/188 | yes | 17.397 | 17.224 | 17.323 | 17.301 | 17.224 | -0.099 [-0.278, 0.067] | 0.173 [-0.021, 0.406] |
| night/regional/lt1500 | damp_stable | 27/461 | 24/140 | no | 53.129 | 52.337 | 52.745 | 52.481 | 52.337 | -0.408 [-1.086, 0.282] | 0.792 [-0.045, 1.837] |
| night/regional/lt1500 | strong | 2/2419 | 2/184 | no | 0.861 | 0.880 | 0.876 | 1.507 | 1.383 | 0.004 [-0.010, 0.033] | -0.019 [-0.053, -0.002] |
| night/regional/lt1500 | humid | 116/2332 | 73/189 | yes | 45.712 | 45.060 | 45.237 | 45.437 | 45.155 | -0.177 [-0.377, 0.007] | 0.652 [0.296, 1.065] |
| night/regional/lt1500 | other | 92/12377 | 70/189 | yes | 7.024 | 6.964 | 6.968 | 7.095 | 7.095 | -0.004 [-0.030, 0.022] | 0.060 [0.021, 0.101] |
