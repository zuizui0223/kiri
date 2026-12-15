# Wind alignment and terrain scale for station fog

[Protocol](FOG_WIND_DESIGN.md) · [Acquisition](https://github.com/zuizui0223/kiri/actions/runs/49439075894) · [Evaluation](https://github.com/zuizui0223/kiri/actions/runs/49439273815) · [Day predictions](https://github.com/zuizui0223/kiri/actions/runs/49439273815/artifacts/16831813984) · [Night predictions](https://github.com/zuizui0223/kiri/actions/runs/49439273815/artifacts/16833321931) · [Full metrics](evidence/fog_wind.json)

## Findings

Keep north-up as the reference orientation. The primary outside-region night Brier contrast for the three-scale network was −0.000274 (paired block interval −0.000970 to +0.000134, 85 blocks). Upwind error rose 2.58%. Conditional mean squared error increased on both positive and negative reports. Upwind performed better than the single shuffled-direction fit in pooled Brier, but its interval also included zero. Neither comparison establishes a portable direction effect.

Outside-region daytime Brier fell 11.17% relative to north-up. The gain interval crossed zero. The five stations at or above 1,500 m had 302 negative observations and no positives. Their pooled contribution exceeded the net improvement because below 1,500 m error increased by 0.26%. AUC decreased from 0.8806 to 0.8368. The night high subset had four stations and 304 negative reports. Below 1,500 m the night orientation benefit was 0.21%.

For outside nights, adding scales to the north-up 33-cell model reduced Brier by 15.49%, falling to 1.53% below 1,500 m. Both intervals include zero. The north-up 65-cell model had slightly lower full-sample night Brier than the scale stack, but the 33-cell model scored slightly better than 65 below 1,500 m. No unique terrain scale is supported. The calibrated proximity baseline retained lower full-sample outside nighttime Brier and site frequency RMSE than any terrain model. This retrospective comparison does not establish mountain cloud contact or determine an optimal physical length scale.

## Audit

667 wider patches, 99.10% finite pixels, 719,894 jointly finite central samples checked against the prior extraction. 658 passed the wide-window center and coverage checks. External support retained 99 daytime and 87 nighttime stations, including every outside positive report. Each job checked cardinal directions and center alignment. Re-reading the exported predictions reproduced counts, Brier and rank AUC where defined across 20 overlapping groups. The JSON class errors are sums of squared errors ordered negative then positive. The separate jobs use the same architecture and schedule across terrain variants. This architecture differs from the earlier single-channel CNN, so use the concurrent controls.

## Contrasts

Positive values favor the second model. Intervals are unadjusted. The prefixes n and w indicate north-up and upwind, with numbers giving the source window width. North and wind combine all three scales. Shuffle permutes active directions within station and data partition. Regional 2020 and outside 2023 differ in geography and year.

| Sample | Contrast | Blocks | Brier reduction × 1,000 | 95% interval × 1,000 | Relative reduction (%) |
|---|---|---:|---:|---|---:|
| day/outside/all | north-wind | 95 | 0.9966 | -0.1373 to 3.2011 | 11.17 |
| day/outside/all | shuffle-wind | 95 | 0.1810 | -0.2206 to 0.8088 | 2.23 |
| day/outside/all | n33-north | 95 | -0.6826 | -2.1743 to 0.1502 | -8.28 |
| day/outside/all | w33-wind | 95 | 0.0229 | -0.0871 to 0.1518 | 0.29 |
| day/outside/all | n9-w9 | 95 | 1.4658 | -0.5161 to 4.9585 | 14.06 |
| day/outside/all | n33-w33 | 95 | 0.2912 | -0.1917 to 1.1123 | 3.53 |
| day/outside/all | n65-w65 | 95 | 0.1499 | -0.2535 to 0.7560 | 1.75 |
| day/outside/all | tab-wind | 95 | 0.8853 | -0.2083 to 2.9768 | 10.05 |
| day/outside/all | physics_calibrated-wind | 95 | 0.0614 | -0.1450 to 0.3116 | 0.77 |
| day/outside/all | mlp-wind | 95 | 0.4114 | -0.2779 to 1.6378 | 4.93 |
| day/outside/all | n33-wind | 95 | 0.3140 | -0.2031 to 1.1333 | 3.81 |
| day/outside/lt1500 | north-wind | 90 | -0.0217 | -0.1919 to 0.1333 | -0.26 |
| day/outside/lt1500 | shuffle-wind | 90 | -0.0688 | -0.2879 to 0.1427 | -0.84 |
| day/outside/lt1500 | n33-north | 90 | -0.0115 | -0.2683 to 0.2120 | -0.14 |
| day/outside/lt1500 | w33-wind | 90 | 0.0273 | -0.0809 to 0.1434 | 0.33 |
| day/outside/lt1500 | n9-w9 | 90 | -0.1248 | -0.6473 to 0.2700 | -1.56 |
| day/outside/lt1500 | n33-w33 | 90 | -0.0604 | -0.2549 to 0.1257 | -0.73 |
| day/outside/lt1500 | n65-w65 | 90 | -0.0992 | -0.3124 to 0.0889 | -1.21 |
| day/outside/lt1500 | tab-wind | 90 | -0.0707 | -0.2905 to 0.1339 | -0.86 |
| day/outside/lt1500 | physics_calibrated-wind | 90 | 0.1044 | -0.0994 to 0.3491 | 1.24 |
| day/outside/lt1500 | mlp-wind | 90 | -0.1344 | -0.3629 to 0.0516 | -1.65 |
| day/outside/lt1500 | n33-wind | 90 | -0.0332 | -0.2858 to 0.2344 | -0.40 |
| day/regional/all | north-wind | 37 | 0.0095 | -0.0282 to 0.0423 | 0.20 |
| day/regional/all | shuffle-wind | 37 | 0.0257 | -0.0073 to 0.0641 | 0.55 |
| day/regional/all | n33-north | 37 | -0.0181 | -0.0455 to 0.0048 | -0.39 |
| day/regional/all | w33-wind | 37 | 0.0021 | -0.0345 to 0.0441 | 0.05 |
| day/regional/all | n9-w9 | 37 | 0.0059 | -0.0161 to 0.0289 | 0.13 |
| day/regional/all | n33-w33 | 37 | -0.0107 | -0.0489 to 0.0235 | -0.23 |
| day/regional/all | n65-w65 | 37 | 0.0394 | -0.0159 to 0.1081 | 0.84 |
| day/regional/all | tab-wind | 37 | 0.0288 | -0.0155 to 0.0719 | 0.61 |
| day/regional/all | physics_calibrated-wind | 37 | 0.1185 | -0.0100 to 0.2581 | 2.47 |
| day/regional/all | mlp-wind | 37 | 0.0341 | -0.0174 to 0.0848 | 0.73 |
| day/regional/all | n33-wind | 37 | -0.0086 | -0.0492 to 0.0303 | -0.18 |
| night/outside/all | north-wind | 85 | -0.2735 | -0.9696 to 0.1342 | -2.58 |
| night/outside/all | shuffle-wind | 85 | 1.9031 | -0.1716 to 5.9889 | 14.90 |
| night/outside/all | n33-north | 85 | 1.9428 | -0.0855 to 6.0612 | 15.49 |
| night/outside/all | w33-wind | 85 | 2.2590 | -0.0436 to 6.7205 | 17.20 |
| night/outside/all | n9-w9 | 85 | -0.6926 | -1.5974 to -0.0808 | -5.88 |
| night/outside/all | n33-w33 | 85 | -0.5897 | -1.5828 to -0.0348 | -4.70 |
| night/outside/all | n65-w65 | 85 | -0.2269 | -1.4357 to 0.6688 | -2.15 |
| night/outside/all | tab-wind | 85 | 3.8506 | -0.0744 to 10.8173 | 26.16 |
| night/outside/all | physics_calibrated-wind | 85 | -0.7259 | -2.6658 to 0.4171 | -7.15 |
| night/outside/all | mlp-wind | 85 | 5.5129 | -0.0750 to 14.8356 | 33.65 |
| night/outside/all | n33-wind | 85 | 1.6693 | -0.1011 to 5.1366 | 13.31 |
| night/outside/lt1500 | north-wind | 81 | 0.0227 | -0.1632 to 0.1965 | 0.21 |
| night/outside/lt1500 | shuffle-wind | 81 | 0.1353 | -0.2647 to 0.7042 | 1.26 |
| night/outside/lt1500 | n33-north | 81 | 0.1651 | -0.1257 to 0.6055 | 1.53 |
| night/outside/lt1500 | w33-wind | 81 | 0.3873 | -0.1152 to 1.1251 | 3.52 |
| night/outside/lt1500 | n9-w9 | 81 | -0.6519 | -1.7169 to -0.0342 | -5.66 |
| night/outside/lt1500 | n33-w33 | 81 | -0.1994 | -0.4721 to 0.0209 | -1.85 |
| night/outside/lt1500 | n65-w65 | 81 | 0.2653 | -0.1621 to 0.8641 | 2.45 |
| night/outside/lt1500 | tab-wind | 81 | 1.0604 | -0.1412 to 2.8775 | 9.09 |
| night/outside/lt1500 | physics_calibrated-wind | 81 | 0.0701 | -0.4114 to 0.5776 | 0.66 |
| night/outside/lt1500 | mlp-wind | 81 | 1.8510 | -0.1805 to 5.1645 | 14.86 |
| night/outside/lt1500 | n33-wind | 81 | 0.1878 | -0.1761 to 0.7275 | 1.74 |
| night/regional/all | north-wind | 37 | -0.0242 | -0.0581 to 0.0048 | -0.27 |
| night/regional/all | shuffle-wind | 37 | 0.0071 | -0.0374 to 0.0477 | 0.08 |
| night/regional/all | n33-north | 37 | 0.0521 | 0.0234 to 0.0868 | 0.58 |
| night/regional/all | w33-wind | 37 | 0.0101 | -0.0105 to 0.0321 | 0.11 |
| night/regional/all | n9-w9 | 37 | -0.0445 | -0.1100 to 0.0073 | -0.49 |
| night/regional/all | n33-w33 | 37 | 0.0178 | -0.0150 to 0.0556 | 0.20 |
| night/regional/all | n65-w65 | 37 | -0.0012 | -0.0697 to 0.0500 | -0.01 |
| night/regional/all | tab-wind | 37 | 0.0782 | 0.0232 to 0.1426 | 0.86 |
| night/regional/all | physics_calibrated-wind | 37 | 0.1330 | -0.0642 to 0.3449 | 1.46 |
| night/regional/all | mlp-wind | 37 | 0.0093 | -0.0619 to 0.0761 | 0.10 |
| night/regional/all | n33-wind | 37 | 0.0279 | -0.0085 to 0.0652 | 0.31 |

## Model metrics

AP denotes average precision. Frequency errors are in percentage points over sampled records. Groups overlap. The linked JSON also contains both elevation thresholds and unseen-cell diagnostics.

| Sample | Fog / reports | Sites with fog / sites | Model | AUC | AP | Brier × 1,000 | Site RMSE (pp) | Site-month MAE (pp) | MSE when fog reported | MSE on negative reports |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| day/outside/all | 53/6407 | 15/99 | tab | 0.89227 | 0.05420 | 8.81297 | 3.30372 | 1.55219 | 0.91691 | 0.00124 |
| day/outside/all | 53/6407 | 15/99 | n9 | 0.90342 | 0.06501 | 10.42573 | 4.91524 | 1.72946 | 0.88325 | 0.00315 |
| day/outside/all | 53/6407 | 15/99 | n33 | 0.88247 | 0.05498 | 8.24168 | 2.50528 | 1.42993 | 0.90772 | 0.00074 |
| day/outside/all | 53/6407 | 15/99 | n65 | 0.87610 | 0.05700 | 8.58763 | 2.89741 | 1.39634 | 0.92262 | 0.00096 |
| day/outside/all | 53/6407 | 15/99 | north | 0.88062 | 0.04892 | 8.92426 | 3.42681 | 1.52464 | 0.92673 | 0.00127 |
| day/outside/all | 53/6407 | 15/99 | w9 | 0.89556 | 0.05738 | 8.95995 | 3.40021 | 1.49873 | 0.90760 | 0.00146 |
| day/outside/all | 53/6407 | 15/99 | w33 | 0.82794 | 0.08379 | 7.95053 | 2.08732 | 1.20141 | 0.92784 | 0.00028 |
| day/outside/all | 53/6407 | 15/99 | w65 | 0.86698 | 0.05006 | 8.43776 | 2.48783 | 1.37616 | 0.92559 | 0.00079 |
| day/outside/all | 53/6407 | 15/99 | wind | 0.83677 | 0.08947 | 7.92765 | 2.09131 | 1.19052 | 0.92733 | 0.00026 |
| day/outside/all | 53/6407 | 15/99 | shuffle | 0.88239 | 0.06140 | 8.10864 | 2.29816 | 1.28982 | 0.91649 | 0.00053 |
| day/outside/all | 53/6407 | 15/99 | physics_calibrated | 0.76320 | 0.05803 | 7.98904 | 2.03995 | 1.44226 | 0.93977 | 0.00022 |
| day/outside/all | 53/6407 | 15/99 | mlp | 0.89127 | 0.06094 | 8.33906 | 2.73309 | 1.50078 | 0.90470 | 0.00086 |
| day/outside/lt1500 | 53/6105 | 15/94 | tab | 0.89914 | 0.11335 | 8.20743 | 2.05003 | 1.28990 | 0.91691 | 0.00025 |
| day/outside/lt1500 | 53/6105 | 15/94 | n9 | 0.91097 | 0.16019 | 8.00823 | 1.91256 | 1.22605 | 0.88325 | 0.00034 |
| day/outside/lt1500 | 53/6105 | 15/94 | n33 | 0.88837 | 0.11342 | 8.24500 | 2.10097 | 1.30405 | 0.90772 | 0.00037 |
| day/outside/lt1500 | 53/6105 | 15/94 | n65 | 0.88088 | 0.10684 | 8.21768 | 2.07075 | 1.20632 | 0.92262 | 0.00021 |
| day/outside/lt1500 | 53/6105 | 15/94 | north | 0.88929 | 0.09807 | 8.25646 | 2.16930 | 1.23580 | 0.92673 | 0.00021 |
| day/outside/lt1500 | 53/6105 | 15/94 | w9 | 0.90233 | 0.13781 | 8.13300 | 2.00058 | 1.22613 | 0.90760 | 0.00026 |
| day/outside/lt1500 | 53/6105 | 15/94 | w33 | 0.82844 | 0.10218 | 8.30545 | 2.13562 | 1.22963 | 0.92784 | 0.00025 |
| day/outside/lt1500 | 53/6105 | 15/94 | w65 | 0.86967 | 0.08825 | 8.31686 | 2.06410 | 1.23970 | 0.92559 | 0.00028 |
| day/outside/lt1500 | 53/6105 | 15/94 | wind | 0.83681 | 0.10806 | 8.27816 | 2.12637 | 1.20370 | 0.92733 | 0.00023 |
| day/outside/lt1500 | 53/6105 | 15/94 | shuffle | 0.88594 | 0.11902 | 8.20934 | 2.04305 | 1.20986 | 0.91649 | 0.00026 |
| day/outside/lt1500 | 53/6105 | 15/94 | physics_calibrated | 0.76177 | 0.05831 | 8.38251 | 2.09027 | 1.49242 | 0.93977 | 0.00023 |
| day/outside/lt1500 | 53/6105 | 15/94 | mlp | 0.89635 | 0.12930 | 8.14372 | 2.00095 | 1.32958 | 0.90470 | 0.00029 |
| day/regional/all | 63/12985 | 45/192 | tab | 0.91985 | 0.05692 | 4.70046 | 1.04632 | 0.92950 | 0.91969 | 0.00024 |
| day/regional/all | 63/12985 | 45/192 | n9 | 0.92363 | 0.05794 | 4.68475 | 1.02400 | 0.90120 | 0.91781 | 0.00023 |
| day/regional/all | 63/12985 | 45/192 | n33 | 0.93498 | 0.06830 | 4.66313 | 1.00319 | 0.90667 | 0.91164 | 0.00024 |
| day/regional/all | 63/12985 | 45/192 | n65 | 0.91508 | 0.05237 | 4.72175 | 1.07110 | 0.90755 | 0.91935 | 0.00026 |
| day/regional/all | 63/12985 | 45/192 | north | 0.92672 | 0.06113 | 4.68120 | 1.01559 | 0.91989 | 0.91529 | 0.00024 |
| day/regional/all | 63/12985 | 45/192 | w9 | 0.92665 | 0.06162 | 4.67888 | 1.04685 | 0.90063 | 0.91364 | 0.00025 |
| day/regional/all | 63/12985 | 45/192 | w33 | 0.91972 | 0.06659 | 4.67383 | 1.03678 | 0.93397 | 0.91159 | 0.00025 |
| day/regional/all | 63/12985 | 45/192 | w65 | 0.91425 | 0.07012 | 4.68231 | 1.03095 | 0.91965 | 0.91051 | 0.00027 |
| day/regional/all | 63/12985 | 45/192 | wind | 0.91945 | 0.07302 | 4.67169 | 1.03525 | 0.93206 | 0.90720 | 0.00027 |
| day/regional/all | 63/12985 | 45/192 | shuffle | 0.92478 | 0.06014 | 4.69740 | 1.02046 | 0.90155 | 0.91617 | 0.00025 |
| day/regional/all | 63/12985 | 45/192 | physics_calibrated | 0.75994 | 0.03201 | 4.79023 | 1.12808 | 1.14813 | 0.93664 | 0.00025 |
| day/regional/all | 63/12985 | 45/192 | mlp | 0.92212 | 0.05399 | 4.70582 | 1.03787 | 0.92322 | 0.91896 | 0.00025 |
| night/outside/all | 62/6024 | 20/87 | tab | 0.81520 | 0.04323 | 14.72161 | 5.74463 | 2.72337 | 0.91352 | 0.00537 |
| night/outside/all | 62/6024 | 20/87 | n9 | 0.80551 | 0.04379 | 11.78454 | 3.93324 | 2.37950 | 0.90926 | 0.00245 |
| night/outside/all | 62/6024 | 20/87 | n33 | 0.82896 | 0.04646 | 12.54026 | 4.73838 | 2.48848 | 0.91295 | 0.00318 |
| night/outside/all | 62/6024 | 20/87 | n65 | 0.82388 | 0.04650 | 10.55348 | 3.34814 | 2.22921 | 0.91295 | 0.00117 |
| night/outside/all | 62/6024 | 20/87 | north | 0.81214 | 0.04545 | 10.59746 | 3.41447 | 2.19712 | 0.91938 | 0.00115 |
| night/outside/all | 62/6024 | 20/87 | w9 | 0.72027 | 0.03810 | 12.47709 | 4.01683 | 2.42289 | 0.89430 | 0.00331 |
| night/outside/all | 62/6024 | 20/87 | w33 | 0.81563 | 0.04324 | 13.12999 | 5.03145 | 2.55983 | 0.91147 | 0.00379 |
| night/outside/all | 62/6024 | 20/87 | w65 | 0.82659 | 0.04607 | 10.78042 | 3.50238 | 2.11601 | 0.92377 | 0.00129 |
| night/outside/all | 62/6024 | 20/87 | wind | 0.80932 | 0.04160 | 10.87101 | 3.59949 | 2.19224 | 0.92385 | 0.00138 |
| night/outside/all | 62/6024 | 20/87 | shuffle | 0.82954 | 0.04915 | 12.77410 | 4.95161 | 2.48770 | 0.89606 | 0.00359 |
| night/outside/all | 62/6024 | 20/87 | physics_calibrated | 0.72316 | 0.04217 | 10.14514 | 2.91347 | 2.62402 | 0.91192 | 0.00077 |
| night/outside/all | 62/6024 | 20/87 | mlp | 0.81906 | 0.04277 | 16.38388 | 6.55891 | 2.99847 | 0.89250 | 0.00727 |
| night/outside/lt1500 | 62/5720 | 20/83 | tab | 0.82053 | 0.05772 | 11.66247 | 3.25123 | 2.14908 | 0.91352 | 0.00178 |
| night/outside/lt1500 | 62/5720 | 20/83 | n9 | 0.80904 | 0.05652 | 11.52379 | 3.36898 | 2.16251 | 0.90926 | 0.00169 |
| night/outside/lt1500 | 62/5720 | 20/83 | n33 | 0.83401 | 0.06276 | 10.78991 | 3.08888 | 2.06806 | 0.91295 | 0.00090 |
| night/outside/lt1500 | 62/5720 | 20/83 | n65 | 0.82620 | 0.05605 | 10.82276 | 3.22418 | 2.16009 | 0.91295 | 0.00094 |
| night/outside/lt1500 | 62/5720 | 20/83 | north | 0.81483 | 0.05689 | 10.62478 | 3.11759 | 2.06572 | 0.91938 | 0.00067 |
| night/outside/lt1500 | 62/5720 | 20/83 | w9 | 0.72156 | 0.04633 | 12.17570 | 3.61260 | 2.24510 | 0.89430 | 0.00251 |
| night/outside/lt1500 | 62/5720 | 20/83 | w33 | 0.82055 | 0.05834 | 10.98933 | 3.10710 | 2.08507 | 0.91147 | 0.00112 |
| night/outside/lt1500 | 62/5720 | 20/83 | w65 | 0.83042 | 0.06009 | 10.55746 | 3.00755 | 1.92687 | 0.92377 | 0.00055 |
| night/outside/lt1500 | 62/5720 | 20/83 | wind | 0.81266 | 0.05400 | 10.60207 | 3.06786 | 1.99173 | 0.92385 | 0.00059 |
| night/outside/lt1500 | 62/5720 | 20/83 | shuffle | 0.83464 | 0.07080 | 10.73732 | 3.03423 | 2.02143 | 0.89606 | 0.00104 |
| night/outside/lt1500 | 62/5720 | 20/83 | physics_calibrated | 0.72278 | 0.04269 | 10.67217 | 2.96818 | 2.70235 | 0.91192 | 0.00080 |
| night/outside/lt1500 | 62/5720 | 20/83 | mlp | 0.82561 | 0.05569 | 12.45312 | 3.58988 | 2.33515 | 0.89250 | 0.00281 |
| night/regional/all | 144/14823 | 90/192 | tab | 0.90233 | 0.11515 | 9.07944 | 1.27295 | 1.59375 | 0.89292 | 0.00041 |
| night/regional/all | 144/14823 | 90/192 | n9 | 0.89786 | 0.12695 | 9.04622 | 1.25436 | 1.57476 | 0.89101 | 0.00039 |
| night/regional/all | 144/14823 | 90/192 | n33 | 0.90159 | 0.12385 | 9.02915 | 1.25447 | 1.57530 | 0.88630 | 0.00042 |
| night/regional/all | 144/14823 | 90/192 | n65 | 0.90174 | 0.12511 | 9.01527 | 1.23924 | 1.58381 | 0.88207 | 0.00045 |
| night/regional/all | 144/14823 | 90/192 | north | 0.90394 | 0.13194 | 8.97703 | 1.22960 | 1.58311 | 0.87847 | 0.00045 |
| night/regional/all | 144/14823 | 90/192 | w9 | 0.89850 | 0.11380 | 9.09074 | 1.24555 | 1.59516 | 0.89616 | 0.00039 |
| night/regional/all | 144/14823 | 90/192 | w33 | 0.90079 | 0.12991 | 9.01139 | 1.24961 | 1.59159 | 0.88440 | 0.00042 |
| night/regional/all | 144/14823 | 90/192 | w65 | 0.90317 | 0.12366 | 9.01644 | 1.24649 | 1.57602 | 0.88507 | 0.00042 |
| night/regional/all | 144/14823 | 90/192 | wind | 0.90171 | 0.13579 | 9.00127 | 1.25616 | 1.58865 | 0.88368 | 0.00042 |
| night/regional/all | 144/14823 | 90/192 | shuffle | 0.90162 | 0.13057 | 9.00834 | 1.24297 | 1.57855 | 0.88171 | 0.00045 |
| night/regional/all | 144/14823 | 90/192 | physics_calibrated | 0.76935 | 0.10544 | 9.13432 | 1.39535 | 2.11288 | 0.87686 | 0.00062 |
| night/regional/all | 144/14823 | 90/192 | mlp | 0.90834 | 0.13585 | 9.01055 | 1.27513 | 1.63966 | 0.88139 | 0.00045 |
