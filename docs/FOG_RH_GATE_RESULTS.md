# Kiri station fog pilot | Humidity and terrain

Keep the humidity gate experimental. In the primary outside-region night test it increased Brier loss by 5.58% relative to the otherwise identical fixed network. AUC fell from 0.7861 to 0.7743 and station-frequency RMSE rose from 3.98 to 4.39 percentage points. A small reduction in positive-case squared error (0.8792 to 0.8766) was outweighed by larger negative-case error (0.00305 to 0.00376). The spatial interval includes zero when restricted to elevations below 1,500 m. Night gate slopes by seed were −0.226, −0.014 and −0.373.

[Design](FOG_RH_GATE_DESIGN.md) · [Main run](https://github.com/zuizui0223/kiri/actions/runs/49457949674) · [Additional night diagnostic](https://github.com/zuizui0223/kiri/actions/runs/49458240740) · [Unscaled results](evidence/fog_rh_gate.json)

## Interpretation

In regional nights the previously positive high-minus-low contrast shrank to near zero with weather-risk overlap weighting. Similar predicted risk did not ensure similar observed prevalence. Only 21 lower-RH fog reports remained regionally and 11 outside, both below the planned minimum of 30. Outside, the large contrast is sensitive to elevation restrictions and choice of score. This does not establish a humidity-specific terrain mechanism. The archived terrain comparison and the new gate experiment have distinct controls. All new networks include RH. These station tests use previously examined panels, with regional 2020 and outside 2023 differing in both geography and year. They do not validate a global cloud immersion product.

## Post hoc night diagnostic

After matching, mix the two class-specific mean gains at the average of the two weighted fog rates. This uses test labels for description only. It does not jointly balance risk within each class. The outside contrast comes mostly from nonfog records by weighted contribution. The all-elevation spatial lower bound is just above zero and the result is sensitive to high stations.

| Panel | Common fog rate | High minus low gain | Spatial 95% interval | UTC day 95% interval |
|---|---:|---:|---|---|
| outside/all | 2.182% | 0.0184348 | 0.0000133 to 0.0475789 | 0.0123151 to 0.0249911 |
| outside/lt1500 | 2.451% | 0.0048738 | -0.0002785 to 0.0123933 | 0.0012682 to 0.0098323 |
| regional/all | 1.329% | -0.0000694 | -0.0002411 to 0.0000787 | -0.0003208 to 0.0000958 |
| regional/lt1500 | 1.285% | -0.0000685 | -0.0002373 to 0.0000846 | -0.0003323 to 0.0001049 |

Above values are unscaled. In JSON, standardized point vectors contain nonfog contrast, fog contrast, standardized contrast, common rate and reconstructed original contrast. Bootstrap arrays correspond to the first three entries. Each interval stores finite draws, lower and upper limits.

## Matched terrain comparison

Rates, differences and interval limits below are multiplied by 1,000. Gain is archived tabular loss minus north-up CNN loss, difference is high minus low gain. High means RH ≥90%. Counts precede weighting within overlapping bins. Mass is per group. ESS is effective sample size. Risk uses weather only, tab includes height features. Suffixes give log-odds bin width. Intervals are separate 95% percentile intervals from 2,000 paired spatial or UTC date resamples conditional on fitted models.

| Sample | Matching | Mass | High events / n (ESS) | Low events / n (ESS) | Supported | High risk / observed | Low risk / observed | Difference | Block interval | Day interval |
|---|---|---:|---|---|---|---|---|---:|---|---|
| night/outside/all | risk0.1 | 787 | 45/1126 (988) | 11/2140 (1014) | no | 36.7704 / 36.9300 | 36.7962 / 6.7134 | 17.8597 | -0.2447 to 46.4800 | 11.7111 to 24.3278 |
| night/outside/all | risk0.05 | 769 | 40/1096 (960) | 11/1823 (987) | no | 36.8304 / 36.0986 | 36.8312 / 5.9431 | 18.1293 | -0.2516 to 46.3901 | 12.0813 to 24.6669 |
| night/outside/all | risk0.2 | 794 | 45/1126 (998) | 13/2530 (1014) | no | 36.5761 / 36.8993 | 36.6641 / 6.6199 | 17.7995 | -0.2153 to 47.2288 | 11.9850 to 23.9687 |
| night/outside/all | tab0.1 | 802 | 44/1087 (922) | 16/4096 (1616) | no | 24.9577 / 31.7258 | 24.9352 / 8.9076 | 0.2225 | -0.6909 to 0.9053 | -0.7648 to 1.0145 |
| night/outside/lt1500 | risk0.1 | 737 | 45/984 (896) | 11/2051 (959) | no | 36.8238 / 41.7849 | 36.8656 / 7.2306 | 4.4906 | -0.7012 to 11.8293 | 0.9830 to 9.2860 |
| night/outside/lt1500 | risk0.05 | 715 | 40/961 (864) | 10/1713 (932) | no | 36.0804 / 40.7707 | 36.0925 / 6.4548 | 4.4028 | -0.7488 to 12.0656 | 0.9021 to 9.3171 |
| night/outside/lt1500 | risk0.2 | 746 | 45/984 (906) | 13/2423 (961) | no | 36.5168 / 41.7120 | 36.6883 / 7.0844 | 4.3427 | -0.6970 to 11.7339 | 0.8081 to 8.9842 |
| night/outside/lt1500 | tab0.1 | 687 | 44/964 (802) | 15/3350 (1278) | no | 19.7827 / 36.6313 | 19.7932 / 9.0133 | -0.3533 | -0.8465 to 0.1681 | -0.7524 to 0.0816 |
| night/regional/all | risk0.1 | 1133 | 87/2216 (1506) | 21/3579 (1460) | no | 17.6817 / 17.3960 | 17.6583 / 9.1877 | -0.0205 | -0.1611 to 0.1086 | -0.1894 to 0.1054 |
| night/regional/all | risk0.05 | 1131 | 77/2133 (1480) | 21/2860 (1444) | no | 17.6697 / 16.9426 | 17.6791 / 9.2958 | -0.0375 | -0.1793 to 0.0950 | -0.2102 to 0.1305 |
| night/regional/all | risk0.2 | 1163 | 95/2269 (1506) | 21/4144 (1455) | no | 17.6292 / 17.2471 | 17.4973 / 9.0464 | -0.0237 | -0.1713 to 0.1086 | -0.1685 to 0.0995 |
| night/regional/all | tab0.1 | 1493 | 111/2309 (1814) | 23/6612 (2247) | no | 21.6936 / 30.2171 | 21.7037 / 10.5798 | 0.1368 | -0.0016 to 0.3396 | -0.0563 to 0.3181 |
| night/regional/lt1500 | risk0.1 | 1129 | 86/2211 (1502) | 20/3570 (1454) | no | 17.7123 / 17.0249 | 17.6880 / 8.6764 | -0.0200 | -0.1534 to 0.1141 | -0.1895 to 0.1066 |
| night/regional/lt1500 | risk0.05 | 1127 | 76/2128 (1475) | 20/2852 (1438) | no | 17.7001 / 16.5267 | 17.7091 / 8.8009 | -0.0376 | -0.1902 to 0.0958 | -0.2115 to 0.1305 |
| night/regional/lt1500 | risk0.2 | 1159 | 94/2263 (1502) | 20/4133 (1449) | no | 17.6592 / 16.9128 | 17.5255 / 8.6405 | -0.0239 | -0.1716 to 0.1163 | -0.1678 to 0.1017 |
| night/regional/lt1500 | tab0.1 | 1483 | 110/2303 (1806) | 22/6596 (2235) | no | 21.7155 / 29.6530 | 21.7256 / 9.9569 | 0.1360 | -0.0015 to 0.3398 | -0.0591 to 0.3183 |
| day/outside/all | risk0.1 | 364 | 28/509 (442) | 23/2179 (497) | no | 34.4213 / 52.4226 | 34.3051 / 17.7063 | -0.9781 | -3.0143 to 0.8906 | -2.4218 to 0.3015 |
| day/outside/all | risk0.05 | 352 | 25/491 (419) | 20/1646 (500) | no | 33.4515 / 53.8271 | 33.4265 / 17.5395 | -1.2954 | -3.4538 to 0.6540 | -2.8342 to 0.0769 |
| day/outside/all | risk0.2 | 365 | 28/512 (449) | 23/2364 (502) | no | 34.7582 / 52.4200 | 34.5385 / 17.6356 | -0.9555 | -3.0050 to 1.0316 | -2.4193 to 0.3214 |
| day/outside/all | tab0.1 | 489 | 28/512 (499) | 25/4125 (1146) | no | 26.3064 / 48.8006 | 26.2605 / 21.1960 | -0.9709 | -2.4442 to 0.5532 | -1.9259 to 0.0370 |
| day/outside/lt1500 | risk0.1 | 352 | 28/490 (431) | 23/2118 (483) | no | 34.2259 / 52.9748 | 34.1296 / 18.6432 | -1.0951 | -3.1710 to 0.6839 | -2.5577 to 0.1782 |
| day/outside/lt1500 | risk0.05 | 342 | 25/474 (409) | 20/1595 (484) | no | 33.2738 / 54.6321 | 33.2531 / 18.5200 | -1.4978 | -3.6321 to 0.5050 | -2.9079 to -0.0751 |
| day/outside/lt1500 | risk0.2 | 353 | 28/493 (440) | 23/2298 (489) | no | 34.5405 / 53.4331 | 34.3691 / 18.5412 | -1.0679 | -3.2178 to 0.8396 | -2.5209 to 0.2193 |
| day/outside/lt1500 | tab0.1 | 462 | 24/479 (471) | 24/3514 (1030) | no | 25.1989 / 46.1692 | 25.1205 / 23.2623 | -0.8615 | -2.2436 to 0.3512 | -1.8155 to -0.0166 |
| day/regional/all | risk0.1 | 533 | 35/904 (679) | 18/2131 (807) | no | 27.3031 / 21.2694 | 27.2451 / 17.2480 | -0.4456 | -0.6473 to -0.2416 | -0.8098 to -0.0818 |
| day/regional/all | risk0.05 | 530 | 35/901 (670) | 18/1935 (802) | no | 27.2994 / 20.9759 | 27.2558 / 17.1227 | -0.4563 | -0.7246 to -0.2133 | -0.8184 to -0.0949 |
| day/regional/all | risk0.2 | 533 | 36/919 (688) | 19/2367 (819) | no | 27.4531 / 21.1397 | 27.1304 / 17.5764 | -0.4627 | -0.7055 to -0.2325 | -0.8242 to -0.1067 |
| day/regional/all | tab0.1 | 913 | 40/949 (931) | 21/5391 (1750) | no | 28.2295 / 39.8432 | 28.2400 / 11.0211 | -0.3438 | -0.6008 to -0.0771 | -0.7188 to 0.0469 |
| day/regional/lt1500 | risk0.1 | 531 | 35/902 (677) | 18/2131 (801) | no | 27.3699 / 21.3495 | 27.3116 / 17.2984 | -0.4470 | -0.6479 to -0.2443 | -0.8100 to -0.0819 |
| day/regional/lt1500 | risk0.05 | 528 | 35/899 (668) | 18/1935 (797) | no | 27.3666 / 21.0554 | 27.3230 / 17.1876 | -0.4578 | -0.7191 to -0.2168 | -0.8222 to -0.0949 |
| day/regional/lt1500 | risk0.2 | 531 | 36/917 (686) | 19/2367 (813) | no | 27.5205 / 21.2193 | 27.1959 / 17.6270 | -0.4640 | -0.6995 to -0.2397 | -0.8287 to -0.1067 |
| day/regional/lt1500 | tab0.1 | 911 | 40/947 (929) | 21/5375 (1749) | no | 28.2546 / 39.9306 | 28.2634 / 11.0723 | -0.3446 | -0.6134 to -0.0835 | -0.7235 to 0.0481 |

## Gate comparison

Brier × 1,000. Positive gain favors adaptive over fixed. Humid is RH ≥90%.

| Sample | Subset | Events / n | Fixed | Constant | Adaptive | Physics | Gain | Block interval | Day interval |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| night/outside/all | overall | 62/6024 | 12.0665 | 11.7169 | 12.7404 | 10.1451 | -0.6739 | -1.6828 to -0.0125 | -0.8574 to -0.4983 |
| night/outside/all | humid | 46/1140 | 45.8214 | 45.6115 | 48.4232 | 38.5371 | -2.6018 | -6.8791 to 0.2751 | -3.5408 to -1.7049 |
| night/outside/lt1500 | overall | 62/5720 | 11.9898 | 11.6081 | 12.3239 | 10.6722 | -0.3342 | -0.8597 to 0.0471 | -0.4738 to -0.2068 |
| night/outside/lt1500 | humid | 46/994 | 48.7633 | 48.4621 | 49.7602 | 44.1486 | -0.9969 | -3.3393 to 0.4159 | -1.6997 to -0.3494 |
| night/regional/all | overall | 144/14823 | 8.9214 | 8.8990 | 8.9038 | 9.1343 | 0.0176 | -0.0093 to 0.0440 | -0.0131 to 0.0457 |
| night/regional/all | humid | 117/2338 | 45.1346 | 44.9727 | 45.0405 | 45.6666 | 0.0941 | -0.0671 to 0.2202 | -0.1017 to 0.2474 |
| night/regional/lt1500 | overall | 141/14701 | 8.8052 | 8.7816 | 8.7878 | 9.0252 | 0.0174 | -0.0091 to 0.0458 | -0.0135 to 0.0457 |
| night/regional/lt1500 | humid | 116/2332 | 44.8411 | 44.6776 | 44.7476 | 45.4372 | 0.0935 | -0.0682 to 0.2200 | -0.1036 to 0.2471 |
| day/outside/all | overall | 53/6407 | 8.0995 | 8.2439 | 7.8610 | 7.9890 | 0.2385 | -0.0362 to 0.7883 | 0.1650 to 0.3125 |
| day/outside/all | humid | 28/512 | 49.8072 | 50.1487 | 49.9051 | 51.7310 | -0.0979 | -0.5826 to 0.3472 | -0.5666 to 0.2642 |
| day/outside/lt1500 | overall | 53/6105 | 8.1812 | 8.2012 | 8.1849 | 8.3825 | -0.0037 | -0.0539 to 0.0426 | -0.0468 to 0.0342 |
| day/outside/lt1500 | humid | 28/493 | 51.7264 | 52.0811 | 51.8284 | 53.7231 | -0.1020 | -0.6160 to 0.3455 | -0.5852 to 0.2746 |
| day/regional/all | overall | 63/12985 | 4.6910 | 4.6947 | 4.7133 | 4.7902 | -0.0223 | -0.0501 to -0.0002 | -0.0490 to -0.0011 |
| day/regional/all | humid | 42/961 | 41.6636 | 41.7453 | 41.9085 | 42.5717 | -0.2449 | -0.5935 to -0.0139 | -0.5579 to -0.0067 |
| day/regional/lt1500 | overall | 63/12888 | 4.7262 | 4.7298 | 4.7486 | 4.8261 | -0.0224 | -0.0507 to -0.0007 | -0.0493 to -0.0011 |
| day/regional/lt1500 | humid | 42/959 | 41.7489 | 41.8305 | 41.9935 | 42.6605 | -0.2447 | -0.5938 to -0.0136 | -0.5586 to -0.0066 |
