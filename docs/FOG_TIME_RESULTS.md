# Kiri | Do weather history and slope winds transfer?

[Design](FOG_TIME_DESIGN.md) · [ERA5 history](https://github.com/zuizui0223/kiri/actions/runs/49670032485) · [Fits](https://github.com/zuizui0223/kiri/actions/runs/49670693110) · [Station decomposition](https://github.com/zuizui0223/kiri/actions/runs/49671756845) · [Metrics](evidence/fog_time.json)

**Retain the base regional CNN for comparison.** Adding both branches lowered Brier by 15.4% at night and 5.4% by day in the 2024 panel, but increased it by 2.7% and 7.0% in the 2023 panel. All four full-panel block intervals for these changes include zero. The dates-only intervals have different signs across panels, so resampling dates alone would miss spatial uncertainty. Year and geography differ together. No new holdout or change to MCI.

* At night in 2024, 57776099999 accounted for 90.5% of the net gain. Its observed sample rate was 19/43. Base mean probability rose from 17.0% to 36.2% with both additions. Of this site's reduction, 62.9% came from the squared mean-error term and 37.1% from the centered term. Site AUC increased from 0.800 to 0.901, also 0.901 with rotated wind. On remaining sites the Brier gain was 0.000166 (block interval −0.000058 to 0.000416). By day the gain reversed after dropping this station.
* In the 2023 night panel, Izaña had no observed fog in 75 reports. Its mean prediction rose from 7.85% to 15.46%, while Kerinci and Baguio means declined. For the 2024 night panel the annual 3-hour RMSE gain of 0.147 pp reversed for the smaller hourly reference. The global sign of a directional effect remains unresolved.
* Use the same-run base for comparisons. At fixed seeds and common minibatches, all 5 arms retrain the regional network. The frozen archives had 39,337 of 71,086 required native cell-time records over 573 lagged UTC times. Missing cell times were filled from the same ERA5 archive without lagged observation labels. Acquisition counts cover input panels before analytical filtering. Regional training/calibration rows were 8548/4538 at night and 7900/3817 by day. Temporal inputs were surface variables only. Signed ascent used the wind at the evaluated time. It was not a trajectory model.

## Station mean and within-station error

With error equal to prediction minus outcome, Brier equals the observation-weighted mean of squared station mean errors plus the observation-weighted mean of squared deviations from each station's mean error. The latter includes variation in probability amplitude as well as timing. Within-station AUC averages sites equally among stations with both classes. Wins, ties and losses compare both with base at those sites.

| Panel | Mixed sites | Wins / ties / losses | Mean error² base | Mean error² both | Centered base | Centered both | Mean AUC base | Mean AUC both |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| night 2024 | 12 | 7 / 2 / 3 | 0.0014031 | 0.0003955 | 0.0097847 | 0.0090659 | 0.8413299 | 0.8522726 |
| night 2023 | 20 | 9 / 4 / 7 | 0.0011976 | 0.0012769 | 0.0106079 | 0.0108496 | 0.7866006 | 0.7881795 |
| day 2024 | 9 | 4 / 2 / 3 | 0.0007910 | 0.0005607 | 0.0060217 | 0.0058831 | 0.7589139 | 0.7622041 |
| day 2023 | 15 | 4 / 4 / 7 | 0.0008708 | 0.0013354 | 0.0073565 | 0.0074691 | 0.8189963 | 0.8116815 |

## Pooled event scores

Brier and its class-conditional means are lower when probabilities are more accurate. Omit drops the four specified sites wherever represented. AP is average precision.

| Test | Fit | Brier | Omit Brier | ROC AUC | AP | No fog Brier | Fog Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| night 2023 | physical | 0.010145 | 0.010168 | 0.723159 | 0.042174 | 0.000767 | 0.911920 |
| night 2023 | base | 0.011805 | 0.010300 | 0.847001 | 0.061833 | 0.003203 | 0.839028 |
| night 2023 | history | 0.011769 | 0.010360 | 0.841212 | 0.061473 | 0.003193 | 0.836485 |
| night 2023 | slope | 0.011734 | 0.010314 | 0.851008 | 0.062123 | 0.003062 | 0.845651 |
| night 2023 | both | 0.012126 | 0.010389 | 0.845024 | 0.060110 | 0.003526 | 0.839197 |
| night 2023 | rotated | 0.011815 | 0.010357 | 0.840714 | 0.060998 | 0.003237 | 0.836705 |
| night 2024 | physical | 0.014007 | 0.007857 | 0.638217 | 0.038472 | 0.000637 | 0.938421 |
| night 2024 | base | 0.011188 | 0.007557 | 0.879485 | 0.387615 | 0.000584 | 0.744333 |
| night 2024 | history | 0.010463 | 0.007442 | 0.881510 | 0.452103 | 0.000685 | 0.686531 |
| night 2024 | slope | 0.010566 | 0.007498 | 0.884027 | 0.443032 | 0.000687 | 0.693634 |
| night 2024 | both | 0.009461 | 0.007391 | 0.887454 | 0.514483 | 0.001150 | 0.584145 |
| night 2024 | rotated | 0.010359 | 0.007455 | 0.881518 | 0.462229 | 0.000746 | 0.675079 |
| day 2023 | physical | 0.007989 | 0.008225 | 0.763198 | 0.058035 | 0.000217 | 0.939774 |
| day 2023 | base | 0.008227 | 0.007847 | 0.890264 | 0.085768 | 0.001015 | 0.872875 |
| day 2023 | history | 0.008365 | 0.007873 | 0.888577 | 0.083529 | 0.001138 | 0.874713 |
| day 2023 | slope | 0.008563 | 0.007826 | 0.888179 | 0.082771 | 0.001366 | 0.871357 |
| day 2023 | both | 0.008804 | 0.007868 | 0.884910 | 0.066757 | 0.001620 | 0.870081 |
| day 2023 | rotated | 0.008396 | 0.007868 | 0.890198 | 0.082214 | 0.001113 | 0.881523 |
| day 2024 | physical | 0.008435 | 0.003558 | 0.771875 | 0.039223 | 0.000174 | 0.958180 |
| day 2024 | base | 0.006813 | 0.003572 | 0.930238 | 0.506448 | 0.000539 | 0.728060 |
| day 2024 | history | 0.006715 | 0.003643 | 0.932224 | 0.474596 | 0.000619 | 0.707539 |
| day 2024 | slope | 0.006374 | 0.003565 | 0.930011 | 0.583642 | 0.000648 | 0.664753 |
| day 2024 | both | 0.006444 | 0.003665 | 0.933868 | 0.561806 | 0.000716 | 0.664895 |
| day 2024 | rotated | 0.006231 | 0.003699 | 0.934210 | 0.564621 | 0.000700 | 0.642123 |

## Paired Brier gains

First model minus second model. Positive favors the second. Entries give point estimate / lower / upper bootstrap percentiles (95%, 2000 draws, conditional on fits). Omit resamples blocks after deletions.

| Test | Contrast | Spatial blocks | UTC days | Omit |
|---|---|---|---|---|
| night 2023 | base_history | 0.000036 / -0.000220 / 0.000389 | 0.000036 / -0.000136 / 0.000209 | -0.000061 / -0.000232 / 0.000112 |
| night 2023 | base_slope | 0.000071 / -0.000283 / 0.000455 | 0.000071 / -0.000170 / 0.000299 | -0.000014 / -0.000110 / 0.000082 |
| night 2023 | base_both | -0.000321 / -0.001392 / 0.000360 | -0.000321 / -0.000651 / -0.000002 | -0.000090 / -0.000322 / 0.000127 |
| night 2023 | history_both | -0.000357 / -0.001395 / 0.000307 | -0.000357 / -0.000616 / -0.000112 | -0.000029 / -0.000174 / 0.000098 |
| night 2023 | rotated_both | -0.000312 / -0.001351 / 0.000325 | -0.000312 / -0.000602 / -0.000052 | -0.000032 / -0.000188 / 0.000102 |
| night 2024 | base_history | 0.000725 / -0.000003 / 0.002146 | 0.000725 / 0.000360 / 0.001117 | 0.000116 / -0.000044 / 0.000294 |
| night 2024 | base_slope | 0.000622 / -0.000005 / 0.001921 | 0.000622 / 0.000263 / 0.001032 | 0.000059 / -0.000025 / 0.000150 |
| night 2024 | base_both | 0.001726 / -0.000012 / 0.005307 | 0.001726 / 0.000635 / 0.002866 | 0.000166 / -0.000058 / 0.000416 |
| night 2024 | history_both | 0.001002 / -0.000074 / 0.003211 | 0.001002 / 0.000194 / 0.001878 | 0.000050 / -0.000113 / 0.000206 |
| night 2024 | rotated_both | 0.000898 / -0.000029 / 0.002826 | 0.000898 / 0.000132 / 0.001724 | 0.000064 / -0.000059 / 0.000196 |
| day 2023 | base_history | -0.000137 / -0.000421 / 0.000026 | -0.000137 / -0.000193 / -0.000087 | -0.000026 / -0.000097 / 0.000027 |
| day 2023 | base_slope | -0.000335 / -0.001150 / 0.000094 | -0.000335 / -0.000452 / -0.000219 | 0.000021 / -0.000046 / 0.000116 |
| day 2023 | base_both | -0.000577 / -0.001816 / 0.000035 | -0.000577 / -0.000721 / -0.000427 | -0.000021 / -0.000095 / 0.000045 |
| day 2023 | history_both | -0.000440 / -0.001409 / 0.000039 | -0.000440 / -0.000550 / -0.000324 | 0.000005 / -0.000046 / 0.000060 |
| day 2023 | rotated_both | -0.000408 / -0.001288 / 0.000042 | -0.000408 / -0.000534 / -0.000287 | 0.000000 / -0.000061 / 0.000068 |
| day 2024 | base_history | 0.000098 / -0.000143 / 0.000493 | 0.000098 / -0.000047 / 0.000254 | -0.000071 / -0.000170 / -0.000010 |
| day 2024 | base_slope | 0.000438 / -0.000093 / 0.001414 | 0.000438 / 0.000155 / 0.000740 | 0.000007 / -0.000109 / 0.000174 |
| day 2024 | base_both | 0.000369 / -0.000154 / 0.001393 | 0.000369 / 0.000090 / 0.000687 | -0.000093 / -0.000178 / -0.000029 |
| day 2024 | history_both | 0.000271 / -0.000093 / 0.000926 | 0.000271 / 0.000047 / 0.000509 | -0.000022 / -0.000113 / 0.000090 |
| day 2024 | rotated_both | -0.000213 / -0.000799 / 0.000155 | -0.000213 / -0.000475 / 0.000068 | 0.000034 / -0.000084 / 0.000204 |

## Annual rate RMSE in percentage points

Each annual reference excludes sampled UTC dates. The main 3-hour interval estimates the RMSE gain versus base, with positive values favoring the candidate. Hourly eligibility changes the set of sites.

| Test | Fit | n 3h | RMSE | Omit RMSE | 3h gain CI | n 1h | RMSE |
|---|---|---:|---:|---:|---|---:|---:|
| night 2023 | physical | 50 | 2.033 | 1.973 | — | 22 | 1.061 |
| night 2023 | base | 50 | 2.457 | 1.430 | ref | 22 | 0.770 |
| night 2023 | history | 50 | 2.445 | 1.468 | -0.138 to 0.090 | 22 | 1.030 |
| night 2023 | slope | 50 | 2.465 | 1.364 | -0.521 to 0.407 | 22 | 0.780 |
| night 2023 | both | 50 | 2.959 | 1.420 | -1.673 to 0.371 | 22 | 0.992 |
| night 2023 | rotated | 50 | 2.406 | 1.434 | -0.086 to 0.139 | 22 | 1.008 |
| night 2024 | physical | 36 | 1.874 | 1.874 | — | 24 | 1.260 |
| night 2024 | base | 36 | 1.820 | 1.820 | ref | 24 | 0.848 |
| night 2024 | history | 36 | 1.742 | 1.742 | -0.086 to 0.208 | 24 | 0.907 |
| night 2024 | slope | 36 | 1.765 | 1.765 | 0.010 to 0.109 | 24 | 0.814 |
| night 2024 | both | 36 | 1.673 | 1.673 | -0.048 to 0.357 | 24 | 0.863 |
| night 2024 | rotated | 36 | 1.774 | 1.774 | -0.107 to 0.179 | 24 | 0.919 |
| day 2023 | physical | 58 | 1.432 | 1.369 | — | 25 | 0.538 |
| day 2023 | base | 58 | 2.614 | 1.027 | ref | 25 | 0.696 |
| day 2023 | history | 58 | 2.825 | 1.077 | -0.368 to -0.004 | 25 | 0.744 |
| day 2023 | slope | 58 | 3.254 | 1.059 | -1.158 to -0.000 | 25 | 0.705 |
| day 2023 | both | 58 | 3.596 | 1.009 | -1.797 to 0.081 | 25 | 0.759 |
| day 2023 | rotated | 58 | 2.916 | 1.207 | -0.497 to 0.007 | 25 | 0.675 |
| day 2024 | physical | 43 | 1.788 | 1.788 | — | 27 | 0.900 |
| day 2024 | base | 43 | 1.554 | 1.554 | ref | 27 | 0.942 |
| day 2024 | history | 43 | 1.563 | 1.563 | -0.042 to 0.007 | 27 | 0.964 |
| day 2024 | slope | 43 | 1.472 | 1.472 | -0.139 to 0.251 | 27 | 0.935 |
| day 2024 | both | 43 | 1.512 | 1.512 | -0.162 to 0.185 | 27 | 0.958 |
| day 2024 | rotated | 43 | 1.657 | 1.657 | -0.212 to -0.007 | 27 | 0.958 |

## Diagnostic stations

Means of predicted probabilities on the sampled reports.

| Test | Station | Rows | Events | Physical | Base | History | Slope | Both | Rotated |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| night 2023 | 60010099999 | 75 | 0 | 0.009345 | 0.078503 | 0.077190 | 0.106047 | 0.154577 | 0.074366 |
| night 2023 | 96207099999 | 104 | 0 | 0.043550 | 0.119219 | 0.116612 | 0.101066 | 0.101003 | 0.116380 |
| night 2023 | 98328099999 | 71 | 2 | 0.043631 | 0.145586 | 0.114520 | 0.133510 | 0.128289 | 0.130337 |
| night 2024 | 57776099999 | 43 | 19 | 0.011637 | 0.170419 | 0.216848 | 0.230336 | 0.362379 | 0.227716 |
| day 2023 | 60010099999 | 73 | 0 | 0.004562 | 0.216194 | 0.232199 | 0.267545 | 0.295956 | 0.235591 |
| day 2023 | 96207099999 | 81 | 0 | 0.024388 | 0.012489 | 0.010352 | 0.009411 | 0.011361 | 0.009285 |
| day 2023 | 98328099999 | 50 | 0 | 0.027830 | 0.031171 | 0.023838 | 0.020199 | 0.025372 | 0.017974 |
| day 2024 | 57776099999 | 42 | 17 | 0.009483 | 0.170040 | 0.187168 | 0.211188 | 0.217429 | 0.236396 |
