# Kiri | Annual supervision on matched stations

[Design](FOG_ANNUAL_DESIGN.md) · [Annual acquisition](https://github.com/zuizui0223/kiri/actions/runs/49483210292) · [Feature freeze](https://github.com/zuizui0223/kiri/actions/runs/49483264357) · [Matched training](https://github.com/zuizui0223/kiri/actions/runs/49483420694) · [Cadence audit](https://github.com/zuizui0223/kiri/actions/runs/49483614502) · [Numeric results](evidence/fog_annual.json)

## Decision

Keep the existing stack as comparator. Changing supervision reduced extra-night RMSE by 1.192 percentage points relative to the matched short-label neural correction, but the interval against the uncorrected stack included zero. Outside night remained substantially worse than the stack. Do not promote the correction to the global product.

## Measurement

NOAA Global Hourly ISD, routine reports, existing visibility/weather-code decoder. Exclude all UTC dates represented in each corresponding surface file. Use UTC hours divisible by three, solar elevation ≤−5° or ≥10°, at least 70% known and at least ten months with half known. Hourly is a separate sensitivity. These are conditional report frequencies in one year, not continuous cloud immersion or climate normals. The regional 2024 CNN and stack use their original dates. Weather summaries and CNN probabilities remain sampled. Only the correction target changes within a cadence. The source short reference is calibration data also used by the stack. The test references exclude sampled dates. No mismatches among replayed station labels. Previous panel inspections and reporting selection limit generalization.

Night source: 329 sites, 4310 short reports versus 398147 off-date slots. Positive sites 62 versus 307. Day source: 338 sites, 3699 versus 376142, positive sites 26 versus 295. Positive-site changes reflect observation opportunity as well as the schedule.

## Selection and leverage

In outside 2023 night, holding three-hour training and scoring fixed, annual neural RMSE was 0.702 points for 22 stations also eligible hourly and 7.860 points for the other 28. For the 22 common sites substituting the hourly reference gives 0.691 points. Hourly-only comparisons are composition-sensitive. Station 98433099999 accounts for 63.1% of annual neural outside night SSE, and 60010099999 accounts for 95.8% by day. Both are diagnostics, not exclusions.

Station 57776099999 had 239/680 night and 247/782 day fog reports among known off-date three-hour slots. Only 52.1% and 66.8% of expected slots were known, so neither estimate entered the main comparison. Station 98328099999 also failed both. Station 96207099999 passed with zero fog reports. Omit excludes the eligible member of the previously flagged trio.

Regional is 2020, outside is 2023, extra is external 2024. In JSON coverage arrays are candidate, retrieved, mismatched and eligible counts. Metrics are RMSE, MAE, bias in probability units. Gains are lower and upper limits. Cadence audit RMSE arrays are stack, short neural and annual neural. Worst lists station, reference, prediction and share of squared error.

## Equal-site RMSE in percentage points

Intervals refer to paired RMSE gain over annual neural, with positive favoring annual neural. Two thousand resamples of two-degree blocks conditional on fitted models. Short observed is the sampled label rate, not a predictive model.

| Regime | UTC step h | Panel | Sites | Known slots | Short observed | Physical | Stack | Short neural | Annual neural | Short minus annual 95% | Stack minus annual 95% |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| night | 3 | extra | 36 | 38713 | 0.9704 | 1.8742 | 1.8185 | 2.8820 | 1.6901 | 0.1142 to 2.7892 | -0.0300 to 0.4119 |
| night | 3 | outside | 50 | 52945 | 1.5054 | 2.0332 | 2.5094 | 6.8684 | 5.9002 | -1.4015 to 2.5503 | -6.9669 to 0.2599 |
| night | 3 | outside_omit | 49 | 51738 | 1.5207 | 1.9574 | 1.8628 | 6.8629 | 5.6585 | -1.0759 to 2.6244 | -7.1904 to 0.3691 |
| night | 3 | regional | 183 | 209069 | 1.2165 | 0.9771 | 0.9210 | 1.1840 | 1.1613 | -0.3940 to 0.4041 | -0.6039 to 0.0368 |
| night | 1 | extra | 24 | 77402 | 1.0120 | 1.2603 | 0.8429 | 2.6975 | 0.8473 | -0.3032 to 3.8587 | -0.0925 to 0.0757 |
| night | 1 | outside | 22 | 70683 | 0.5154 | 1.0612 | 0.7692 | 2.3482 | 0.6701 | 0.0777 to 3.2091 | -0.1977 to 0.4123 |
| night | 1 | regional | 183 | 627471 | 1.1856 | 0.9195 | 0.8688 | 1.0929 | 1.1114 | -0.4309 to 0.3361 | -0.6227 to 0.0312 |
| day | 3 | extra | 43 | 42190 | 1.1295 | 1.7884 | 1.5600 | 1.7317 | 1.6739 | -0.0627 to 0.4125 | -0.3421 to 0.2571 |
| day | 3 | outside | 58 | 57242 | 1.4568 | 1.4318 | 2.5909 | 5.2631 | 5.6191 | -0.7765 to 0.8586 | -5.4079 to 0.1634 |
| day | 3 | outside_omit | 57 | 56153 | 1.4695 | 1.4077 | 2.6086 | 5.2754 | 5.6649 | -0.7952 to 0.7334 | -5.4509 to 0.1691 |
| day | 3 | regional | 185 | 196512 | 1.0010 | 0.5693 | 0.4292 | 0.6374 | 0.3829 | -0.0229 to 0.6302 | 0.0129 to 0.0852 |
| day | 1 | extra | 27 | 81316 | 0.6020 | 0.9000 | 0.9458 | 0.9111 | 0.8861 | -0.0325 to 0.1147 | 0.0174 to 0.1556 |
| day | 1 | outside | 25 | 73995 | 0.8255 | 0.5379 | 0.6923 | 0.8682 | 0.4471 | -0.2525 to 0.9200 | -0.2026 to 0.5802 |
| day | 1 | regional | 185 | 585339 | 1.0014 | 0.5248 | 0.3976 | 0.6179 | 0.3544 | -0.0261 to 0.6528 | 0.0101 to 0.0797 |