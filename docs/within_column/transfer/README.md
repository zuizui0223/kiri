# Transfer of cloud and weather contrasts across Romanian station pairs

Among discordant reports, the ERA5 additive model improved AUC over cloud difference in 7/8 pair-years. The interaction gave no mean gain. The relative ranking of weather inputs changed across years.

| ERA5 model | 2021–23 AUC | 2024 AUC | 2024 balanced accuracy |
|---|---:|---:|---:|
| Cloud contrast | .708 | .727 | .633 |
| Add temperature gradient | .829 | .746 | .665 |
| Add upper wind to cloud only | .740 | .818 | .752 |
| Cloud, gradient and upper wind | .843 | .794 | .692 |
| All three plus interaction | .842 | .788 | .690 |

In 2024, adding wind to cloud improved AUC by .113 at Cuntu–Tarcu (paired date bootstrap .009 to .218) and .069 at Predeal–Varfu Omu (−.008 to .183). Of 288 test reports, only 26 and 9 involved lower-only fog, over 20 and 8 dates respectively. The best 2024 model was identified after comparison. Cuntu 2022 lost .054 with the additive model. Small samples including three lower-only hours at Predeal 2023 limit inference.

For the same 288 observations, adding observed station temperature gradient to ERA5 cloud reached .877, with .857 from station gradient alone. ERA5 gradient correlated .412 and .650 with observations at the two pairs. Upper wind correlations were .764 and .764 on available reports. The station diagnostic cannot be substituted into a global model. Further geographic replication is needed before product use.

In the output tables, era uses all ERA5 rows and tempObs requires station temperatures only. obs also requires station wind (243 test rows in 2024). Gradient and wind model labels each include cloud. temp_only omits cloud. agreement.csv uses g for signed temperature gradient in K/km and w for upper speed in m/s.

## Evaluation

[Design](design.md) froze the model comparisons before extracting ERA5 weather. This reuses two selected pairs and previously inspected labels. Each fit excludes the target pair and target year, always training within 2021–23. For example, Cuntu–Tarcu 2024 uses only Predeal–Varfu Omu 2021–23. Earlier folds can use later years through 2023. Results are conditional on exactly one station reporting fog. They do not assess absolute fog frequency, causal effects, or map resolution.

Features are upper minus lower hourly cloud fraction, upper minus lower temperature divided by station separation in km vertically, upper wind speed in m/s, and the product of cloud and temperature gradients (cloud difference times temperature change per km). ERA5 uses model levels 85–137 and linear interpolation at station elevation + 2 m, with wind components interpolated before computing speed. Station measurements are simultaneous and serve as a diagnostic. Logistic regression uses training-only standardization, class balancing and L2 penalty C=1. Temperature alone is an exploratory comparator. Balanced accuracy uses a zero logit threshold. Means equally weight pair-years. The 2021–23 direction-stratified samples differ in design from the 2024 hash sample. No fitted intercept is suitable for operational calibration here.

C denotes Cuntu–Tarcu and P denotes Predeal–Varfu Omu. In scores.csv, raw_auc is the signed cloud difference's AUC. In sensitivity.csv, gains use the fitted cloud comparator. Paired UTC date resampling (3,000 draws, fixed fits, omit one-class draws) does not capture training or site selection uncertainty. Codes sensitivity requires available weather codes at both sites. The commonObs and commonEra panels require complete station and ERA5 inputs for both training and scoring.

## Reproduction

Use the [parent 2024](../README.md) and [repeat 2021–23](../repeat/README.md) artifacts in their respective folders. Extract [station 2024](https://github.com/zuizui0223/kiri/actions/runs/49987709090) under obs24 and [ERA5](https://github.com/zuizui0223/kiri/actions/runs/49987600357) here. Check each directory's inputs.sha256 and run `python evaluate.py` here (NumPy, pandas, scikit-learn 1.8.0). The station join requires identical timestamps, pair and report direction. Inputs are NOAA ISD and modified Copernicus ERA5 via ARCO. No production or publication changes.
