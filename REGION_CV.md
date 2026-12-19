# Landsat thermal correction across four non-Alpine mountain regions

**Decision** Retain frozen MCI. Site reliability improved mean ranks relative to the original thermal correction but increased centered RMSE. It failed the joint [decision rule](REGION_CV_PLAN.md).

We held out each region in turn, tuning only on centered RMSE in the other three regions. These regions were examined previously, so this is exploratory. The main target is 2023–24 morning station fog frequency. Daytime MCI is an uncalibrated index from a different period. Thermal brightness over clouds is a proxy for cloud-top temperature. Ground contact is inferred with ERA5. The scores describe within-region contrasts and do not measure absolute calibration.

|Model|Mean centered RMSE (pp)|Mean Spearman|Concordant station pairs|
|---|---:|---:|---:|
|MCI|7.105|0.413|52/81|
|Original thermal|7.021|0.405|51/81|
|Common multiplier|7.165|0.337|49/81|
|Site reliability|7.067|0.438|53/81|

Each region has equal weight in the means. Pair counts are pooled. Only the Balkans gained rank correlation over MCI under site reliability.

|Region|Stations|MCI RMSE / rho|Original thermal|Site reliability|
|---|---:|---:|---:|---:|
|Balkans|5|5.222 / .600|4.851 / .900|5.011 / .700|
|Carpathians|8|8.862 / .286|9.275 / −.119|9.077 / .286|
|Harz group|6|3.196 / .314|3.173 / .314|3.193 / .314|
|Sudetes|8|11.140 / .452|10.782 / .524|10.987 / .452|

Excluding 2023–24 imagery while retaining the same target yielded 7.129 / .383 for reliability and 7.045 / .446 for original thermal. The latter matched MCI on pairs (52/81). In annual tests excluding each target year's imagery, reliability beat MCI on both outcomes in 2020 and 2023 only, and never beat original thermal on RMSE. Years reuse stations and overlapping imagery.

[Initial Actions run](https://github.com/zuizui0223/kiri/actions/runs/50480195050) and [verified replay](https://github.com/zuizui0223/kiri/actions/runs/50480305058). Run [region_cv.py](region_cv.py) from the repository root with numpy, pandas and scipy. Replay uses [aggregated inputs](results/cv_inputs.csv) and checks [summary](results/cv_summary.csv), [folds](results/cv_folds.csv) and [main predictions](results/cv_predictions.csv). It does not reprocess raw imagery.
