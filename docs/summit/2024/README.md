# 2023 to 2024 fog transfer

[Design](design.md) and [2024 acquisition](https://github.com/zuizui0223/kiri/actions/runs/49837538192) at 0d64cf79. See [2023 analysis](../README.md) for label definitions and methods.
## Findings

The 48 candidates yielded 8,100 classified observations including 169 fog. The five original stations retained 1,246 observations with 148 fog. Equal-station averages below are for this primary panel.

| Predictors | AUC | Log loss | Brier |
|---|---:|---:|---:|
| Solar, season and profile maximum | .7422 | .3618 | .1076 |
| Add station-height fraction | .7967 | .3456 | .1029 |
| Add maxima above and below | .8066 | .3458 | .1046 |
| Add inversion indicator | .8067 | .3425 | .1036 |

Adding station-height fraction improved all three metrics at four sites. AUC fell by .0165 at Mullan Pass. Day AUC rose from .7565 to .8185 and night AUC from .7869 to .8119. Additional inversion information barely changed overall discrimination.

Secondary analyses:

* Matched on station, month and UTC hour as in 2023, 148 fog reports had controls. Contact (fraction ≥.25) was more common at all five stations, averaging 42.4% vs 10.0%. Cloud only below averaged 11.6% vs 10.0%. Inversions ≥1 K occurred in 7.1% vs 13.4%. See matched.csv.
* Refitting with a vertical shift on common rows gave AUC .7940 at −300 m, .7967 at station and .7791 at +300 m. The lower level had better log loss (.3403 vs .3456) and Brier (.1005 vs .1029). The data support a useful altitude band. They do not resolve the optimal height. See offsets.csv.
* Nearby columns yielded 1,785 observations across six sites. Only three had both classes (865 reports, fog counts 5, 1, 1). AUC .6870 to .7123 is too sparsely supported for adopting a fallback.

Use [recovery run](https://github.com/zuizui0223/kiri/actions/runs/49838460578) for shard 4 and the linked initial run for the other 12 inputs. Both use the same extraction script.


## Methods and reproduction

Use NOAA ISD classified reports and modified Copernicus ERA5 ARCO model levels 85–137 on the same monthly calendar as 2023. All four logistic models, regularization and predictor scaling carry over. At each original site, use only the other four sites in 2023 for fitting. Evaluate in 2024 on contemporaneous weather with a supported 300 m interval below station. The comparison tests year and station transfer conditional on the five previously studied locations. It does not establish independent geographic replication, long-term frequency accuracy or 90 m spatial skill.

For stations without usable direct 2023 reports, use all five training sites. Choose the closest eligible adjacent grid center within 40 km using great-circle distance and the median bottom and top of the 384 sampled profiles. Require bracketing again each time. No substitution of neighboring values into the original panel. coverage.csv uses blank neighbor counts when no grid was selected. scores.csv retains single-class sites with undefined AUC. means.csv weights sites equally and requires both classes within each phase. Day and night subsets exclude twilight. Probabilities are evaluated as fitted.

For reproduction, follow the parent folder instructions to extract 2023 inputs there. Extract the 13 new artifacts here, check each year's inputs.sha256 from its own directory, then run `python evaluate.py` here with the parent package versions. Original archive hashes may differ after reacquisition. No MCI production changes.
