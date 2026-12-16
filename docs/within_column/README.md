# Which station reports fog within one ERA5 column?

The 2024 station screen found 203 candidate pairs. 36 passed the initial height filter, eight had joint labels and six had discordant reports. Of 19,240 joint pair-hours, 4,914 were discordant (4,536 high-only). The fixed hash selected 480 of 3,928 unique discordant hours. All 618 selected pair-hours were vertically supported. All had elevation differences of at least 300 m.

## Main comparison

* Choosing the cloudier height scored 69.1% vs 90.5% always choosing the higher station (559 high-only, 59 low-only, 46 tied predictions). Balanced accuracy was 67.8% vs 50%. With equal cell weights the corresponding raw scores were 70.2% and 66.0%. Two cells had just 8 and 9 reports and only one outcome direction each.
* Four pairs had both outcomes. Mean pair-balanced accuracy was 66.6%. Requiring both reports to have weather codes left three bidirectional pairs and reduced this mean to 43.8%. Interpretation is sensitive to reporting and support.

## Exploratory temporal ranking

Mean within-pair AUC was .729 across the four bidirectional pairs. One had just one low-only report. Two pairs had each direction on at least five dates. Date checks use 5,000 UTC-day bootstrap draws per pair, excluding single-class draws. Day blocks do not account for multi-day weather or site selection.

| Lower and higher station | High / low only | AUC | Day bootstrap 2.5–97.5% | Omit one date | Both codes AUC |
|---|---:|---:|---:|---:|---:|
| Cuntu and Tarcu | 114 / 26 | .718 | .576–.835 | .698–.740 | .673 |
| Predeal and Varfu Omu | 139 / 9 | .735 | .490–.914 | .670–.813 | .570 |

Cuntu and Tarcu are about 2.27 km apart with 736 m elevation difference. AUC remained .721 for comparisons within month and 6-hour band. The continuous gradient carries information about shifts in which station reports fog, but its zero threshold scored only 56.8% here vs 81.4% always high. These results warrant independent-year tests before any product changes.

## Methods

The [design](design.md) was committed with the acquisition script at b14023d5. [Actions inputs](https://github.com/zuizui0223/kiri/actions/runs/49935209054) use 2024 NOAA ISD history and Global Hourly data and modified Copernicus ERA5 via ARCO. To repeat, extract the plan and 12 part artifacts together, run `sha256sum -c inputs.sha256` and run `python evaluate.py` with pandas and NumPy. The paired observations and continuous scores come from scripts/within_column.py. Coordinates and elevations are station metadata. Distances are approximate. Shared grid membership does not guarantee a shared slope.

Routine FM-12 and FM-15 reports use scripts/global_visibility.py. Fog requires a qualifying weather code and visibility below 1 km. Nonfog requires visibility ≥1 km and no positive or ambiguous code. Reports must be within 20 min of their shared UTC hour and of one another. Unknowns excluded. Each pair must share its nearest ERA5 center, retain metadata within 0.01° and 10 m, and have at least 100 m vertical and 0.5 km horizontal separation. Higher sites must be ≥500 m. The initial screen used level 137 at 00 UTC Jan 1 with 2 m tolerance. Sampled times require both heights within levels 85–137. No extrapolation.

We sampled unique discordant hours by a fixed hash. All discordant pairs at a selected hour were retained. The score is interpolated cloud fraction at higher station +2 m minus fraction at lower station +2 m. A positive score predicts fog on the high side, a negative score on the low side. Exact ties receive half credit. Balanced accuracy gives both directions equal weight. For each pair with both outcomes we additionally rank all high-only against low-only hours by this continuous score. Any constant station preference yields AUC .5. Restricted AUC counts only comparisons within the same calendar month or within month and 6-hour UTC band. The comparisons share hours and weather episodes. These are descriptive estimates.

See pair_support.csv for the screening cohort, summary.csv for subset scores and ranking.csv for named pairs and distinct UTC dates. Counts labelled hours are pair-hours. This is conditional on discordance and measures neither overall fog prevalence nor 90 m map accuracy.
