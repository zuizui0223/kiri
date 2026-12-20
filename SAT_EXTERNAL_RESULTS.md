# Standalone saturation on new mountain stations

[Locked protocol](SAT_EXTERNAL_PLAN.md) · [MCI query](https://github.com/zuizui0223/kiri/actions/runs/50559529227) · [ERA5, ISD and GLO-30 extraction](https://github.com/zuizui0223/kiri/actions/runs/50559630334) · [Held-out comparison](https://github.com/zuizui0223/kiri/actions/runs/50559815116)

Existing MCI and the unchanged standalone saturation proxy are compared on identical station sets by solar day and night. The saturation score averages logistic((1 − adjusted dewpoint depression)/0.5) across a stratified 576-hour ERA5 sample from 2016 and 2020. It includes the original inversion and terrain cooling terms at night. No observations are used to tune coefficients. The score and the 1991–2020 MCI are uncalibrated indices, and centered RMSE in pp reflects amplitude as well as spatial pattern. Ground labels use 2023–24 NOAA ISD visibility <1 km and fog reports after removing reported precipitation. Reporting practice can vary and absent precipitation reports do not establish dry conditions. No claim of never having been used in unrelated studies.

Each qualifying region has equal weight. Positive rank difference and negative RMSE difference favor saturation. Uncertainty is percentile resampling of regions, not independent station pairs. Near pairs exclude observed ties. Compact groups are complete-linkage subsets of diameter ≤125 km. Geographic labels are sampling windows. Unfiltered scores include sites that fail relief or alignment checks and are not the primary test. 

## Results

449 candidates yielded 222 paired stations before the terrain, elevation and group filters. Minimum distance from the prior panel was approximately 52.7 km. The main comparison uses 83 stations across 13 windows. Constant observed frequencies leave 12 daytime and 9 nighttime windows for rank comparisons.

|Period and metric|MCI|SAT|SAT minus MCI (95% bootstrap interval)|
|---|---:|---:|---:|
|Day centered RMSE (pp)|2.141|2.852|+0.712 (−0.387 to +1.855)|
|Day Spearman|0.246|0.295|+0.049 (−0.331 to +0.464)|
|Night centered RMSE (pp)|4.404|8.862|+4.458 (+2.576 to +6.422)|
|Night Spearman|0.003|0.221|+0.218 (−0.023 to +0.484)|

Both metrics improved in Altai, Ecuador, Mongolia and TienShan by day (4/12) and TaiHighlands by night (1/9). Among pairs within 125 km, correct order changed from 22 to 23 of 46 by day and 17 to 22 of 38 by night. These pairs share stations. Only three compact groups qualified (10 stations in Ecuador and Kenya). Mean RMSE increased from 2.60 to 3.47 pp by day and 5.24 to 15.59 pp by night. Mean rho dropped from 0.267 to −0.533 and from −0.211 to −0.570 respectively. Generalization to individual mountain ranges remains uncertain.

Only four main stations passed the strict MCI support flag, with no qualifying three-station group. The panel called full denotes a **below-lowest-level share ≥0.99999**, not full vertical coverage. The comparison applies to the available MCI point estimates including those with limited vertical support. Different sampling periods and the small number of compact groups limit interpretation.

**Decision** — Standalone SAT did not meet the joint improvement criterion in either period. Nighttime spatial errors increased substantially. Retain MCI unchanged.

[Summary](results/new_summary.csv) · [Regional results](results/new_regions.csv) · [Replay](https://github.com/zuizui0223/kiri/actions/runs/50559977851). Run `python sat_validate.py` with numpy, pandas and scipy to recompute metrics from the five saved new_sat CSVs and compare with the archived summary.
