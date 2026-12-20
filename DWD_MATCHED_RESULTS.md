# Independent DWD mountain station validation

The frozen cloud-layer vertical adjustment was evaluated on German Weather Service (DWD) hourly station observations, independently of the NOAA candidate panels. Archived station visibility, humidity and precipitation were jointly available for 116 candidate stations in 2010, selected by the number of geographical triples before fog outcomes were examined. Of these, 109 had usable observations and stable, matching station metadata. Forty-five passed the elevation (>=300 m), terrain relief (>=300 m within 5 km), DEM mismatch (<=100 m) and previous-station exclusion (>10 km) rules. Complete linkage at 125 km yielded eight groups of three or more (39 stations). 

The observation endpoint is visibility <1000 m, relative humidity >=95%, no hourly precipitation, during solar daylight. It is a proxy for fog without a mandatory present-weather code, so it differs from the NOAA coded-fog definition. Use identical timestamps for all stations in each group and ERA5. The initial 480 regular samples had only 68–92 common hours per group. For the final run select up to 18 evenly spaced available observation hours per month per group, take the union across groups, and intersect that union with each group's common observations. This selection uses data availability and daylight only. Require >=100 common hours and >=10 months. All eight groups qualify, 334–471 hours each, 3,372 group-hours total.

Use the same frozen inversion, cooling and upslope displacement as the previous trial, with the 0.2 cloud fraction threshold and zero below the model boundary. Reallocate frequencies around the frozen MCI group mean with bounds. Compare centered RMSE in percentage points and Spearman rank. MCI is the frozen 1991–2020 climatology; the corrected score uses 2010 conditions sampled at the observation times.

Mean group RMSE 2.461 -> 2.072 (-15.8%). Four groups improved, three worsened, one tied. Mean paired rank correlation on seven groups with defined predictions 0.438 -> 0.361. One improved, three declined, three tied. The remaining group predicted constant frequency, so its rank is undefined. Illustrative group bootstrap intervals (50,000 draws; seed 98765, LCG) for differences corrected minus baseline: RMSE [-1.151, 0.275] percentage points; Spearman [-0.303, 0.144]. These intervals treat the groups as independent and are exploratory with only eight groups in one country. Station-weighted share of sampled daytime conditions with terrain below the adjusted model boundary is 47.2% (union of sample times); this is a support limitation.

Conclusion: reduced mean centered RMSE, but no demonstrated joint improvement in spatial error and station ranking. No production adoption.

- [Final matched Actions run](https://github.com/zuizui0223/kiri/actions/runs/50595818659)
- [Artifacts](https://github.com/zuizui0223/kiri/actions/runs/50595818659/artifacts/17353557147)
- [Regular sampling run](https://github.com/zuizui0223/kiri/actions/runs/50595493847)
- [Group results](results/dwd_matched_scores.csv)
