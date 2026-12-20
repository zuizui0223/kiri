# Daytime rank and spread on previously unused mountain stations

[Locked plan](SPREAD_PLAN.md) · [Fitting](https://github.com/zuizui0223/kiri/actions/runs/50588935182) · [Station inventory](https://github.com/zuizui0223/kiri/actions/runs/50588899140) · [Inputs](https://github.com/zuizui0223/kiri/actions/runs/50589036086) · [Scoring](https://github.com/zuizui0223/kiri/actions/runs/50589219313) · [Replay and controls](https://github.com/zuizui0223/kiri/actions/runs/50589318215)

**Decision** — Centered RMSE improved against existing MCI. Evidence for joint rank and amplitude recovery is insufficient. Keep the product unchanged.

The earlier 53 windows provided training only. The global search excluded 3,965 candidate IDs and 10 km buffers across this saturation series. Other research may overlap. Of 631 selected stations, 398 had daytime observations and terrain data, 86 passed terrain and alignment checks, and 23 formed seven groups of diameter ≤125 km. Nearest earlier site distance exceeded 11 km. Each group contributes equally. The windows approximate ranges. No Japan-only inference. NOAA ISD labels use 2023–24 solar daytime visibility <1 km and fog codes after excluding reported precipitation. MCI spans 1991–2020 and SAT samples 2016/2020. Visibility reporting differs among stations.

|Primary comparison|Mean centered RMSE pp|Mean Spearman|Mean predicted SD pp|Mean absolute SD error pp|
|---|---:|---:|---:|---:|
|Existing MCI|1.904|−0.186|2.235|1.262|
|SAT ranking only|1.832|0.244|2.235|1.262|
|Frozen rank and spread|1.341|0.244|1.427|1.038|

Mean observed SD was 1.122 pp. All seven groups contracted. The fitted SD scaled the deviations without changing ranks or the equal-station mean (maximum drift below 1e−14 pp). Excluding one constant observed group leaves six rank comparisons. The rank and spread model reduced RMSE in six groups and improved both metrics in two. Pair agreement changed from 10/23 to 13/23. The differences versus MCI were −0.563 pp for RMSE (95% interval −1.002 to −0.241), +0.430 for rho (−0.120 to +1.200), and −0.224 pp for absolute SD error (−0.901 to +0.427). Bootstrap inference is fragile with six geographic blocks for error and five for rank.

At diameter ≤250 km, 11 groups and 46 stations gave RMSE 1.646 → 1.151 pp and rho 0.007 → 0.195. Pair concordance fell from 40/73 to 39/73. At ≥500 m, 3 groups and 9 stations had RMSE 2.604 → 2.428 pp and identical rho 0.833. No strict vertical support group qualified.

Post hoc checks used the same held-out data without refitting. On the primary groups a uniform MCI mean gave RMSE 1.122 pp and half-amplitude ranked MCI gave 1.326 pp. A flat predictor cannot rank sites. The fitted method beat the flat predictor in two groups. The RMSE gain over MCI is largely attributable to shrinking deviations and does not establish recovery of local differences. Even after omitting the constant observed group the flat predictor had lower mean centered RMSE (1.309 vs 1.397).

[Groups](results/spread_groups.csv) · [Sites](results/spread_sites.csv) · [Controls](results/spread_controls.csv) · [Frozen coefficients](results/spread_lock.json). Run spread_score.py with pandas, scipy and numpy to replay all 63 group rows. The fitted model uses a positive affine transformation, so its rank comparison is identical to that of the rank-only model.
