# Cloud regime predictors of daytime fog-frequency spread

[Plan](REGIME_PLAN.md) · [Inventory](https://github.com/zuizui0223/kiri/actions/runs/50589657095) · [Inputs](https://github.com/zuizui0223/kiri/actions/runs/50589752889) · [Evaluation](https://github.com/zuizui0223/kiri/actions/runs/50590058809) · [Replay and ablations](https://github.com/zuizui0223/kiri/actions/runs/50590252027)

**Decision.** The primary point estimates favor both desired comparisons, with intervals crossing zero. The same-period comparison loses the RMSE advantage. Leave the product unchanged.

The saturation inventory excluded 4,596 IDs plus 10 km buffers. Other studies may overlap. 1,600 candidate stations yielded 759 daylight reference records with metadata and terrain data, 249 after terrain checks including the lower elevation sensitivity. Separate training on 42 previous groups (144 sites). The primary evaluation retained 28 sites in eight groups in five geographic blocks. Historical two-year periods start in 1984, 1990 or 1994 in this panel. Mixed observation practices, reporting gaps and noncontemporaneous MCI (1991–2020) and ERA5 samples (2016, 2020) limit inference. Groups approximate ranges using maximum separation. Means refer to sampled stations only.

|Primary model|Centered RMSE pp|Mean within-group Spearman|Mean predicted SD pp|Mean absolute SD error pp|
|---|---:|---:|---:|---:|
|Uniform group mean|3.303|undefined|0|3.303|
|Existing MCI|3.783|0.188|1.426|2.603|
|Rank only|3.592|0.383|1.426|2.603|
|Previous amplitude|3.352|0.383|1.108|2.216|
|Cloud regime amplitude|3.203|0.383|0.665|2.702|

Mean RMSE change versus flat was −0.100 pp (95% block bootstrap interval −0.314 to +0.203). Spearman change versus MCI was +0.196 (−0.343 to +0.729). Five groups beat flat, four improved rank, three did both. Pair agreement rose from 20/36 to 22/36. Reallocation sets the rank, and positive scaling preserves it. Mean drift was below 4e−15 pp. The old amplitude model had smaller SD error. Observed SD averaged 3.303 pp. Predicted vs observed SD rank correlation across eight groups was 0.762, an exploratory diagnostic.

The same-period grouping (6 groups, 18 stations) gave RMSE 3.674 vs flat 3.399 pp and rho 0.394 vs MCI −0.083. In the ≥500 m subset (6 groups, 19 stations) RMSE was 3.422 vs flat 3.308 and rho 0.228 vs MCI 0.233. The 250 km comparison (25 groups, 103 stations) yielded RMSE 2.612 vs flat 2.862 but MCI itself scored 2.432.

The model uses hourly ERA5 cloud-base height converted to elevation under low cloud cover ≥0.1, variability relative to group relief, mean inversion episode length (level 130 warmer than 2 m, split at sample gaps), daylight wind concentration above 1 m/s, opposite-direction terrain contrasts on 1–5 km GLO-30 rays, mean concurrent immersion fraction conditional on any immersion, and SD of immersion frequency. Immersion requires low cloud cover ≥0.5 and a base at or below station elevation. The proxy omits cloud top. Simultaneous hours require complete daylight coverage. The 576 sampled hours span 24 days and truncate long inversions. Block ablations are exploratory. Removing wind terms raised primary RMSE by 0.023 pp while removing immersion terms reduced it by 0.014 pp. The directions were not consistent across panels.

[Summary](results/regime_summary.csv) · [Intervals](results/regime_intervals.csv) · [Primary groups](results/regime_main.csv) · [Ablations](results/regime_checks.csv) · [Code](regime_score.py). The replay recomputes model fitting and scoring from archived group features and station values and verifies 25 estimates and 55 intervals. No refitting on validation observations.
