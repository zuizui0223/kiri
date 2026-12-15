# Kiri | Does broader calibration transfer?

[Run 49570397981](https://github.com/zuizui0223/kiri/actions/runs/49570397981) · fc4a8cd2bd39d10986111f740260b60f1160451a · [Design](FOG_EXPANSION_DESIGN.md) · [Metrics](evidence/fog_expansion.json)

The frozen physics–CNN stack remains the default. Regional calibration benefits from broader station composition at night on both 3-hour panels, but neither comparison with the frozen stack excludes zero gain. Both cadences favor the stack on the 2023 panel and expanded calibration on the 2024 panel. Geography, year and donor direction vary together. These are reviewed panels, not new validation. No CNN retraining or change to the MCI product.

Station RMSE in percentage points of annual off-date fog reports. Positive gain favors expansion. CIs are paired 2-degree cell bootstrap percentiles conditional on fitted models. Swaps retain the original total station count. Hits are for nominal 95% predictive intervals of report counts, not confidence bounds on true fog occurrence.

|Grid h|Regime|Target|n|Added|Stack|Regional|Expanded|Gain vs regional 95% CI|Gain vs stack 95% CI|Swaps beating regional /30|Fixed → adaptive hits (expanded)|Width pp|Interval score pp ↓|
|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---|---|---|
|3|night|2023|50|34|2.509|4.958|3.201|-0.355, 3.349|-2.343, 0.602|30|43 → 48|4.173 → 7.170|19.064 → 7.383|
|3|night|2024|36|48|1.818|1.917|1.740|0.064, 0.306|-0.044, 0.225|30|33 → 34|3.393 → 3.753|9.615 → 7.584|
|3|day|2023|58|41|2.591|8.520|8.541|-0.375, 0.276|-10.417, -0.371|8|45 → 50|1.955 → 3.829|50.797 → 19.244|
|3|day|2024|43|56|1.560|1.899|1.254|0.154, 1.117|-0.080, 0.665|30|39 → 40|2.147 → 2.439|6.590 → 6.680|
|1|night|2023|22|23|0.769|1.940|1.912|-0.039, 0.057|-2.504, 0.212|14|21 → 21|3.212 → 4.230|7.951 → 4.413|
|1|night|2024|24|21|0.843|0.795|0.767|-0.028, 0.082|-0.141, 0.290|28|23 → 22|2.651 → 2.801|2.707 → 2.964|
|1|day|2023|25|26|0.692|1.534|0.925|0.024, 1.233|-1.093, 0.453|30|21 → 21|1.417 → 1.905|4.537 → 3.332|
|1|day|2024|27|24|0.946|1.130|0.906|0.075, 0.472|-0.056, 0.182|30|23 → 24|1.378 → 1.455|7.113 → 7.134|

At night (3 h), replacing regional stations gave median errors 3.218 and 1.742, close to full expansion. Farther donor halves beat nearer halves (3.819 vs 3.993 and 1.761 vs 1.826). The count beyond the regional distance cutoff barely changed (35 to 34 and 16 to 16). This suggests composition matters, without isolating a causal effect of environmental breadth. The swaps reuse donors and targets and are not independent replicates.

Excluding previously flagged stations shrinks the 2023 night regional-to-expanded difference to 2.587 vs 2.277 (stack 2.249). Daytime 2023 remains worse after exclusion (expanded 1.571 vs stack 0.969). Adaptive intervals reduce night interval scores, but widening is substantial. Daytime 2023 covers only 50/58 and daytime 2024 scores slightly worse with adaptation. Next test stack-centered intervals on untouched regions with a fixed prediction rule.

JSON fields: error = RMSE, MAE, restricted RMSE. fixed/adaptive = hits, width, score. swap = p10, median, p90, wins. half = near, far. removed = regional, donor. All error and width metrics in percentage points. Files in the run include per-station predictions.
