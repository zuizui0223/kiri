# Conditional terrain responses to wind and moisture

[Plan](CLOUD_REGIME.md) · [ERA5](https://github.com/zuizui0223/kiri/actions/runs/49989031187) · [Models](https://github.com/zuizui0223/kiri/actions/runs/49989335489) · [Contrast audit](https://github.com/zuizui0223/kiri/actions/runs/49989686596) · [Metrics](evidence/cloud_regimes.json)

The joint MLP reduced annual within-cell MAE by 1.01% versus a matched static MLP. All eight regional-year folds improved, but only 387 of 648 cell-year comparisons improved. Conditional ridge had slightly lower annual MAE in each year. No production change.

Use the [356-day calendar](CLOUD_STABILITY_RESULTS.md), 24,024 pixels in four Appalachian boxes. Hold out a box and year together. ERA5 at 18 UTC supplies 10 m wind direction of motion (E/N/W/S centered quadrants, plus <2 m/s weak wind) and 2 m dewpoint depression (moist if ≤3 K). Thresholds are exploratory choices. Surface moisture is a proxy. No cloud-base or visibility target. Low liquid detection anomalies relative to each grid cell at each snapshot are averaged with equal month weights. The network maps terrain (same 2 km patch features as previous terrain ridge) to 1, 5, 2 or 10 outputs for static, wind, moisture and joint. Shared 32/16 ReLU layers, three seeds, 24 epochs. Minimize occurrence-weighted conditional MSE plus annual MSE. Predictions centered per cell using only predicted values. Annual means use observed weather weights. Conditional ridge fits ten weighted ridge regressions. Reverse flips non-weak directions at evaluation, swap exchanges the moisture labels.

| Model | 2023 MAE | 2024 MAE | Annual MAE | RMSE | Spearman | Pair % | Conditional RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| ridge | 1.4171 | 1.4506 | 1.4338 | 1.8232 | 0.4003 | 54.2133 | 4.6564 |
| regime_ridge | 1.4011 | 1.4375 | 1.4193 | 1.8012 | 0.4002 | 54.2790 | 4.6197 |
| static | 1.4231 | 1.4510 | 1.4370 | 1.8279 | 0.3897 | 53.6721 | 4.6583 |
| wind | 1.4096 | 1.4459 | 1.4278 | 1.8127 | 0.3930 | 53.8196 | 4.6388 |
| moisture | 1.4223 | 1.4479 | 1.4351 | 1.8231 | 0.3894 | 53.6640 | 4.6443 |
| joint | 1.4067 | 1.4384 | 1.4225 | 1.8046 | 0.3942 | 54.0010 | 4.6213 |
| reverse | 1.4020 | 1.4390 | 1.4205 | 1.8032 | 0.3954 | 53.9562 | 4.6325 |
| swap | 1.5123 | 1.5212 | 1.5167 | 1.9410 | 0.3153 | 52.1983 | 4.7478 |

Errors are percentage points. Equal fold means. Matched pairs have elevation gap ≤50 m, same cell and unequal observed frequency. No independent fold inference is justified. Conditional metrics weight each condition by its frequency at each pixel. Annual reversal control is essentially tied with joint, so annual skill alone cannot establish directional effects.

## Within-site contrasts

After centering by cell, remove the occurrence-weighted mean across directions within each moisture class (exclude weak wind), or across moisture classes within each wind category (include weak wind). Compare predicted and observed residuals. Skill is 100 times one minus weighted squared error divided by weighted observed squared residual, relative to predicting zero change. Weighted correlation and skill are averaged over the eight folds.

| Model | Wind r | Wind skill % | Moisture r | Moisture skill % |
|---|---:|---:|---:|---:|
| joint | 0.0264 | -0.1123 | 0.1072 | 1.3264 |
| regime_ridge | 0.0238 | -0.1269 | 0.1059 | 1.2405 |
| reverse | -0.0366 | -0.9782 | 0.1021 | 1.1203 |
| swap | 0.0236 | -0.2029 | -0.1072 | -4.9130 |

Moisture skill is concentrated in the southernmost box (3.64% and 6.09%). Excluding this box leaves 0.146% mean skill. Direction alone has no overall squared-error benefit here. These conditional associations are subject to uneven regime sampling and meteorological confounding. No claim for 90 m fog, night, causal mechanisms or MCI accuracy.

JSON model vectors contain annual MAE, RMSE, Spearman, pair fraction, then conditional RMSE overall, moist, dry. Audit arrays are wind and moisture triples of correlation, skill percent, predicted residual RMS. Cells gives count, improved count and cell-balanced MAE change.
