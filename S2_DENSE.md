# Continuous Sentinel-2 margins and relative elevation

Primary test on US ranges held out together. Fit on Europe only. No US response informs model coefficients, standardization, scene selection, or screening. The US sites are airport stations within geographic windows and may be on basin floors. Prior project-wide use of related stations is possible. European leave-one-region-out scores are secondary.

[Site preparation](s2_sites.py) matches WMO OSCAR identifiers near registered European sites and OurAirports identifiers for US sites. Coordinates represent the matched station or airport, not verified instrument pads. Keep station heights for quality checks and use Copernicus DEM GLO-30 height at the new coordinate for terrain calculations. Require absolute discrepancy ≤100 m (sensitivity 50/150), ≥12 usable dates across ≥8 months and ≥3 stations per range. Use 2023–24 morning ISD fog reports with visibility under 1000 m and no reported precipitation.

[Continuous masks](s2_dense.py) cover 301×301 cells at 20 m. For each half month of 2025 choose the available date nearest day 8 or 23, before viewing clouds. Require >95% nonzero tile coverage and ≥60% eligible SCL pixels (4/5/6 clear and 8/9 cloud). Dates with snow, shadows, cirrus or ambiguous classifications may be underrepresented.

[Scoring](s2_score.py) uses boundaries where a cloudy pixel is >1 m higher than an adjacent clear one. Aggregate midpoint elevations by median in 100 m blocks then median across ≥10 blocks. This proxy cannot separate overhead clouds from surface contact. Use median terrain as fallback. For each threshold compute the logistic height score at the station minus the mean over the window (scale 150 m). The relative_only model uses median terrain, with_boundary adds the mean score from scene thresholds. Fixed ridge penalty 1 after training standardization. Sensitivities include absolute altitude and cloud-cover weighting. Scores are equally averaged over ranges after centering. Counts of concordant pairs are pooled. These are spatial contrasts, not calibrated probabilities or a re-render of MCI.


## Findings

Median absolute height discrepancy across all 27 European sites went from 87.1 to 6.9 m when comparing old and matched locations on the same resampled grid. For 42 US airports the corresponding medians were 3.8 and 4.1 m. The earlier single-pixel nearest-neighbor audit used a different grid. Two ISD-only stations and three large discrepancies were excluded in Europe. Durango had only eight qualifying initial dates in Colorado.

Of 879 usable US station dates, 203 yielded a margin, with no usable boundary at four of the 41 sites. In Europe the count was 145 of 448 dates at 22 sites. The boundary feature carries little information beyond relative height in this sample.

|Panel|Sites|Relative only RMSE / rho|Add boundary RMSE / rho|
|---|---:|---:|---:|
|Blue Ridge|12|2.549 / .573|2.614 / .573|
|Cascades|7|.905 / .107|.914 / .107|
|Colorado|11|1.905 / .233|1.946 / .233|
|Sierra|11|3.050 / .028|3.120 / .028|
|US mean|41|2.102 / .235|2.148 / .235|
|Europe cross-validation|22|5.833 / .792|5.883 / .688|

US concordance remained 108/176. No evidence for improved prediction from this margin feature. Keep the product unchanged. Airport transfers provide limited evidence about exposed summit stations.

[Initial comparison](https://github.com/zuizui0223/kiri/actions/runs/50554332574) · [site data](results/dense_sites.csv) · [scores](results/dense_scores.csv) · [replay](s2_replay.py). The site-level replay uses committed tables. Raw imagery is in the corrected-inputs artifact subject to GitHub retention.

After within-region centering, Pearson correlation between relative and edge predictors was 0.99862 in Europe and 0.99987 in the US. A [sensitivity analysis](https://github.com/zuizui0223/kiri/actions/runs/50554613880) recovered 24 Durango masks using same-day tile mosaics and alternative dates within each half-month. With all 42 US airports, RMSE rose from 2.088 to 2.133 pp, rho stayed at 0.242, and pair concordance stayed at 116/187. [Verified primary replay](https://github.com/zuizui0223/kiri/actions/runs/50554632995).
