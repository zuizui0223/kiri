# DWD held-out mountain group amplitude reconstruction

Eight geographically defined groups (39 stations, 334–471 exact common daylight hours per group, 3,372 group-hours) from the previous DWD 2010 trial. Same station and ERA5 arrays, fog proxy (visibility <1 km, RH >=95%, no precipitation), previous frozen vertical shift and MCI climatology. The station data were used in the previous experiment, so this is held-out-group cross-validation of amplitude estimation, not a new untouched external dataset.

The model preserves the MCI group mean and all station ranks and ties by multiplying its centered standardized values by a strictly positive, physically bounded amplitude. The three predictors are (1) station elevation SD divided by the quadrature sum of that SD and the temporal SD of the lowest regional shifted cloud base, (2) fraction of station-hours with adjusted height inside the ERA5 vertical domain, and (3) station SD of empirical cloud-base crossing frequency. At each sampled hour the regional base is the median of finite lowest shifted bases. No-cloud hours are included as zero crossing, cloud base threshold is 0.2, and cloud base position is interpolated between levels. The cloud-crossing-only fixed model multiplies crossing-frequency SD by common support; the physical-rank comparator uses the SD of the original fixed vertical shift prediction with MCI ordering. The learned model estimates the nonnegative optimal training amplitude for the given rank using ridge regression, penalty 4 and unpenalized intercept. Feature scaling and training labels exclude the target group. A second model excludes other groups with centroids within 125 km (5–7 training groups). Both have matching intercept-only controls. No model or threshold selection after scoring. Compare mean within-group centered RMSE in percentage points, group bootstrap 50,000 draws, seeds fixed. 

| Model | Mean centered RMSE | Difference from flat | 95% group bootstrap interval | Improved/worse groups | Mean absolute SD error |
|---|---:|---:|---|---|---:|
| Flat | 2.461 | — | — | — | 2.461 |
| Frozen MCI | 2.043 | -0.418 | -1.421 to 0.278 | 3/5 | 0.821 |
| Fixed vertical shift SD with MCI rank | 1.962 | -0.499 | -1.249 to 0.164 | 5/3 | 0.965 |
| Fixed cloud crossing × support | 2.174 | -0.287 | -1.378 to 0.593 | 3/5 | 1.099 |
| Leave-group-out constant amplitude | 2.511 | +0.050 | -0.723 to 0.938 | 5/3 | 1.654 |
| Leave-group-out physical predictors | 2.071 | -0.390 | -0.966 to 0.106 | 5/3 | 1.282 |
| 125 km centroid-buffer constant amplitude | 2.615 | +0.154 | -0.573 to 0.975 | 5/3 | 1.847 |
| 125 km centroid-buffer physical predictors | 2.216 | -0.245 | -0.701 to 0.144 | 5/3 | 1.547 |

All rank-preserving predictions retained all frozen MCI ranks including ties by explicit assertion. Mean Spearman correlation 0.258 across all 8 groups (the previous reported 0.438 used 7 groups, excluding a group where the previous vertical model was constant). The mean observed SD is 2.461 pp; the learned physical model yields 1.702 pp, and the frozen MCI SD is 2.503 pp. The held-out physical model therefore shrinks the amplitude too much on average. It improves RMSE by 15.8% against flat and 17.5% against a constant learned amplitude, but the mean RMSE does not improve on existing MCI. Buffering gives a 10.0% reduction versus flat. Intervals all contain zero; eight groups in a single country do not support a robust generalization claim. The physically predicted SD with original MCI ordering gives the largest numerical reduction versus flat (20.3%), but its interval also crosses zero. No product update.

- [Actions run](https://github.com/zuizui0223/kiri/actions/runs/50599178268)
- [Artifacts](https://github.com/zuizui0223/kiri/actions/runs/50599178268/artifacts/17354997616)
- [Features](results/dwd_rank_amplitude_features.csv)
- [Scores](results/dwd_rank_amplitude_scores.csv)
