# Terrain and profile ablations for Kiri

This exploratory analysis reuses inspected years. The target is the station fog indicator on sampled dates. Use 2024 regional training and separate 2024 calibration days, with the same exclusions as the [MLP pilot](FOG_MLP_PILOT.md). Evaluate outside the region in 2023 and within the region on reserved blocks in 2020. Keep station identities disjoint. Training is regional in both regimes so the difference between day and night is interpretable without changing training geography. Overall coverage and per-regime counts are reported. No inference to 90 m cloud immersion or annual frequency.

## Comparison fixed before training

Primary contrast within day and night separately is the joint network versus its tabular-only control on the outside-region rows. Compare Brier scores with 2,000 paired resamples of two-degree blocks, holding the fitted networks fixed. Report gain as control error minus candidate error. Intervals omit fitting uncertainty and time clustering. Secondary checks include ROC-AUC, AP, site frequency RMSE, monthly sampled absolute error, and the one-branch models. Refit the earlier MLP, calibrated proximity score and tree baselines on the same retained observations. Keep ≥500 m, ≥1,500 m, <1,500 m and unseen cells separate. Overlapping groups cannot be pooled. Mark a stratum descriptive if it has fewer than 30 positives or negatives or fewer than five positive sites or dates.

## Inputs and controls

[Input run](https://github.com/zuizui0223/kiri/actions/runs/49436382213) extracts ERA5 hybrid levels 120–137 at nearest native grid cells and original UTC times. Check height order and compare all three bottom values to archived station summaries. Inputs are temperature relative to the bottom level, geopotential height minus station elevation, and cloud fraction. Standardize by channel using only training rows. Native levels have unequal physical spacing. Height difference is approximate because of vertical reference differences.

Copernicus GLO-90 DSM is sampled north-up at 33 by 33 geodesic offsets at 90 m spacing about the reported station. Use nearest pixels, subtract the central height and apply asinh of relative height divided by 50 m. Require a valid center and at least 95% coverage. Fill remaining holes with zero relative relief. The nominal sample spacing and patch do not establish the spatial accuracy of a fog map.

Each ablation uses the same initial weights, batch order, tabular features and architecture. Inactive branches provide zeros. Use two 1D convolutions for columns and two 2D convolutions for relief. Fused features feed a 16-unit hidden layer. Use AdamW, unweighted binary cross entropy, 25 epochs, seeds 17/39/71, and a separate logistic calibration of mean logits. This design tests the extra information carried by the branches conditional on the tabular model. It cannot isolate architecture from extra input data or extra active parameters.

Reproduce with the two workflows fog-tensors.yml then fog-cnn.yml while the source artifacts are available. Update the input run ID when reacquiring. Do not choose epochs or thresholds using these test years.
