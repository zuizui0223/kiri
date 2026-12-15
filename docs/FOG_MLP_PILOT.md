# Kiri station fog neural pilot

This exploratory comparison reuses the V0.48 observation panels. It estimates the probability of a station fog report at a sampled instant. The 2020 and 2023 outcomes were inspected in earlier analyses. Neither panel can establish prospective performance.

## Design

Use the V0.48 station filters, feature list, model baselines, data sources and date assignments. Fit on 2024 training dates and apply a separate logistic calibration on 2024 calibration dates. Compare regional training with a second fit adding outside stations. Evaluate the same rows for every learner in each daylight regime. Test stations are excluded from fitting and calibration. The extra unseen-block subset excludes all 2-degree cells used by that fit or calibration. A cell is only a coarse proxy for a mountain region.

The main comparison for transfer is physics-offset XGBoost versus physics-offset MLP on the outside 2023 panel with augmented training, reported separately for day and night. Also show the regional 2020 panel, the plain models and the increment of using an offset within the MLP. No selection of seeds, epochs or architecture on these outcomes.

Each network uses training medians and missingness flags, training standardization and clipping to ±8. Two ReLU layers have 32 and 16 units. AdamW minimizes unweighted binary cross entropy for 25 epochs, batch size 256, learning rate 0.002 and weight decay 0.01. Average logits from seeds 17, 39 and 71 before calibration. The plain network starts with the training prevalence logit. The other starts with the same fitted monotone proximity logit as offset XGBoost. The proximity uses the nearest qualifying ERA5 liquid level relative to the station at +2 m with a 100 m scale. It is a proxy for layer proximity.

## Reading the output

The workflow saves row predictions and metrics. Positive Brier gain means the second model has lower mean squared probability error. Intervals resample 2-degree test blocks with replacement 2,000 times, keeping fitted models fixed. They omit training uncertainty and shared calendar shocks. Treat them as descriptive sensitivity checks across these reused panels. AUC measures discrimination. Bias is mean predicted minus reported frequency. Site RMSE and site-month MAE use equal weights per observed group with the available sample dates only.

A supported subgroup needs at least 30 positive and 30 negative reports, five positive dates and five positive stations. Smaller groups are descriptive only. No annual coverage or continuous fog-duration inference follows from these samples. High-elevation checks are separate from the V0.40 annual-source experiment. This pilot does not validate mountain cloud immersion at 90 m.

Reproduce with [.github/workflows/fog-mlp.yml](../.github/workflows/fog-mlp.yml) using the five original artifacts while available. The workflow runs on changes to its own file or the pilot script on the analysis branch.
