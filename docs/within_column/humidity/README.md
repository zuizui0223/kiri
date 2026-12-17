# Does weather-dependent terrain exposure transfer across mountain regions?

On 447 external discordant reports from 2021–24, the conditional terrain model lost AUC relative to its weather-only flow comparator in seven of eight pair-years. The Alps lost .129 (paired day bootstrap −.197 to −.060), the Sudetes .056 (−.100 to +.005). Adding terrain to the MLP also decreased mean AUC in both regions. This does not support deployment.

| Model | Alps AUC | Sudetes AUC |
|---|---:|---:|
| Base | .748 | .938 |
| Base + humidity | .751 | .914 |
| Flow with humidity | .801 | .916 |
| Flow + terrain | .649 | .848 |
| Conditional terrain | .673 | .860 |
| MLP flow | .664 | .891 |
| MLP terrain | .610 | .879 |
| Exploratory flow without humidity | .810 | .940 |

Two post hoc checks distinguish wind from humidity. Vectors adds only horizontal wind components to base. Dry_flow drops humidity from flow, retaining both wind vectors, speeds, shear and solar timing. Dry_flow improved over base by .062 in the Alps (.011 to .117) and .002 in the Sudetes (−.025 to .019). Both improved in three years of four. Adding estimated humidity back reduced mean AUC by .009 and .024 respectively. These estimates need new regions before use. They do not establish a causal role of wind. The MLP solver maximum was raised from 500 to 2,500 following iteration-limit warnings, with seed set and architecture unchanged.
## Evaluation

[Design](design.md) and [humidity acquisition](https://github.com/zuizui0223/kiri/actions/runs/50004510438). This is an exploratory reanalysis of previously screened station pairs. We score which station reports fog, conditional on exactly one reporting it. These scores do not assess prevalence, absolute probability, or 90 m spatial resolution.

A = Alps, S = Sudetes, C = Cuntu–Tarcu, P = Predeal–Varfu Omu. Each model trains only on Romanian observations in 2021–23 excluding both the target year and target pair. 2021–23 folds can use later years through 2023. Both external regions stay entirely outside fitting. Means give years equal weight. The underlying samples are stratified by outcome for the external pairs and 2021–23 Romanian reports. See the [coordinate audit](../external/README.md) for support and selection. Dates were resampled within each pair-year in 5,000 paired draws, holding fits fixed. One-class draws were omitted. The both-code sensitivity uses only comparisons with weather codes at both stations. Two external pairs limit geographic inference.

## Models

* base uses upper minus lower cloud fraction, signed temperature change per km and upper wind speed. This reproduces the earlier uncorrected ERA5 comparator. No station temperatures enter model inputs.
* humidity adds mean and upper minus lower estimated relative humidity. ERA5 specific humidity is interpolated at station height +2 m. Water vapour pressure uses standard atmospheric pressure at that height. Saturation is relative to liquid water even below freezing. The resulting quantity is an approximation, not measured relative humidity.
* flow adds both horizontal wind components at both heights, lower speed, vector shear and solar elevation proxy. terrain adds wind along local slopes, upwind shelter, slope-dependent irradiation and a cold-air pooling proxy from the reference coordinates.
* conditional adds 24 products of training-standardized terrain terms with signed temperature gradient (stability proxy), mean humidity and humidity difference. Training-only scaling, class-balanced logistic regression, L2 C=1.
* mlp_flow and mlp_terrain use the corresponding inputs without hand-built products, two tanh hidden layers (12, 6), L-BFGS, alpha 5, balanced weights and the mean probability from seeds 0–4. Classification threshold 0.5. Comparisons across model specifications are exploratory.

## Reproduction

Restore inputs in the [external experiment](../external/README.md) and its parent directories, including the previous transfer files. Extract the 20 humidity artifacts in this folder. Verify each inputs.sha256 and run `OPENBLAS_NUM_THREADS=1 python evaluate.py` here with pandas, NumPy and scikit-learn 1.8.0. Checks include one-to-one time/pair joins and agreement with all 16 reference baseline AUC values. Sources are NOAA ISD, modified Copernicus ERA5 via ARCO and Copernicus DEM GLO-90. No production changes.
