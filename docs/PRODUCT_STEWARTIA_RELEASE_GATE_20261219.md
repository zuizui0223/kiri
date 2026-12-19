# MCI beta release and Stewartia validation

Priority: finish the frozen global MCI beta.1 before expanding research. Keep main unchanged; defer fern and inverse-SDM work.

## Release gates
- Recover existing global aggregation artifacts and verify checksums, tile inventory, missing tiles, units, temporal coverage and provenance.
- Render the frozen 90 m modeled index as tiled COGs; validate CRS, nodata, scale/offset, range, overviews, seams and sample values against source calculations.
- Publish annual/monthly/day-night layers only where available, with manifest, license, version, checksums, limitations and reproducible commands. Do not call uncalibrated index a probability. Do not label grid spacing observational resolution. Duration and liquid water are optional future layers, not release blockers.
- Keep independent ground-observation validation separate from biological validation.

## Japan and Stewartia
Use existing results/japan-s2 and analysis/japan-s2-forest-20261219 branches. Sentinel-2 daytime cloud frequency is not ground-contact fog. Evaluate ERA5 contact weighting as a separate candidate before labeling a fused product.

Compare S. pseudocamellia, S. monadelpha and S. serrata (verify accepted names and wild status). Freeze occurrence cleaning and forest-accessible backgrounds; account for coordinate uncertainty, duplicate records and sampling effort. Compare identical spatially blocked folds for M0 climate/topography/forest, M1 M0+EarthEnv cloud frequency, M2 M0+frozen MCI, M3 M0+candidate satellite fusion. Report paired held-out log loss, AUC and PR-AUC with block uncertainty; evaluate 90/250/500/1000 m supports and same-mountain/elevation forest contrasts. Do not infer causal fog effects from occurrence alone. Report missing predictors and failed runs rather than substituting synthetic data.

## Execution order
1. Recover and audit global aggregation; render and validate beta tiles.
2. Publish manifest and versioned product after gates pass.
3. Extract frozen product at Stewartia occurrences and matched backgrounds; run common-fold comparisons.
4. Report species contrasts, uncertainty, incremental predictive value and limitations.

Status: plan recorded; release and validation execution not yet verified by this document.
