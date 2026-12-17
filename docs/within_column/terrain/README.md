# Terrain correction of the signed temperature gradient

## Results

The 2024 test had 140 C and 148 P hours including 26 and 9 lower-only reports respectively. Temperature MAE is in K/km. All AUC columns include cloud contrast.

| Correction | 2024 MAE | 2024 AUC | 2024 AUC with upper wind | 2021–23 AUC with upper wind |
|---|---:|---:|---:|---:|
| None | 1.860 | .746 | .794 | .843 |
| Weather | 1.395 | .796 | .815 | .829 |
| Weather and terrain | 1.441 | .831 | .848 | .846 |

Terrain reduced 2024 MAE by 22.5% from raw ERA5, but weather alone gave the smallest error. With upper wind, terrain improved 2024 balanced accuracy from .692 to .726 versus raw. AUC rose from .817 to .872 at C and .771 to .824 at P. Paired day bootstrap 95% intervals for the gains were .024 to .094 and −.010 to .136. The gains over weather alone were .031 and .034. In 2021–23 the mean gain over raw with wind was only .003 and two C folds worsened. With or without the upper wind term, actual orientation ranked first of 16 in 2024 and second in 2021–23. The orientation check is exploratory. Neither terrain-specific temperature improvement nor broader geographic transfer is established.

## Design and scope

[Comparison fixed before terrain extraction](design.md). The earlier labels and ERA5 results had already been inspected. This retrospective diagnostic uses only the 740 pair-hours when one of two Romanian stations reported fog and the other did not. It cannot estimate absolute fog probability or validate map resolution. C denotes Cuntu–Tarcu, P denotes Predeal–Varfu Omu.

The target is upper minus lower observed temperature divided by station elevation difference in km. Positive values mean warming upward. For each test pair and year, fit exclusively on the other pair in 2021–23 excluding the test year. A standardized ridge regression (alpha 30) predicts the residual relative to ERA5. Inside each training set leave out each year when computing corrected predictors for the downstream classifier, then refit the correction on the whole training set for test prediction. No held-out temperatures enter correction or cloud classification. The second stage uses the [prior balanced logistic model](../transfer/README.md) with cloud contrast, signed gradient and optionally upper wind speed. The wind flag controls only this second stage. Period means weight pair-years equally.

Weather features are raw gradient, lower ERA5 temperature, both speeds, vector wind difference and a daytime solar elevation proxy. The terrain extension adds at both stations wind projected on a 1 km fitted elevation gradient, wind speed times the upwind 95th percentile rise/run within 300–3000 m and a 22.5° sector, slope-related change in direct solar incidence and a nighttime depression proxy weighted by weak wind. With one training pair, static differences between sites are unidentifiable. The depression proxy has no variation for the C training pair. Terrain uses the reported coordinates, while gradients and ERA5 interpolation retain reported station elevations. The Copernicus GLO-90 pixel differs from the station by +215 and −126 m at C and −7 and −165 m at P. Fine-scale geometry is uncertain.

## Reproduction

Restore parent, repeat and transfer inputs per [transfer instructions](../transfer/README.md). In this folder run `python rotate.py` for all comparisons or `python evaluate.py` for the primary scores and date checks. The script verifies the prior ERA5 baseline AUC in all 16 combinations. NumPy, pandas and scikit-learn 1.8.0 were used. The 5,000 paired UTC date draws keep model fits fixed and omit one-class draws for AUC. The exploratory rotation check turns DEM slope and upwind sectors jointly at all four stations while retaining actual winds and relative topographic position. It is a directional diagnostic, not an independent significance test.

Terrain source and tile checksums are in terrain.csv. [Terrain workflow](https://github.com/zuizui0223/kiri/actions/runs/49989083877). Derived from Copernicus DEM GLO-90, modified Copernicus ERA5 and NOAA ISD. No changes to MCI production.
