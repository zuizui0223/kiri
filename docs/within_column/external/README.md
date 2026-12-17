# Mountain transfer after checking station coordinates

The mean absolute difference between reported station elevation and DEM surface fell from 167.9 to 21.0 m across eight stations. The four Romanian stations went from 128.3 to 11.9 m, the four external stations from 207.6 to 30.2 m. Seven sites improved. Predeal went from 6.5 to 7.8 m. The coordinate change at Cuntu was about 1.21 km.

## External results

2021–24 means give equal weight to each year. Both models use cloud difference and upper wind, with the raw or terrain-corrected temperature gradient. The 447 selected pair-hours included 446 with measured gradients. MAE is in K/km.

| Region | Pair-hours | Raw AUC | Terrain AUC | Raw MAE | Terrain MAE |
|---|---:|---:|---:|---:|---:|
| Alps | 247 | .7484 | .7944 | 2.954 | 3.171 |
| Sudetes | 200 | .9379 | .9382 | 2.416 | 3.935 |

Alpine AUC improved in 3/4 years, but declined from .718 to .676 in 2024. The mean change was +.046 with a descriptive 95% day bootstrap interval of −.002 to +.094. Sudetes change was +.0004 (−.026 to +.022). Relative to weather-only correction, terrain gained .041 in the Alps and lost .012 in the Sudetes. Neither region improved mean gradient accuracy over raw ERA5. Do not generalize this correction to the global product.

## Prior result revisited

For 2024 in Romania, changing only the coordinate source for terrain and solar inputs reduced the terrain model's pair-mean AUC from .848 to .786, compared with .794 for raw ERA5. The apparent earlier gain is sensitive to geolocation. The original evaluation is preserved. See folds.csv for all pair-years and sensitivity.csv for paired comparisons.
## Design

[Plan](design.md). C and P are the Cuntu–Tarcu and Predeal–Varfu Omu training pairs. A is Villacher Alpe–Kredarica (Alps) and S is Pec pod Sněžkou–Śnieżka (Sudetes). The latter pairs were selected because both fog directions occurred in the earlier 2024 screen. They are outside model fitting, but the screening labels are not blind. The two Alpine stations are about 28 km apart, so horizontal differences may dominate. Results concern which station reports fog when exactly one does. They cannot validate absolute fog frequency or map resolution.

[Coordinates and sources](alignment.csv) retain the ISD elevation and use position from a separate inventory for local terrain extraction. WMO SEE-MHEWS-A lists all four Romanian sites. ZAMG provides Villacher Alpe, IMGW provides Śnieżka, and the station index at Pogoda i Klimat provides the two other coordinates. These are alternative geolocations without verified annual instrument histories. No fitting to DEM elevation, fog labels or model scores. Both coordinate sets map to the same nearest ERA5 nodes. The 90 m Copernicus surface model includes vegetation and grid averaging. A smaller mismatch does not prove exact siting.

For each external year use both Romanian pairs in 2021–23 excluding that year. Internal checks keep only the other Romanian pair for training and reproduce the original catalog AUC values. The temperature residual fit is cross-fitted by year inside each training set. See [the preceding experiment](../terrain/README.md) for the model. Each geometry version is applied consistently during training and evaluation. All comparisons keep the same ERA5 station heights and cloud predictors. Small changes in solar coordinates also enter the weather control. The primary model includes upper wind in the fog classifier. The baseline raw uses uncorrected ERA5 gradient. Weather adds residual correction without explicit terrain. Means weight years equally within each pair. The main sensitivity table compares reference terrain to each baseline using paired resampling of UTC dates within year with fixed fits (5,000 draws, omit one-class draws). Codes sensitivity retains reports with weather codes on both sides.

## Reproduction

Restore data in the parent, repeat and transfer folders as in the [previous evaluation](../transfer/README.md). Extract the [external run](https://github.com/zuizui0223/kiri/actions/runs/50003489848) here. Use the committed terrain.csv or the [position run](https://github.com/zuizui0223/kiri/actions/runs/50003653813). Check inputs.sha256 in each folder then run `python evaluate.py` with NumPy, pandas and scikit-learn. Inputs are NOAA ISD, modified Copernicus ERA5 via ARCO and Copernicus DEM GLO-90. No changes to the production map or source station catalog.
