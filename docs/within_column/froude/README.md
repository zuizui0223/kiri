# Does a mountain Froude regime improve fog-side discrimination?

The primary split did not improve on the wind baseline in either external region. These results concern which station reported fog given exactly one fog report. They cannot establish regional flow frequencies or validate mapped MCI normals.

| Equal-year AUC | Alps | Sudetes |
|---|---:|---:|
| Wind baseline | .8104 | .9403 |
| Regime and cloud interaction | .8093 | .9325 |
| Lift without regime | .7789 | .9503 |
| Regime plus split lift | .7730 | .9542 |

The split lift comparison against lift alone gave −.0059 and +.0039 respectively, with only two improved years in each region. The latter gain was smaller than the +.0139 contrast against the wind baseline. Sudetes balanced accuracy dropped from .855 to .849 relative to wind. No production change.

## Design and limitations

[Plan](design.md). See the [previous study](../advection/README.md) for labels and folds. We train only in Romania (C and P, 2021–23, excluding the test year and pair), evaluate A and S externally for 2021–24 and reproduce the 16 original dry_flow AUCs. Training-standardized class-balanced logistic regression C=1. Report equal-year means and 5000 paired UTC date bootstrap draws with fixed fits. This is retrospective with two screened external pairs.

We approximate Fr = |U normal| / (N H). The wind is ERA5 at lower station height, not measured upstream. The normal is the dominant gradient axis of the Copernicus 90 m surface after 400 m Gaussian smoothing in a 6 km disk around the upper station. H is center elevation minus the 20th percentile elevation in the upwind 22.5 degree sector at 3–6 km. Bulk dry N squared is g/Tmean times (vertical temperature gradient in K/m + g/1004), using ERA5 at both heights. This does not resolve moist stability, thin layers or actual trajectories. See [mountain Fr convention](https://journals.ametsoc.org/view/journals/mwre/152/2/MWR-D-23-0170.1.xml).

Fr below one is blocking-favorable, otherwise crossing-favorable. Nonpositive N squared, nonpositive relief and calm lower wind are unknown. Only 10 of 452 Romanian training reports were crossing-favorable, all from C. In A and S the counts were 4/247 and 27/200. These are proxies, not observed blocking events. The unknown category is separate. Main adds indicators and cloud-contrast interactions. Split also adds uplift and humidity-weighted uplift and their interactions with the crossing indicator. Continuous uses log(1+Fr) with cloud interaction. Check support.csv before interpreting alternate thresholds, pair elevation difference, 3 and 10 km radii, along-ridge control and two-height mean velocity (layer, retaining lower wind for relief). Restricted fits use only classified samples or reports with codes at both stations.

Restore the [humidity study inputs](../humidity/README.md) and dependencies. Run python evaluate.py in this directory with NumPy, pandas and scikit-learn. The [geometry job](https://github.com/zuizui0223/kiri/actions/runs/50025200829) verifies source DEM checksums. Data are derived from NOAA ISD, Copernicus DEM and modified Copernicus ERA5 via ARCO.
