# Kiri optical pilot • 19 December 2026

Research branch only. No GEE, no new credentials, no edits to the MCI release. To rerun from public sources, change RUN_OPTICAL on this branch and push. The test.yml pipeline recreates ground, humid and pilot inputs, downloads point samples, and evaluates the results. evaluate.yml reuses a specified pair of Actions runs while their artifacts remain available.

## Observations

- Planetary Computer STAC collections sentinel-2-l2a (SCL 8/9; denominator 2–9) and landsat-c2-l2 (LC08/09 QA_PIXEL bit 3, excluding zero, fill, cirrus and snow). Cloud includes non-contact clouds. Thin cirrus and snow exclusions differ between sensors. No ERA5 layer screening. Shared classification errors remain possible.
- 2023–24, first three available dates per month per sensor at each grid centre, using the scene with largest bounding-box margin for duplicate dates. Require majority valid pixels per window and >80% site coverage. 49 × 49 samples spaced 0.004° around (120.81,23.51), (−16.55,28.35), (138.73,35.36). Windows are 5 × 5 SCL pixels and 3 × 3 QA pixels, approximately 100 and 90 m. Copernicus GLO-30 averaged over 3 × 3 pixels. This tests variation over >350 m spacing, not 90 m resolving power.
- cross.py averages matching calendar months equally, requires complete months, removes elevation-band means separately per sensor above 300 m (inclusive), and retains bands with at least five points. Pearson correlations describe spatial association. Removing one 0.032° block at a time checks influence, not statistical independence.
- NOAA global-hourly (ISD) at a broader set of sites. Median valid VIS per UTC hour, 09–11 UTC+8 Taiwan, UTC+9 Japan and UTC Tenerife. Not matched to exact overpass. Low visibility <1 km; fog flag additionally requires MW1 42–49 or FG/FZFG text. Reporting differs. Humid proxy uses dewpoint depression −0.5 to 1 °C, excluding reported precipitation via selected REM, MW1 or hourly AA flags. Unreported precipitation can remain. Missing weather codes do not mean clear weather.
- Station satellite windows sample the first available date per year-month per sensor. Average across available calendar months then across sensors equally. Require at least 12 valid dates per sensor, 20 observed months and 300 morning hours. No direct station matching within each small mountain grid. Separate regional ridge regressions (penalty 1, training-scale standardization, clipped to 0–100%), elevation alone versus adding satellite frequency. Leave one site out; additional approximate 75 km exclusion (91 km per longitude degree, 111 per latitude). Minimum eight stations. Paired error resampling fixes predictions and ignores spatial dependence and training uncertainty. Interpret descriptively.

## Results

| Site | Accepted dates S2 / L8–9 | Excluding shared dates r | S23 vs L24 | S24 vs L23 |
|---|---:|---:|---:|---:|
| Alishan | 72 / 53 | .726 | .512 | .606 |
| Teide | 66 / 56 | .590 | .375 | .270 |
| Fuji | 66 / 44 | .773 | .671 | .651 |

50 m bands. Fuji S24 vs L23 covers nine matching months. Satellite agreement above and below local elevation-band means does not diagnose ground contact.

Japan (12 stations ≥300 m) morning humid low-visibility RMSE was 0.674 percentage points with elevation and 0.680 with the two-sensor mean. Spearman declined from .737 to .715. Taiwan had only one ≥300 m station, outside Alishan. Tenerife had four stations total, two ≥300 m. Neither supports a mountain network comparison here. Do not apply these weights to the frozen product.

Runs: [grid](https://github.com/zuizui0223/kiri/actions/runs/50446263759), [ground](https://github.com/zuizui0223/kiri/actions/runs/50446353041), [station samples](https://github.com/zuizui0223/kiri/actions/runs/50446470920), [humidity](https://github.com/zuizui0223/kiri/actions/runs/50446564449), [evaluation](https://github.com/zuizui0223/kiri/actions/runs/50446735583). The original station run produced eight usable sample artifacts but its dependent evaluation lacked evaluate.py at checkout. The separate evaluation uses all 35 station files. The combined reproduction workflow now includes evaluation and has not itself been rerun end to end.

Sentinel-2 alone was an exploratory comparison. RMSE fell to 0.578 (rho .627), and from 0.673 to 0.571 with 75 km exclusion (rho .715 to .615). Paired 95% resampling ranges for the RMSE change were [−0.190, +0.008] and [−0.257, +0.069] percentage points. Both span zero. In metrics.csv z is elevation, S and L add the respective single sensor, both adds the mean, 75 denotes exclusion. In cross.csv distinct excludes shared dates.
