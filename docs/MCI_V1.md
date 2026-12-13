# KIRI-MCI v1 — global mountain cloud-immersion normals, 1991–2020, 3 arcsec

Product branch `product/mountain-immersion-v1`. Built on the kiri global tile, DEM and ERA5 model-level code; the analysis branches (fog-probability, inverse-sdm, physics-ml) are untouched.

## What it estimates
**Cloud-immersion frequency (CIF):** the fraction of hours in which cloud is present at the height of the ground surface at a 3″ (~90 m) pixel. The ground surface is the Copernicus GLO-90 DSM, i.e. canopy top where there is forest, which is the surface that intercepts cloud water.

CIF(p, m) = mean over sampled hours t in month m of CF(x_p, z_p, t).
- CF is the ERA5 model-level `fraction_of_cloud_cover` at absolute geopotential height z_p.
- It is interpolated linearly in height on a 50 m grid and bilinearly between the four surrounding 0.25° ERA5 columns.
- Read as the probability that a random point at that height in the cell is inside cloud.

Pixels above the uppermost level read (ERA5 L88, roughly 6 km above model ground) are unresolved (NaN). Pixels below the lowest model level take the lowest-level value. A support band records how often that substitution happened, because valley radiation fog below the model ground is not represented.

## Why it differs from existing layers
| Dataset | What it measures | Time of day | Grid | Period |
|---|---|---|---|---|
| EarthEnv cloud (Wilson & Jetz 2016) | MODIS column cloud seen from above | ~10:30 and ~13:30 only | 30″ | 2000–2014 |
| CHELSA-BIOCLIM+ `clt`, `hurs` | Downscaled column cloud fraction and near-surface RH | Monthly means | 30″ | 1981–2010 |
| Regional MODIS ground-fog maps (e.g. Taiwan) | Daytime ground fog | Daytime | 1 km | Regional |
| **KIRI-MCI v1** | **Cloud at the ground surface** (ridge in cloud vs valley under cloud) | **All hours, day and night separately** | **3″** | **1991–2020** |

Biology-oriented layers:
- **Dry-hour CIF:** immersion in hours without precipitation (≥0.1 mm h⁻¹), i.e. potential fog-water input when there is no rain.
- **Day and night CIF.**
- **Decadal change:** 2011–2020 minus 1991–2000, which tests cloud-base lifting.
- **Mountain class:** Kapos et al. (2000) K1–K6, from the DEM itself.

## Sampling (fixed before any outcome)
- 1991–2020, every month, 4 days per month, 8 UTC hours per day (00–21 by 3 h): 11,520 hours in total.
- Day offset rotates: day₀ = 1 + (3·(12·year + month) mod 7), then +7, +14, +21.
- Day or night is set by astronomical solar elevation at the column centre (>0° is day).
- Accumulation is partitioned as month × decade (36 jobs). Each job writes ragged per-column sums only on the 50 m heights spanned by the DSM in that column's bilinear support box (±0.25°).

## Calibration and validation (Phase C)
- **Targets:** hourly ISD/GHCNh observations 1991–2020 at stations ≥500 m that sit on mountain terrain. The label is visibility <1 km with no precipitation-only obscuration, i.e. in-cloud at the station.
- **Calibration:** isotonic/logistic mapping from raw CF at station height plus height above the ERA5 surface. The pilot uses a leave-mountain-region-out design, kept separate from the analysis branches' frozen station rosters.
- **Accuracy claim:** station monthly immersion frequency compared against EarthEnv, CHELSA `clt`/`hurs` and ERA5 lowest-level cloud, using identical stations and folds.
- **Ecological benchmark (Phase D):** predictive gain for cloud-forest indicator taxa beyond CHELSA bioclim and EarthEnv.

## Phases
- 0: ARCO probe (chunking, years, read time).
- A: accumulation.
- B: tile rendering (pilot tiles first).
- C: station calibration.
- D: ecological benchmark.
- Release: COG uint8 (scale 0.005, 255 = nodata), STAC and Zenodo.

## Pilot tiles (known cloud belts)
| Tile | What it should show |
|---|---|
| Tenerife | Laurel cloud belt on the windward north, ~600–1500 m |
| Maui | Trade-wind inversion: wet windward belt, dry summit |
| Monteverde | Continental-divide cloud forest |
| Säntis/Alps | Mountain stations |
| Taiwan | Montane cloud-forest belt ~1500–2500 m |
| Kilimanjaro | Montane forest belt |
| Yakushima, Sado | Japanese cases |

## Limitations
- ERA5 cloud fraction is grid-mean cloud. Sub-grid orographic cap clouds and valley radiation fog are under-resolved until Phase C calibration.
- `fraction_of_cloud_cover` includes ice cloud.
- The DSM is not bare earth.
- 3″ is the output grid, not the atmospheric support.
