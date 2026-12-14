# KIRI-MCI v1 — mountain cloud-immersion product under development

**最新の検証結果： [Brocken外部地点と観測ラベルの成立条件の診断](MCI_DWD_TRANSFER.md)**

Brocken2020年の306時刻では、低視程のAUCは補正なしERA5で0.935だったが、平均確率14.99%は観測33.33%より低かった。
視程記録を広く使って学習件数を690件から2,742件へ増やしても、固定した熱力学補正の外部確率誤差は改善しなかった。
全時間の観測と固定時刻の頻度にも差があり、この較正を全球に適用した製品の公開条件は満たしていない。

前段： [独立地点への移転検証と観測系列監査](MCI_INDEPENDENT_OBSERVATION_RESULTS.md)

Zeppelinの主評価2017年では、既存の較正は補正なしERA5の確率精度を上回らなかった。観測系列に関する除外感度が大きく、全球の較正済み製品の公開条件は満たしていない。

前段の4年比較： [熱力学補正の地域・年代移転検証](MCI_THERMODYNAMIC_TRANSFER_RESULTS.md)

前段の結果： [MCI_PHASE_C_RESULTS.md](MCI_PHASE_C_RESULTS.md)


Product branch: `product/mountain-immersion-v1`. The intended release is a global mountain climatology on a 3 arcsec grid for 1991–2020. **A validated MCI product has not yet been released.** The completed map pilot covers eight tiles for 2011–2020 and contains uncalibrated ERA5 cloud-fraction proxies. Phase C now tests station observations and regional transfer; see [MCI_PHASE_C.md](MCI_PHASE_C.md).

## Target and present estimator

The target MCI is the fraction of time that cloud droplets or ice are present at a specified local surface height, reported by month and day/night. Meteorological fog defined using visibility is a proxy for this target, not an identical observation of canopy immersion.

The current raw estimator is:

`raw_cf(p, m) = mean over sampled times t of ERA5_CF(x_p, z_p, t)`.

- `fraction_of_cloud_cover` is the fraction of a model grid box covered by cloud; it includes liquid and ice cloud. It is not an already calibrated point-level immersion probability.
- Model levels 88–137 are read. Cloud fraction is interpolated vertically on a 50 m height grid and between four surrounding 0.25 degree regridded ERA5 columns.
- ERA5's native atmospheric resolution is approximately 31 km. A 3 arcsec output grid (about 90 m north–south) does not establish 90 m effective atmospheric resolution.
- Copernicus GLO-90 is a DSM, including vegetation and structures, primarily acquired in 2011–2015. Its height is a fixed surface reference; it is not a time-varying reconstruction of 1991–2020 canopy height or a guaranteed exact canopy-top measurement.
- Heights above the highest sampled atmospheric level are unsupported. Heights below the lowest sampled atmospheric level use that level with an explicit substitution flag. This is distinct from height below the actual ERA5 model surface.

Calibration must be applied to contemporaneous features first, followed by temporal averaging. Passing monthly mean cloud fraction through a nonlinear hourly calibrator would estimate a different quantity.

## Comparison with existing data

| Data | Relevant information | Limitation for this target |
|---|---|---|
| EarthEnv MODIS cloud frequency | Approximately 1 km daytime cloud detection, February 2000–March 2014, near the Terra/Aqua daytime overpasses | Column cloud detection does not by itself establish contact with local ground; its period and sampling must be matched when comparing |
| CHELSA-BIOCLIM+ cloud and humidity | Cloud area fraction `clt` V2.1 is a 1.5 arcmin product (approximately 3 km at the equator), an exception to the usual 30 arcsec CHELSA grid; monthly near-surface humidity is a different variable. Its method already uses vertical ERA5 cloud information and terrain/wind exposure. | The acquired native `clt` rasters confirm the coarser grid. Whole-column cloud cover is not hourly local immersion; novel use of ERA5 plus terrain cannot be claimed on its own. |
| MCI development target | Local surface contact, monthly day/night frequencies and support diagnostics | Requires direct/defensible labels and successful geographic transfer; superiority over the above products is not yet demonstrated |

The Phase C pilot compares lowest-level ERA5 CF, height-interpolated raw CF and prespecified logistic calibrators on identical supported station reports. The completed thermodynamic extension adds temperature, humidity, condensate and pressure vertical velocity, and tests frozen candidates against withheld regions and years on common ground/feature support. [External-product point acquisition](mci_external_baselines/README.md) now includes 12 author-archived MODIS monthly climatology rasters and 48 CHELSA monthly rasters at the 17 frozen stations. Acquisition alone is not a matched performance comparison; no MODIS predictor or direct canopy-immersion validation series has been added.

The [independent-observation extension](MCI_INDEPENDENT_OBSERVATIONS.md) keeps the original training years and candidate models fixed, adds a previously unused Zeppelin site, and audits Swiss official daily fog records against the existing report archive. The Zeppelin release contains selected visibility/inlet-state scans; it is not continuous particle-based clear/cloud truth. This evaluation remains separate from a validated 1991–2020 forest climatology.

The [Brocken extension](MCI_DWD_TRANSFER.md) additionally compares confirmed-fog and measured-low-visibility training endpoints at a new site in2020, preserving source quality and dated instrument-height limits. Expanding the training set did not improve the prespecified thermodynamic calibration. Its [monthly-product comparison](mci_dwd_baselines/README.md) includes exact2020 CHELSA clt from the current EnviDat686 distribution and the earlier EarthEnv author archive. These monthly whole-column proxies are not equivalent hourly surface-immersion probabilities; the probability-error ranking changes with observation ascertainment, and no global product superiority is established.

## Planned layers and precise meanings

- Monthly all-hour, daytime and night-time MCI probabilities; raw pilot layers retain `cif_*` filenames for compatibility but are tagged **raw CF proxy, uncalibrated**.
- Cloud during non-raining hours: the current raw `dry_*` statistic is the joint quantity `mean(CF × I(precip < 0.1 mm/h))` over all sampled hours. It is not `P(cloud | dry)`. Neither statistic measures fog-water deposition or water volume.
- 2011–2020 minus 1991–2000 MCI: an intended change in frequency, **not an identified change in cloud-base height**. This requires a stable observation/estimation process and separate temporal validation; the Phase C two-year pilot does not estimate it.
- Terrain class and support bands, including `below_lowest_level_share`, observation availability, interpolation support and extrapolation flags. `below_model_share` remains a legacy alias for the lowest-level substitution share; do not interpret it as actual model-surface intersection.

## Fixed temporal sample

For the proposed 1991–2020 run, four days per month × eight UTC times per day (00–21 at 3 h intervals) gives **11,520 sampled times**, not every hour of the 30-year period.

The first day rotates by `1 + (3 × (12 × year + month) mod 7)`; the other days are +7, +14 and +21. The raw mapping path assigns daylight from solar elevation at the column centre. The station pilot uses nominal station-slot solar elevation and preserves the actual report time and its daylight classification as audit fields.

Annual raw day/night means use month length × sampled day/night share. The present code uses non-leap month lengths. A zero-duration daylight or darkness stratum is not treated as a failed all-hour climatology; genuine missing positive-weight strata remain missing. Monthly day/night layers are emitted separately.

Accumulation is partitioned by month. Incomplete requested reads or incomplete valid-column counts fail by default. `--allow-partial` must be supplied explicitly for exploratory accumulation/rendering; the metadata and raster tags still identify incomplete support. The saved array time axis alone is not evidence of data availability.

## Calibration and release gates

The implemented Phase C protocol is documented in [MCI_PHASE_C.md](MCI_PHASE_C.md). It uses metadata-selected mountain stations, routine reports, explicit unknown labels, a fixed 1995/2015 sample, contemporaneous ERA5 winds and actual model orography, and leave-one-region-out evaluation.

The [thermodynamic transfer extension](MCI_THERMODYNAMIC_TRANSFER.md) freezes
2005/2018 as withheld years, retains the original station selection, adds
model-level thermodynamics and a training-only prevalence baseline, and uses
nested geographic selection for shallow boosting. The independent
[station-history audit](MCI_OBSERVATION_SOURCE_AUDIT.md) preserves unresolved
coordinate/height discrepancies; current coordinates do not overwrite history.

The [completed transfer results](MCI_THERMODYNAMIC_TRANSFER_RESULTS.md) show
additional probability skill from thermodynamic logistic calibration on five
supported regions, with different behavior in the two withheld years. The
majority of known input labels cannot be used under the strict model-ground
rule, and full-calendar label availability remains low. This does not pass the
global-product gates below; no final model refit or calibrated map release was
performed.

Before any validated global MCI claim:

1. Establish adequate label ascertainment across seasons, day/night, climate regions and historical periods. Add independent cloud-immersion series, not only selected weather reports.
2. Evaluate probability and station-month-diel frequency errors with geographic separation. Compare with raw CF, simple calibrated baselines and the named external products on matched support and periods.
3. Demonstrate a terrain-related gain on independent local contrasts before claiming fine-scale effective resolution. A plausible-looking cloud belt is a diagnostic, not independent accuracy evidence.
4. Validate historical stability before reporting decadal change. Weather-code changes, missingness and observation-system changes must not become inferred climate changes.
5. Complete the global DSM support index, actual full-request coverage audit, resource estimate, output checks and uncertainty/support layers.

COG, STAC and archival distribution remain planned. Integer encoding must be appropriate to each layer: the present diagnostic COGs are float32; a future probability encoding may use uint8 with scale 0.005 and 255 as nodata. A signed change layer needs its own signed representation or explicit offset, and categorical terrain masks need an appropriate separate encoding and overview rule. Raw probability quantization does not demonstrate accuracy at that interval.

## Reproduction and sources

Install the tested MCI dependencies with `python -m pip install -r requirements-mci.txt`. The pinned xarray/Zarr pair avoids a reproduced incompatible-API failure. The independent-observation workflow adds `requirements-mci-external.txt` and constrains the original fitted-model environment using `docs/mci_transfer/ci_environment.txt`. Actions records the full installed environment as an artifact. Old full-period accumulation and transfer acquisition are manually dispatched; relevant product-branch changes still run regression tests. The new external-observation workflow runs its fixed pilot on changes to its own scripts or protocol.

- [ECMWF cloud fraction definition](https://codes.ecmwf.int/grib/param-db/248)
- [ERA5 complete dataset](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-complete?tab=overview)
- [Copernicus DEM product](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM)
- [EarthEnv cloud frequency paper](https://doi.org/10.1371/journal.pbio.1002415)
- [CHELSA-BIOCLIM+ methods, including the 1.5 arcmin cloud exception in section 2.2](https://essd.copernicus.org/articles/14/5573/2022/)
- [NOAA ISD format documentation](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf)
