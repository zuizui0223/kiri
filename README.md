# kiri — mountain fog at multiple scales (v0.1)
Research goal: distinguish surface-contact fog from elevated low clouds, quantify occurrence, duration and conditional liquid-water path, and estimate calibrated fog probability. Start in Japan, especially mountainous Niigata and the central Honshu ranges; independent mountain observations are mandatory before transfer. No empirical performance or 20 m observation claim is made yet.

## Observation and inference layers
- Sentinel-2 Level-1C TOA (10 m visible/NIR, 20 m SWIR, 60 m cirrus). Do not cloud-mask the phenomenon of interest. Export per overpass, not a median composite. Daytime only. Landsat thermal information is complementary, not native 30 m thermal data.
- Himawari-8/9 AHI open HSD: 10-minute scans, nominal sub-satellite 0.5–2 km, coarser away from nadir. Read calibrated reflectances/brightness temperatures; daytime 3.9 μm includes solar signal. Correct parallax before pixel-level fusion.
- DEM: GSI 5/10 m where available (https://maps.gsi.go.jp/development/ichiran.html); SRTM 30 m is the preliminary export fallback. Derive multi-scale valley position, aspect, slope and exposure on a metric grid.
- Ground truth: independent visibility + fog weather codes, cloud base (ceilometer), mountain webcams and in-situ humidity/visibility. Visibility alone is not a reliable fog label; do not label unobserved mountain pixels clear. Aviation station transfer must be tested at mountains.
- Cloud top/base: top retrieval plus thickness/profile and uncertainty. AHI alone does not directly measure cloud base. Distinguish high-cloud obstruction from clear and from missing data.

## Implemented
1. `gee/s2_features.js`: per-overpass high-resolution TOA features, cloud/snow discrimination inputs, topography. Earth Engine authorization required.
2. `scripts/ahi_extract.py`: unsigned NOAA archive inventory/download + optional Satpy calibrated extraction on a metric grid. Initial sample date is a data-access test, NOT a verified fog event.
3. `kiri/core.py`: probabilistic terrain contact, conditional liquid-water path, bounded temporal exposure, area-conserving fine-grid allocation.
4. `scripts/fit_probability.py`: independent training/calibration/test tables with grouped leakage checks, metrics and probability outputs. Requires matched labelled observations; no dummy labels.
5. Tests of numerical invariants; synthetic only.

## Run
```sh
pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/ahi_extract.py --time 2024-06-01T00:00:00Z --out data/ahi
# optional actual calibrated extraction:
pip install 'satpy[ahi_hsd]' rasterio boto3 pyproj
python scripts/ahi_extract.py --time 2024-06-01T00:00:00Z --out data/ahi --extract
python scripts/fit_probability.py labelled.csv results --features btd_11_39,btd_11_12,elev_m,tpi_500m,rh,contact_score
```
AHI extraction needs bandwidth and disk. B03 is optional, and costly. Use GSI DEM instead of the GEE fallback for final fine mapping. Output grid spacing does not equal observational support.

## Frozen interpretation / next gates
- Fit direct P(surface fog | predictors) with terrain contact as a feature, not an uncalibrated product. Compare spectral-only, meteorology-only, and combined spatial/time-held-out baselines; require Brier skill and reliability across elevation, day/night, and independent mountain regions.
- The geometric contact probability is conditional on the assumed cloud layer and a shared uncertain vertical displacement, NOT calibrated surface-visibility probability.
- Derive expected fog-hours by summing probabilities × valid interval duration; report coverage and bounds for missing/obscured intervals; do not use Sentinel-2 overpass fraction as all-day frequency.
- Liquid-water path (LWP) from independent valid liquid-cloud optical thickness and effective radius is cloud-column water, not deposition or surface fog LWC. Do not invent optical thickness from reflectance alone. Estimate cloud immersion LWC only with thickness/profile and measurements; deposition needs wind and collection efficiency. Night-time LWP remains unavailable unless separately validated.
- Downscale only a calibrated coarse *area fraction*, not probability of any fog, conserving weighted coarse mass. Daytime S2 features can constrain same-time distribution; never carry clouds across dates as if stationary. 20–30 m outputs are modeled, with native support and uncertainty flags; prefer 100–250 m reporting until independently validated.
- Main test: valley vs slope vs ridge, elevation × windward exposure, season and hour. Cloud-type mechanisms are hypotheses to test, not labels inferred from topography alone.

Sources: https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_HARMONIZED ; https://registry.opendata.aws/noaa-himawari/ ; https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database ; https://doi.org/10.1016/j.rsase.2024.101203 ; https://doi.org/10.5194/nhess-21-1297-2021 .
