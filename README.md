# kiri — mountain fog at multiple scales (v0.1)
The project aims to distinguish surface-contact fog from elevated low clouds, quantify occurrence, duration and conditional liquid-water path, and estimate calibrated fog probability. The initial focus is Japan, especially mountainous Niigata and the central Honshu ranges. The high-elevation station evaluation below tests fog discrimination. Map accuracy at 20 m and transfer to individual Japanese mountains still require independent observations.

## 山岳の雲水を地図と風向別に見る

- [観測された霧と風上地形の検証](lee_obs/README.md)　2019年の他地点で学習し、2023年と2021年の高標高観測所で判別・発生・継続を比較。[結果の図](docs/assets/Kiri_Observed_Fog.png) と [再計算手順](lee_obs/REPRODUCE.md) を収録。
- [風向を切り替える地図と断面](lee_cross/wind/README.md)　同じ山腹で16風向と湿度3条件を比較。[Kiri_Wind.zip](lee_cross/Kiri_Wind.zip?raw=true) にオフラインHTMLとGISデータを収録。
- [風上の尾根と谷の順番を変える実験](docs/LEE_ORDER.md)と[学習と異なる山域・年での再形成予測](docs/LEE_TRANSFER.md)。物理モデルの再形成判定を検証した。
- [地図と立体ビュー](lee/README.md)　屋久島と佐渡北部の2020年2月・7月各1〜7日。16指標を単一バンドのCOGで配布。[オフライン版を取得](https://github.com/zuizui0223/kiri/actions/runs/49681606330/artifacts/16946940991)
- [7月の2年比較と図](docs/LEE_CROSS_YEAR.md)　いったん消えた雲水が再び形成される割合を、標高・傾斜・斜面方位をそろえて比較。[同じ気象条件を与えた48通りの試験](docs/LEE_COMMON_AIR.md)と[入力・再計算手順](lee_cross/README.md)も収録。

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

## Terrain-relative product interface (research prototype)

The [mountain product interface](docs/MOUNTAIN_PRODUCT.md) turns explicitly supported time intervals into named indicators, one COG per indicator, a JSON point query, and a manifest with units and provenance. It reuses the existing exposure arithmetic. Bare-earth and DSM offsets remain distinct; raw geometric scores retain diagnostic names. Missing intervals remain in the requested period and are accompanied by missingness bounds. This export interface does not establish model calibration or an operational fog product.

```sh
python -m pip install -r requirements-product.txt
python -m scripts.export_fog_product --manifest input.json --out output/new_product --cog --point 20,35
# Explicitly synthetic example; --figure additionally requires matplotlib:
python -m examples.mountain_product_demo --out data/mountain_product_demo --cog --figure
```

The example exports outdoor heights of 0.2 m and 30 m over a hypothetical mountain. It is a demonstration of data semantics and output formats, not empirical mountain-fog validation. Continuous duration, visibility, liquid-water content and deposition require their own supported inputs and validation.

### Real mountain model outputs: 2011–2020

**Current version:** the [37-indicator mountain viewer v2](docs/MOUNTAIN_VIEWER_V2.md) integrates the cloud, static-terrain and support layers in one offline viewer and exports 74 COGs across two tiles. It corrects annual day/night aggregation by interpolating joint contributions and sampled stratum shares before pooling and conditioning. Other 18 cloud-product arrays and all 16 terrain arrays retain their values. See the [v2 verification receipt](docs/MOUNTAIN_VIEWER_V2_VERIFICATION.json) and the [audit of existing temporal observations and calibration](docs/MOUNTAIN_TEMPORAL_INPUT_AUDIT.md); calibration elsewhere in the project is not a validation of these Japanese DSM+0 m diagnostic maps. The following links retain the v1 history.

The [real-data product pilot](docs/MOUNTAIN_REAL_DATA.md) connects two archived MCI tiles (north Sado and the Yakushima area) to 21 named diagnostic layers each. A separate snapshot adapter preserves the meaning of model cloud fraction, monthly/day/night aggregation, lowest-level substitution, and DSM height. It does not pass sparse samples through the interval-hours accumulator.

The pilot checks all 3,840 scheduled timestamps against 12 monthly ledgers, replays 17 source bands at every finite-DSM pixel, and exports 42 COGs plus point queries and area-weighted mountain summaries. The source period is 2011–2020. Output-grid detail and numerical replay do not establish mountain-fog predictive accuracy. See the [verification receipt](docs/MOUNTAIN_REAL_DATA_VERIFICATION.json) for the exact evidence.

The [mountain terrain viewer and comparison](docs/MOUNTAIN_TERRAIN_VIEWER.md) adds a self-contained interactive 2.5D viewer, 16 terrain layers per tile, and a within-model height-standardization diagnostic. The viewer links 21 metric choices to real source pixels and their monthly curves. Terrain comparisons retain explicit spatial support and distinguish relative topographic position from absolute height; they do not infer a causal ridge or valley effect from the interpolated cloud field.
