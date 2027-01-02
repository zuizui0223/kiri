# RF72 / RF72B — multiscale surface-fog regime and independent highland check

2027-01-02 JST. Research branch only. Published RealFog Japan v1.2 and RF63 remain fixed.

## Reproducible execution

- RF72 preparation, observation screen and 24 weather shards: https://github.com/zuizui0223/kiri/actions/runs/53252693243
- All 24 weather shards succeeded. The score step failed from a duplicate merged column name; fixed by renaming the refitted geometry arm. RF72B reused the original downloaded shards, not new observations or a modified calibration target.
- Recovery and independent Sugadaira test: https://github.com/zuizui0223/kiri/actions/runs/53253237211
- Recovered RF72 artifact: `rf72-recovered-results`; 22,800 weather rows, 190 groups; prediction SHA256 `387aa5ba69b9d45c190abe798fee57eeeb7f724b3b1acd7231180d0bb28b1683`.
- 108 protected camera group values unchanged. No released raster altered. Groupwise held-region exclusion plus 80 km buffer. Yashima held out of fit but previously observed, i.e. retrospective model comparison.
- Model features: 90 m DEM flatness at 500 m, relief and depth at 2/5 km, directional closure, overnight saturation persistence, dawn cooling, shallow cloud contact and separate cold-pool prior; proxies rather than measured cold-air circulation.

## Main evaluation (MAE, percentage points)

| Cohort (fit panel) | v1.2 | RF57 | RF63 | RF70 | geometry refit | multiscale geometry | pool persistence | two-regime gate | shallow prior 100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 camera mountain regions (camera only) |9.228|4.930|4.522|3.877|4.240|4.235|4.392|4.348|10.680|
| Rausu (camera + lowvis) |12.652|NA|NA|NA|8.676|8.351|8.984|8.327|16.884|
| 6 stations, lowvis (camera + lowvis) |1.388|1.941|1.780|NA|1.146|1.281|1.478|1.251|2.916|
| Yashima, warm glyph target (camera + lowvis) |16.000|22.960|21.668|22.960|22.960|22.960|21.042|21.608|13.034|

Numerically smallest geometry-only or bias arms often closely tie the multiscale arms. No single RF72 arm beats the best existing alternatives everywhere. Fixed shallow addition helps Yashima (pool-only prior MAE 13.860; shallow prior 13.034 versus RF71 shallow25 15.296), but worsens the 4 mountain and station panels. Rausu improvement is modest over RF72 multiscale geometry (8.351 vs 8.327), and RF70 remains strongest on its original four-region panel. Learned persistence adds no robust improvement over geometry or simpler features. This is a conditional diagnostic, not a production-release decision.

## Independent literature endpoint: Sugadaira

Yang & Ueno (2022), https://doi.org/10.5026/jgeography.131.393 — 2010-11 to 2020-10 automatic present-weather sensor, WMO code 30, annual dry fog occurrence 2.26% (visibility below 1 km without precipitation). Site 36°31′25″N, 138°20′52″E, 1320 m (Sugadaira Research Station, University of Tsukuba); DEM center 1326.34 m and v1.2 method 1. Data source available for published aggregate, not raw time series; no fabricated hourly labels.

RF72B held entire site out and excluded training groups within 80 km (3 camera-only or 6 mixed regions); 360 weather rows. Predictions frozen before scoring (SHA256 `3a37520c57e7b5e76d1c29bc8b62d6896b7fe8b1c61071baa051504191a32a57`). Warm 09/12/15 total-fog correction is projected to the annual dry endpoint using fixed v1.2 dry/total fractions; other hours and cold season remain unchanged. Therefore the annual estimate is a diagnostic with 1991–2020 vs 2010–2020 period mismatch.

| Arm | Annual dry estimate (%) | MAE (pp) |
|---|---:|---:|
| v1.2 |2.820|0.560|
| Bias / geometry / multiscale / full persistence fit (camera only; tie) |2.715|0.455|
| Two-regime gate |2.779|0.519|
| Pool prior 25% |2.844|0.584|
| Pool prior 100% |2.915|0.655|
| Shallow prior 100% |2.925|0.665|

Positive shallow additions cannot simply be exported from Yashima to all highlands. The fitted prediction is almost identical across feature arms; adding the physical predictors has not demonstrated an independent incremental gain at Sugadaira, and annual dry frequency alone cannot identify the diurnal mechanism.

## Additional evidence acquisition

- Fujioka & Sugimoto, Yatsugatake foothill IoT camera study: https://koara.lib.keio.ac.jp/xoonips/modules/xoonips/download.php/AN10079809-20221030-0001.pdf?file_id=168808 . 175 of 366 days had fog; this is daily occurrence, NOT hourly fog prevalence. Do not pool it into the same label.
- NOAA ISD inventory: thirteen candidate stations screened (elevation ≥550 m, ≥10 years coverage). Tsurugisan and Sefurisan were novel unprotected-product candidates but reported coordinates disagreed with DEM by ~258 and ~136 m; rejected in RF72. New RF72 ground-truth count 0.
- RF72B station archive audit: Tsurugisan 1981–1990 May–October 09/15 JST low visibility 3,570 observations (mean monthly-year ratio 37.00%), saturation plus low visibility 3,540 (36.29%). Sefurisan and Tsukuba archival files returned no usable site-matched endpoint records. The historical Tsurugisan data were NOT used to select the RF72 model.
- JMA historical station metadata: https://www.data.jma.go.jp/stats/data/mdrr/chiten/meta/smaster.index.zip , station 894. Published 1944.8 m, near summit (https://nlftp.mlit.go.jp/kokjo/tochimizu/F6/MAP/608099.pdf#page=19). NOAA position and an additional publication's coordinates differ; RF73 compares them as predetermined coordinates and only scores if the JMA primary point passes the elevation and protected-product checks: https://github.com/zuizui0223/kiri/actions/runs/53253505542 . No choosing a location to minimize fog error. Historic low visibility is a proxy, and 1981–1990 predates the map normal; the historical ERA5 sensitivity is not a matched-period reconstruction.

## Decision

Maintain published v1.2 and RF63, and RF70's established mountain result. No release change. Pursue a physically justified, externally validated conditional surface-fog correction with distinct lower-fog highlands and high-fog wetland conditions. Additional true hourly fog/visibility from currently unrepresented mountain regions is the highest value next step. No model trained or selected using biological occurrences in these stages.

### RF73 preparation update

The independently specified JMA historical coordinate (33.853333°, 134.096667°) passed the fixed gate, DEM90 center 1883.21 m vs station 1944.8 m (difference 61.59 m), method 1, 167.36 km from nearest protected camera. NOAA reported coordinate difference 257.30 m; 2017 paper coordinate difference 202.16 m; both rejected rather than choosing based on observed fog. At the accepted JMA coordinate the warm v1.2 09/15 values are 34.01%/36.52%, versus historical lowvis 37.53%/36.47%. This is a cross-period, not exact-period, comparison. RF73 weather shards launched for both 1981–1990 and 1991–2020.
