# Sources and attribution

Kiri RealFog Japan v1.3-rc2 — zuizui0223, CC BY 4.0. Modelled values; no station records or reanalysis fields are distributed. The providers do not endorse these estimates.

- **ERA5**: Hersbach et al. (2020), https://doi.org/10.1002/qj.3803. Contains modified Copernicus Climate Change Service information; neither the European Commission nor ECMWF is responsible for any use of it. Read through ARCO-ERA5, https://github.com/google-research/arco-era5
- **Copernicus DEM GLO-90**: produced using Copernicus WorldDEM-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA; all rights reserved.
- **NOAA NCEI Integrated Surface Database / Global Hourly**: visibility and weather reports for fitting and checking. https://registry.opendata.aws/noaa-isd/
- **Central Weather Administration, Taiwan (CODiS)**: visibility and rain at five mountain stations for fitting and checking. https://codis.cwa.gov.tw/
- **Natural Earth**: land mask, public domain. https://www.naturalearthdata.com/

Added in v1.2 (Yakushima and the photographed slopes):

- **JMA MSM** (5 km and pressure levels), read from Open-Meteo, CC BY 4.0. https://open-meteo.com/ — based on numerical weather prediction data of the Japan Meteorological Agency, processed.
- **Himawari-9** full-disk imagery, Japan Meteorological Agency, through NOAA Open Data. https://registry.opendata.aws/noaa-himawari/
- **Photographs**: 「インターネット自然研究所」（環境省生物多様性センター）を加工して作成. https://www.sizenken.biodic.go.jp/ 公共データ利用規約（第1.0版）。環境省がこのデータを作成・保証したものではありません。写真そのものは入っていません。
- **Elevation tiles**: 国土地理院「地理院タイル（標高タイル）」を加工. https://maps.gsi.go.jp/development/ichiran.html
- **Image model used to read the photographs**: DINOv2 ViT-S/14, Meta AI, Apache License 2.0. https://github.com/facebookresearch/dinov2

Added in v1.3-rc2: visibility reports of the stations of Unzen, Aso and Ibuki (NOAA ISD, above) also set the level of the map within 5 km of them; no station values are distributed.

Added in v1.3-rc2 (published values only, no data files): fog frequency of Mt. Akagi, 2009–2016 (Umeda et al., Gunma Prefecture, https://www.pref.gunma.jp/uploaded/attachment/44894.pdf) and 1994–1998 (doctoral dissertation, Yokohama National University, https://ynu.repo.nii.ac.jp/record/4874/) set the level of the map near the station. For the ranges: Tanzawa Oyama (Waseda University dissertation, https://waseda.repo.nii.ac.jp/record/2002460/), Rokko (Osaka University dissertation, https://ir.library.osaka-u.ac.jp/repo/ouka/all/2254/), Yashima wetland weather sheets (https://nature2.jp/marsh/weather/), Sugadaira (Yang and Ueno 2022, https://doi.org/10.5026/jgeography.131.393).
