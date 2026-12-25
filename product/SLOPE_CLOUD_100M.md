# kiri slope cloud v1：日本の朝10時半の低い雲の頻度 100 m（5〜10月）
ひまわり9号（約2.5 kmの平均）に、地形（GLO-30）とSentinel-2から推定した細かい差を足したもの。Landsatを正解に学習。霧の頻度ではありません。標高200 m以上を含む0.5°区画の陸。EPSG:4326、0.001°、COG。
|ファイル|内容|
|---|---|
|kiri_slope_cloud_v1_japan_100m.tif|uint16、×0.0001、欠測65535。1 warm_1030（使う層）、2 日中平均（10:30と同じ細かい差を仮定。検証で支持されず、非推奨）|
|kiri_slope_cloud_v1_equal_elevation_difference_100m.tif|同じ標高のまわりとの差（int16、×0.0001、欠測−32768、200 m以上）。帯は上と同じ|
|kiri_slope_cloud_v1_quality_100m.tif|1 森林（検証した方法）、2 ほかの土地（未検証）、0 値なし|
検証と注意：docs/FINE_JAPAN_RESULTS.md。季節・時刻・風向き別は500 m版（v0）を使う。出典：Himawari-9（気象庁、NOAA Open Data経由）、Contains modified Copernicus Sentinel data、Landsat 8/9（USGS）、Copernicus DEM GLO-30、ESA WorldCover 2021、Natural Earth。開発時の比較に国土地理院 標高タイル。
