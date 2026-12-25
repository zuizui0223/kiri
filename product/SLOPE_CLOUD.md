# kiri slope cloud v0：日本の昼の低い雲の頻度 500 m
2023年8月〜2026年7月、毎日4回（日本時間 8:00・10:30・12:00・15:00）のひまわり9号の観測から計算。霧の頻度ではありません。EPSG:4326、0.005°、COG。
|ファイル|内容|
|---|---|
|kiri_slope_cloud_v0_japan_500m.tif|頻度15帯（uint16、×0.0001、欠測65535）：warm（5〜10月、主な層）、annual、MAM、JJA、SON、DJF、warm_0800・1030・1200・1500、wind_N・E・S・W（5〜10月、850 hPaの風が吹いてくる向き、3 m/s以上）、warm_high（上空の雲で隠れた割合）|
|kiri_slope_cloud_v0_equal_elevation_difference.tif|同じ標高のまわりとの差（int16、×0.0001、欠測−32768、標高200 m以上）|
|kiri_slope_cloud_v0_quality.tif|1 区画の検証（1 合格、2 未検証、3 不合格、0 は200 m未満）、2 雪または欠測の月数、3 暖候期の観測数÷10、4 標高÷20|
検証と注意：docs/SLOPE_JAPAN_RESULTS.md。出典：Himawari-9（気象庁、NOAA Open Data経由）、ERA5（Copernicus/ECMWF）、Copernicus DEM GLO-90、Natural Earth。比較に Copernicus Sentinel-2。
