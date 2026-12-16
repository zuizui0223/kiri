# Kiri　雲水の蒸発と再形成

2020年2月と7月の各1〜7日 UTC。N30E130が屋久島、N38E138が佐渡北部です。
気象はERA5からの補間値、地形はCopernicus GLO-90。3秒角は地形の表示間隔です。

地図の index.csv に定義と単位があります。1指標ごとに分けたCloud Optimized GeoTIFFをQGIS等に読み込めます。EPSG:4326、欠測−9999、0は有効値です。
1. ridge は風上の途中だけで平衡の飽和高度に達する時点。extra_m は最後にその高度を下回ってから液水が消失するか対象地点に達するまでの平均水平距離です。fraction_001 は途中のみの時点のうち、液水が0.01 g/kg乾燥空気以上届く割合です。
2. net_end001 は終点が平衡の飽和高度以上かつ液水が基準以上の時点。reformed_share はそのうち液水が一度基準以上になり、完全に消えた区間が100 m以上続き、再び基準を満たした割合です。
3. 各割合は0〜1の値で、上の2つは分母が異なります。地図表示では対応する分母5未満を除外する設定を推奨します。

地上100 m、風上5 km、雲粒数1億個/kg、経路上で風が一定の理想化した液相モデル。氷相、流線の迂回や混合、沈着、降水を考慮していません。特に2月の佐渡北部では氷相の影響に注意してください。実測の霧発生率や年平均の指標を意味しません。

Derived terrain products produced using Copernicus WorldDEM-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA. All rights reserved.
