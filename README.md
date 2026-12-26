# kiri
**日本の山の斜面に、昼に低い雲がかかる頻度の地図（500 m・100 m）**
Maps of daytime low-cloud frequency on the mountain slopes of Japan (500 m and 100 m)

> **霧のデータではありません。** 雲が地面に触れているかは区別していません。
> **This is not a fog dataset.** It does not tell whether a cloud touches the ground.

![低い雲の頻度と、同じ標高の土地との差 / Low-cloud frequency and the difference from land at the same elevation](docs/img/slope_cloud_v1.2.png)

## ダウンロード / Download
**[slope cloud V1.2](https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.2)**（ZIP、約153 MB、GeoTIFF、CC BY 4.0）

V1とV1.1には、雲の位置に数百 mのずれがあります。**V1.2を使ってください。**
V1 and V1.1 have clouds displaced by several hundred metres. **Please use V1.2.**

## 中身 / Contents
- `kiri_slope_cloud_500m.tif`：頻度16層（5〜10月、季節、時刻、風向き別など）。主な層は `warm`（5〜10月）
- `kiri_slope_cloud_500m_equal_elevation_difference.tif`：まわりの同じ標高の土地との差。生物の分布と雲の関係を、標高と分けて調べるための層
- `kiri_slope_cloud_100m.tif`：朝10:30の頻度。ひまわりの平均に、地形とSentinel-2から推定した細かい差を足したもの
- 品質の層、検証の表、PythonとRの読み込み例

```python
import rasterio
with rasterio.open("kiri_slope_cloud_500m.tif") as d:
    v = next(d.sample([(138.727, 35.361)], indexes=1))[0] * 0.0001   # 0-1
```
```r
library(terra)
r <- rast("kiri_slope_cloud_500m.tif")["warm"]   # 0-1, scale applied by terra
```

## 精度と限界 / Accuracy and limits
- ひまわり8号・9号の画像（2020年8月〜2026年11月、8:00・10:30・12:00・15:00）から作りました。昼だけで、平年値ではありません。
- 500 m版は、山の74区画（緯度経度1°）のうち72区画で検証に合格しました。確かめられた細かさは約2.5 kmです。拡大すると約2 kmの格子模様が見える所がありますが、実際の雲の模様ではありません。
- 雲は、まだ北へ約500 mずれて写っている可能性があります。1画素ではなく、まわりの数画素の平均を使うと安全です。
- 検証は10:30だけです。100 m版の検証は森林だけです。
- 5〜10月は観測の約半分が上空の雲に隠れるため、値は実際より小さめです（`warm_corrected` は隠れた時刻を除いた値）。

Made from Himawari-8/9 images (August 2020 – November 2026; 08:00, 10:30, 12:00 and 15:00 JST). The 500 m product passed validation in 72 of 74 one-degree mountain cells; its effective detail is about 2.5 km, and a faint ~2 km grid pattern visible in places is not real cloud structure. Clouds may still appear about 500 m too far north. Accuracy was tested at 10:30 only, and in forest only for the 100 m product. Details are in the README of the ZIP.

## 手法と検証の記録 / Methods and validation records
- [V1.2：位置と視差の補正](docs/SLOPE_V12_FULL_RESULTS.md)、[補正の比較](docs/SLOPE_V12_CONTROLS_RESULTS.md)
- [500 m版](docs/SLOPE_JAPAN_RESULTS.md)、[長期版](docs/SLOPE_V1_RESULTS.md)、[100 m版](docs/FINE_JAPAN_RESULTS.md)
- [東アジアの霧データ（NJIAS）との比較](docs/NJIAS_COMPARE_RESULTS.md)
- [植物との関係](docs/PLANT_SCREEN2_RESULTS.md)

## 引用 / Citation
> zuizui0223 (2026) kiri slope cloud V1.2: daytime low-cloud frequency on the mountain slopes of Japan (500 m and 100 m). https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.2

データはCC BY 4.0です。ZIPの中の `ATTRIBUTION.md`（ひまわり、Sentinel-2、Landsat、Copernicus DEM、ERA5、ESA WorldCoverの出典）を必ず残してください。
