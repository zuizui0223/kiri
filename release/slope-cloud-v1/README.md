> **[V1.2 をご利用ください / Use V1.2](https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.2)**  
> V1・V1.1には最大数百 m の位置ずれがあります。V1.2では衛星画像の位置と雲頂高度による視差を補正しました。  
> V1 and V1.1 can be displaced by several hundred metres. V1.2 corrects image registration and cloud-height parallax.

# kiri slope cloud V1
**Daytime low-cloud frequency on the mountain slopes of Japan (500 m and 100 m)**
日本の山の斜面に、昼に低い雲がかかる頻度（500 m・100 m）

> **This is not a fog dataset.** It does not tell whether a cloud touches the ground.
> **霧のデータではありません。** 雲が地面に触れているかは区別していません。

## 日本語
2023年8月〜2026年7月の3年間、毎日4回（日本時間 8:00、10:30、12:00、15:00）のひまわりの画像から、低い雲が見えた割合を求めました。標高の影響を除いた「同じ標高での差」も付けたので、生物の分布と雲の関係を、標高と分けて調べられます。

| ファイル | 格子 | 中身 |
|---|---|---|
| `kiri_slope_cloud_500m.tif` | 0.005° | 頻度15層（下の表） |
| `kiri_slope_cloud_500m_equal_elevation_difference.tif` | 0.005° | 5〜10月の頻度 − まわりの同じ標高の平均（標高200 m以上） |
| `kiri_slope_cloud_500m_quality.tif` | 0.005° | 1 検証（1 合格、2 未検証、3 不合格、0 標高200 m未満）、2 雪または欠測の月数、3 5〜10月の観測数÷10、4 標高÷20 |
| `kiri_slope_cloud_100m.tif` | 0.001° | 朝10:30の頻度（5〜10月） |
| `kiri_slope_cloud_100m_equal_elevation_difference.tif` | 0.001° | 上の頻度 − まわりの同じ標高の平均（標高200 m以上） |
| `kiri_slope_cloud_100m_quality.tif` | 0.001° | 1 森林（検証した方法）、2 ほかの土地（未検証）、0 値なし |

頻度と差は整数です。**0.0001を掛けると割合（0〜1）** になります（Rのterraは自動で掛けます）。座標はEPSG:4326です。

| 500 m版の層 | 意味 |
|---|---|
| warm | 5〜10月（**主な層**） |
| annual、MAM、JJA、SON、DJF | 年、季節（冬と春は雪のため参考値。annualとDJFは山の27%で欠測） |
| warm_0800、1030、1200、1500 | 5〜10月の時刻別 |
| wind_N、E、S、W | 5〜10月の風向き別（風が吹いてくる向き、850 hPa、3 m/s以上） |
| warm_high | 上空の雲で隠れた割合 |

**精度**
- 500 m版：山のある緯度経度1°の74区画のうち、67区画（91%）が合格しました。基準は、日付を2組に分けた相関が0.5以上で、Sentinel-2との相関の95%区間が0より上であることです。「同じ標高での差」の相関の中央値は、日付の2組で0.74、Sentinel-2と0.58でした。
- 100 m版：開発に使っていない4つの山の森林で、Landsatと比べました。周囲約2.5 kmとの差の相関は平均0.47（Landsatの雑音を補正すると0.83）で、標高だけの0.39、500 m版の0.28を上回りました。
- 表は `validation_*.csv` にあります。

**注意**
- 昼だけの3年分です。平年値ではありません。
- 値は実際より小さめです。5〜10月は観測の約48%が上空の雲で隠れ、「低い雲なし」と数えています。`warm / (1 - warm_high)` で補正した値を計算できます。
- 500 m版で確かめられた細かさは、九州の山で約2.5 kmです。
- 100 m版は直接の観測ではなく、ひまわりの約2.5 km平均に、地形とSentinel-2から推定した細かい差を足したものです。朝10:30だけに使ってください。
- 湖の上の値も含みます（500 m版）。
- 九州で学習したモデルでは、山の観測所の霧の時刻は当てられませんでした。

## English
Share of daytime observations with visible low cloud, from Himawari-9 images four times a day (08:00, 10:30, 12:00, 15:00 JST), August 2023 – July 2026. The "equal-elevation difference" layers subtract the mean of the surrounding land at the same elevation, so cloud and elevation can be separated in ecological analyses.

- **Values:** multiply by 0.0001 to get a fraction (terra in R does this by itself). Nodata: 65535 (frequency), −32768 (difference). EPSG:4326, Cloud Optimized GeoTIFF.
- **Main layer:** `warm` (May–October). Winter and spring layers are for reference only because of snow.
- **Quality:** use areas with check = 1 (500 m) or 1 = forest (100 m).
- **Accuracy (500 m):** 67 of 74 one-degree mountain cells (91%) passed: split-half correlation ≥ 0.5 and a positive 95% interval for the correlation with Sentinel-2. Median correlations of the equal-elevation difference: 0.74 (split halves) and 0.58 (Sentinel-2).
- **Accuracy (100 m):** in forests of four mountains never used in development, correlation with Landsat for differences within ~2.5 km averaged 0.47 (0.83 after correcting for Landsat noise), against 0.39 for elevation alone and 0.28 for the 500 m product.
- **Limits:** three years, daytime only. Low cloud hidden under high cloud (about 48% of May–October observations) is counted as absent; `warm / (1 - warm_high)` gives a corrected value. The effective detail of the 500 m product is about 2.5 km (tested in Kyushu). The 100 m product is an estimate that adds terrain- and Sentinel-2-based detail to the Himawari mean; use it for 10:30 only. Lakes are included in the 500 m product.

## Use / 使い方
`example.R` (terra), `example.py` (rasterio)

## License and citation / ライセンスと引用
CC BY 4.0. Keep the notices in `ATTRIBUTION.md`. 出典表記（`ATTRIBUTION.md`）を必ず残してください。

> zuizui0223 (2026) kiri slope cloud V1: daytime low-cloud frequency on the mountain slopes of Japan (500 m and 100 m). https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1

Methods and full results / 手法と全結果: https://github.com/zuizui0223/kiri/tree/analysis/kyushu-precision-20261221/docs (`SLOPE_JAPAN_*`, `FINE100_*`, `FINE_JAPAN_*`)

`validation_500m_cells.csv`: lat, lon = south-west corner of the 1° cell; n = pixels ≥ 200 m; f = mean `warm`; r2 = share of variance explained by elevation; sd = SD of the equal-elevation difference; t1 = split-half correlation; t2, t2lo = correlation with Sentinel-2 and its lower 95% limit; ok = passed; ns, ew = extra low cloud on windward slopes (north–south, east–west), percentage points.
