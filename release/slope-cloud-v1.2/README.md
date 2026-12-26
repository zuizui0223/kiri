# kiri slope cloud V1.2
**Daytime low-cloud frequency on the mountain slopes of Japan (500 m and 100 m)**
日本の山の斜面に、昼に低い雲がかかる頻度（500 m・100 m）

> **This is not a fog dataset.** It does not tell whether a cloud touches the ground.
> **霧のデータではありません。** 雲が地面に触れているかは区別していません。

## 日本語
ひまわり8号（2020年8月〜2022年11月）と9号（2023年8月〜2026年11月）の画像（毎日4回、日本時間 8:00、10:30、12:00、15:00）から、低い雲が見えた割合を求めました。標高の影響を除いた「同じ標高での差」も付けたので、生物の分布と雲の関係を、標高と分けて調べられます。

| ファイル | 格子 | 中身 |
|---|---|---|
| `kiri_slope_cloud_500m.tif` | 0.005° | 頻度16層（下の表） |
| `kiri_slope_cloud_500m_equal_elevation_difference.tif` | 0.005° | 5〜10月の頻度 − まわりの同じ標高の平均（標高200 m以上） |
| `kiri_slope_cloud_500m_quality.tif` | 0.005° | 1 検証（1 合格、2 未検証、3 不合格、0 標高200 m未満）、2 雪または欠測の月数、3 5〜10月の観測数÷20、4 標高÷20 |
| `kiri_slope_cloud_100m.tif` | 0.001° | 朝10:30の頻度（5〜10月） |
| `kiri_slope_cloud_100m_equal_elevation_difference.tif` | 0.001° | 上の頻度 − まわりの同じ標高の平均（標高200 m以上） |
| `kiri_slope_cloud_100m_quality.tif` | 0.001° | 1 森林（検証した方法）、2 ほかの土地（未検証）、0 値なし |

頻度と差は整数です。**0.0001を掛けると割合（0〜1）** になります（Rのterraは自動で掛けます）。座標はEPSG:4326です。

| 500 m版の層 | 意味 |
|---|---|
| warm | 5〜10月（**主な層**） |
| annual、MAM、JJA、SON、DJF | 年、季節（冬と春は雪のため参考値。annualとDJFは山の26%で欠測） |
| warm_0800、1030、1200、1500 | 5〜10月の時刻別 |
| wind_N、E、S、W | 5〜10月の風向き別（風が吹いてくる向き、850 hPa、3 m/s以上） |
| warm_high | 上空の雲で隠れた割合 |
| warm_corrected | 5〜10月。上空の雲で隠れた時刻を除いて数えた頻度（値は大きくなるが、「同じ標高での差」の模様はwarmとほぼ同じ） |

**V1.1からの変更：雲の位置を直しました。V1・V1.1より、こちらを使ってください。**
- 画像の位置：V1・V1.1では、ひまわりの画像が地面に対して最大で数百 m（8号は平均で西へ約0.4 km、9号は朝に西・午後に東）ずれていました。雲のない地面の模様を使い、年月・衛星・時刻ごとに直しました。5・7・8・10月の画像で測り直すと、残りのずれの中央値は、どの衛星・時刻でも約20 m以内でした（冬は雪のため確かめていません）。
- 雲の高さによる見かけのずれ（視差）：衛星は南から斜めに見るため、雲は実際より北に写ります。雲頂高度を使って戻しました。V1・V1.1は地面の高さの分だけを直していました。
- 100 m版も、新しい500 m版から作り直しました。
- 頻度の平均はほとんど変わりません。変わるのは雲の多い場所の位置です。期間、時刻、雲の判定方法はV1.1と同じです。

**精度**
- 500 m版：山のある緯度経度1°の74区画のうち、72区画（97%）が合格しました。基準は、日付を2組に分けた相関が0.5以上で、Sentinel-2との相関の95%区間が0より上であることです。「同じ標高での差」の相関の中央値は、日付の2組で0.86、Sentinel-2と0.64（V1.1は0.58）、ひまわり8号の期間と9号の期間で0.80でした。森林の17の山域でLandsatと比べると、約5 kmの範囲の差の相関は平均0.42（V1.1は0.32）でした。
- 100 m版：開発に使っていない4つの山の森林で、Landsatと比べました。周囲約2.5 kmとの差の相関は平均0.48（Landsatの雑音を補正すると0.84）で、標高だけの0.39、500 m版の0.28を上回りました。V1からの改善はごくわずかです（4山のうち3つで上がり、1つで下がりました）。
- 表は `validation_*.csv` にあります。

**注意**
- 昼だけです。5〜7月は5年分、8〜10月は7年分で、平年値ではありません。2022年12月〜2023年7月は含みません。
- 値は実際より小さめです。5〜10月は観測の約50%が上空の雲で隠れ、「低い雲なし」と数えています。隠れた時刻を除いた値は `warm_corrected` にあります。
- 500 m版で確かめられた細かさは、九州の山で約2.5 kmです。
- 位置を直した後も、雲は北へ1画素（約500 m）ほどずれて写っている可能性があります（Sentinel-2との比較による。東西のずれはありません）。1画素の値ではなく、まわりの数画素の平均を使うと安全です。
- 検証は朝10:30だけです。ほかの時刻は、地面の位置だけを確かめています。
- 100 m版は直接の観測ではなく、ひまわりの約2.5 km平均に、地形とSentinel-2から推定した細かい差を足したものです。朝10:30だけに使ってください。
- 湖の上の値も含みます（500 m版）。
- 九州で学習したモデルでは、山の観測所の霧の時刻は当てられませんでした。

## English
Share of daytime observations with visible low cloud, from Himawari-8 (August 2020 – November 2022) and Himawari-9 (August 2023 – November 2026) images four times a day (08:00, 10:30, 12:00, 15:00 JST). The "equal-elevation difference" layers subtract the mean of the surrounding land at the same elevation, so cloud and elevation can be separated in ecological analyses.

- **Changes from V1.1: cloud positions are corrected. Please use this version instead of V1 and V1.1.** (1) The Himawari images were displaced on the ground by up to several hundred metres in V1 and V1.1 (Himawari-8 about 0.4 km west on average; Himawari-9 west in the morning and east in the afternoon). They are now corrected by month, satellite and hour from cloud-free ground patterns; when measured again in May, July, August and October, the median remaining shift was about 20 m or less for every satellite and hour (not checked in winter because of snow). (2) The apparent northward shift of clouds caused by their height (parallax) is corrected with cloud-top heights; earlier versions corrected only for terrain height. (3) The 100 m product is rebuilt from the new 500 m product. Mean frequencies hardly change; the places with more cloud move. Period, hours and cloud test are the same as in V1.1.
- **Values:** multiply by 0.0001 to get a fraction (terra in R does this by itself). Nodata: 65535 (frequency), −32768 (difference). EPSG:4326, Cloud Optimized GeoTIFF.
- **Main layer:** `warm` (May–October). Winter and spring layers are for reference only because of snow.
- **Quality:** use areas with check = 1 (500 m) or 1 = forest (100 m).
- **Accuracy (500 m):** 72 of 74 one-degree mountain cells (97%) passed: split-half correlation ≥ 0.5 and a positive 95% interval for the correlation with Sentinel-2. Median correlations of the equal-elevation difference: 0.86 (split halves), 0.64 (Sentinel-2; 0.58 in V1.1) and 0.80 (Himawari-8 years against Himawari-9 years). Against Landsat in the forests of 17 mountain areas, the mean correlation for differences within ~5 km is 0.42 (0.32 in V1.1).
- **Accuracy (100 m):** in forests of four mountains never used in development, correlation with Landsat for differences within ~2.5 km averaged 0.48 (0.84 after correcting for Landsat noise), against 0.39 for elevation alone and 0.28 for the 500 m product. The gain over V1 is very small (better on three mountains, worse on one).
- **Limits:** daytime only; five years for May–July and seven for August–October, not a climatological normal. Low cloud hidden under high cloud (about 50% of May–October observations) is counted as absent in all layers except `warm_corrected`, which leaves those times out. The effective detail of the 500 m product is about 2.5 km (tested in Kyushu). Clouds may still appear about one pixel (500 m) too far north, judging from Sentinel-2; no east-west shift remains. Averages over a few pixels are safer than single-pixel values. Accuracy was tested at 10:30 only. The 100 m product is an estimate that adds terrain- and Sentinel-2-based detail to the Himawari mean; use it for 10:30 only. Lakes are included in the 500 m product.

## Use / 使い方
`example.R` (terra), `example.py` (rasterio)

## License and citation / ライセンスと引用
CC BY 4.0. Keep the notices in `ATTRIBUTION.md`. 出典表記（`ATTRIBUTION.md`）を必ず残してください。

> zuizui0223 (2026) kiri slope cloud V1.2: daytime low-cloud frequency on the mountain slopes of Japan (500 m and 100 m). https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.2

Methods and full results / 手法と全結果: https://github.com/zuizui0223/kiri/tree/slope-cloud-v1.2/docs (`SLOPE_V12_FULL_*`, `SLOPE_JAPAN_*`, `SLOPE_V1_*`, `FINE100_*`, `FINE_JAPAN_*`)

`validation_500m_cells.csv`: lat, lon = south-west corner of the 1° cell; n = pixels ≥ 200 m; r2 = share of variance explained by elevation; t1 = split-half correlation; t2, t2lo = correlation with Sentinel-2 and its lower 95% limit; t_h8_h9 = correlation between the Himawari-8 and Himawari-9 periods; ok = passed.
