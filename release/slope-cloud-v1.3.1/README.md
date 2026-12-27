# kiri slope cloud V1.3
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
| warm_corrected | 5〜10月。上空の雲で隠れた時刻を除いて数えた頻度 |

**V1.2からの変更：雲の位置をさらに直しました。**
- V1.2では、10:30の雲が実際より約500 m北にずれて残っていました。V1.3では、このずれは見られません（Sentinel-2とLandsatのどちらでも、最もよく合う位置が「ずれなし」）。
- 雲かどうかを先に画像の上で判定し、欠けた所をなめらかに埋めた雲頂高度を使って、雲の真下へ動かしました。
- 100 m版も、新しい500 m版から作り直しました（改善はわずかです）。
- 期間、時刻、雲のしきい値、ファイルの形はV1.2と同じです。頻度の平均の変化は0.2ポイント以内で、変わったのは場所です。「同じ標高での差」のV1.2との相関は0.96です。

**精度**
- 500 m版の合否：山のある緯度経度1°の74区画のうち、72区画（97%）が合格しました。基準は、日付を2組に分けた相関が0.5以上で、Sentinel-2との相関の95%区間が0より上であることです。「同じ標高での差」の相関の中央値は、日付の2組で0.86、Sentinel-2と0.69、ひまわり8号の期間と9号の期間で0.81でした。Sentinel-2はV1.3の作り方を選ぶのにも使ったので、完全に独立な検証ではありません。
- 500 m版とLandsat（作り方を選ぶのには使っていません）：森林の17の山域で、まわりとの差の相関は、約5 kmの範囲で平均0.52（V1.2は0.42）、約2.5 kmで0.39（V1.2は0.33）でした。
- 12:00と15:00：13:30ごろに通る衛星VIIRSの雲（2026年9月25日〜11月30日）と、73区画中72区画で同じ向きに合いました（相関の平均0.50。V1.2との差はわずかです）。**8:00は確かめていません。**
- 地上の観測：気象庁の山の湿度計99地点（標高400 m以上）では、標高をそろえても、低い雲の頻度が10ポイント高い地点ほど、雨のない昼の飽差（空気の乾き）が0.35 kPa小さい関係がありました。雲が乾きを止める効果の大きさではありません。また、数十km離れた地点どうしの違いでは、気候データCHELSAに足す情報は確かめられませんでした。
- 100 m版：開発に使っていない4つの山の森林で、Landsatと比べました。周囲約2.5 kmとの差の相関は平均0.48（Landsatの雑音を補正すると0.84）で、標高だけの0.39、500 m版の0.32を上回りました。V1.2からの改善はごくわずかです（4山のうち3つで上がり、1つで下がりました）。
- 表は `validation_*.csv` にあります。

**使うときの注意**
- まず、品質ファイルの第1層が1（合格）の所に絞ってください。
- 5〜10月は観測の約50%が上空の雲で隠れ、`warm` では「低い雲なし」と数えています。`warm_corrected` に替えても結論が変わらないか確かめてください。2つの層の順位の相関は0.96ですが、`warm` の上位25%に入る画素のうち、`warm_corrected` でも上位25%に入るのは76%です。
- 1画素の値ではなく、まわりの数画素の平均を使うと安全です。雲の高さのデータが約2 km格子なので、8:00と15:00の地図には、約2 kmごとの弱い縞が残ります。500 m版で確かめられた細かさは、九州の山で約2.5 kmです。
- 昼だけです。5〜7月は5年分、8〜10月は7年分で、平年値ではありません。2022年12月〜2023年7月は含みません。
- 100 m版は直接の観測ではなく、ひまわりの約2.5 km平均に、地形とSentinel-2から推定した細かい差を足したものです。朝10:30だけに使ってください。
- 湖の上の値も含みます（500 m版）。
- 斜面が雲の中に入る時刻を、この雲の判定とふもとの気温・湿度から当てる試みは、基準に届きませんでした。霧の頻度や霧水の量には換算できません。

## English
Share of daytime observations with visible low cloud, from Himawari-8 (August 2020 – November 2022) and Himawari-9 (August 2023 – November 2026) images four times a day (08:00, 10:30, 12:00, 15:00 JST). The "equal-elevation difference" layers subtract the mean of the surrounding land at the same elevation, so cloud and elevation can be separated in ecological analyses.

- **Changes from V1.2: cloud positions are improved.** In V1.2, clouds at 10:30 still appeared about 500 m too far north. This shift is no longer seen in V1.3: both Sentinel-2 and Landsat match best with no shift. Clouds are now detected in image position first and then moved to the ground below them with a smooth, gap-filled cloud-top height field. The 100 m product is rebuilt from the new 500 m product (a very small gain). Period, hours, cloud threshold and file layout are the same as in V1.2. Mean frequencies change by no more than 0.2 percentage points; the places change. The equal-elevation difference correlates at 0.96 with V1.2.
- **Values:** multiply by 0.0001 to get a fraction (terra in R does this by itself). Nodata: 65535 (frequency), −32768 (difference). EPSG:4326, Cloud Optimized GeoTIFF.
- **Main layer:** `warm` (May–October). Winter and spring layers are for reference only because of snow.
- **Quality:** use areas with check = 1 (500 m) or 1 = forest (100 m).
- **Accuracy (500 m), pass or fail:** 72 of 74 one-degree mountain cells (97%) passed: split-half correlation ≥ 0.5 and a positive 95% interval for the correlation with Sentinel-2. Median correlations of the equal-elevation difference: 0.86 (split halves), 0.69 (Sentinel-2) and 0.81 (Himawari-8 years against Himawari-9 years). Sentinel-2 also helped to choose the V1.3 method, so it is not a fully independent test.
- **Accuracy (500 m), Landsat (not used to choose the method):** in the forests of 17 mountain areas, the mean correlation for local differences is 0.52 within ~5 km (0.42 in V1.2) and 0.39 within ~2.5 km (0.33 in V1.2).
- **12:00 and 15:00:** agreement with VIIRS clouds at about 13:30 (25 September – 30 November 2026) in 72 of 73 cells, mean correlation 0.50, hardly different from V1.2. **08:00 has not been checked.**
- **Ground stations:** at 99 JMA humidity stations at or above 400 m, places with 10 percentage points more low cloud had a 0.35 kPa lower rain-free daytime vapour pressure deficit at equal elevation. This is an association, not the drying prevented by cloud. For differences between stations tens of kilometres apart, no information beyond the CHELSA climate data could be confirmed.
- **Accuracy (100 m):** in forests of four mountains never used in development, correlation with Landsat for differences within ~2.5 km averaged 0.48 (0.84 after correcting for Landsat noise), against 0.39 for elevation alone and 0.32 for the 500 m product. The gain over V1.2 is very small (better on three mountains, worse on one).
- **Limits:** daytime only; five years for May–July and seven for August–October, not a climatological normal. Low cloud hidden under high cloud (about 50% of May–October observations) is counted as absent in all layers except `warm_corrected`, which leaves those times out. Repeat analyses with `warm_corrected`: the rank correlation of the two layers is 0.96, but only 76% of the pixels in the top quarter of `warm` stay in the top quarter. Averages over a few pixels are safer than single-pixel values: cloud heights come on a ~2 km grid, and faint stripes at that spacing remain, mainly at 08:00 and 15:00. The effective detail of the 500 m product is about 2.5 km (tested in Kyushu). The 100 m product is an estimate that adds terrain- and Sentinel-2-based detail to the Himawari mean; use it for 10:30 only. Lakes are included in the 500 m product. An attempt to tell when slopes are inside cloud, from this cloud test and lowland temperature and humidity, did not meet its preset criteria. The values cannot be converted to fog frequency or fog water.

## Use / 使い方
`example.R` (terra), `example.py` (rasterio)

## License and citation / ライセンスと引用
CC BY 4.0. Keep the notices in `ATTRIBUTION.md`. 出典表記（`ATTRIBUTION.md`）を必ず残してください。

> zuizui0223 (2026) kiri slope cloud V1.3: daytime low-cloud frequency on the mountain slopes of Japan (500 m and 100 m). https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.3

Methods and full results / 手法と全結果: https://github.com/zuizui0223/kiri/tree/slope-cloud-v1.3/docs (`SLOPE_V13_*`, `SLOPE_V12_FULL_*`, `SLOPE_VIIRS_*`, `PLANT_FOG_*`, `SLOPE_JAPAN_*`, `SLOPE_V1_*`, `FINE100_*`, `FINE_JAPAN_*`)

`validation_500m_cells.csv`: lat, lon = south-west corner of the 1° cell; n = pixels ≥ 200 m; r2 = share of variance explained by elevation; t1 = split-half correlation; t2, t2lo = correlation with Sentinel-2 and its lower 95% limit; t_h8_h9 = correlation between the Himawari-8 and Himawari-9 periods; ok = passed.
