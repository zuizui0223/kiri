# kiri slope cloud V1.3.1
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
| `kiri_slope_cloud_hourly_500m.tif` | 0.005° | **新しい層。** 8〜15時の1時間ごとの頻度8層（5〜10月）、昼すぎ−朝の差、その「同じ標高での差」（下の説明） |
| `kiri_slope_cloud_hourly_500m_quality.tif` | 0.005° | 1 検証（1 合格、2 未検証、3 不合格、0 標高200 m未満）、2 最も少ない時刻の観測数÷5 |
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

**V1.3からの変更**
- **8:00と15:00に目立った約2 kmごとの縞を直しました。** 縞の原因は、「上空の雲で隠れた」かどうかを約2 km格子のまま階段状に決めていたことでした。境目をなめらかに決めるようにして、縞の強さは8:00で82%、15:00で91%減りました。
- **精度も少し上がりました。** 森林の17山域でのLandsatとの差の相関は、約5 kmの範囲で0.52から0.54、約2.5 kmで0.39から0.41です（どちらも17山域中14で上がりました）。100 m版の改善はごくわずかです（4山のうち3つで上がり、1つで下がりました）。
- **1時間ごとの層を加えました。**
- 期間、時刻、雲のしきい値、既存のファイルの形はV1.3と同じです。頻度の変化は平均0.2ポイントで、「同じ標高での差」のV1.3との相関は0.99です。

**1時間ごとの層（何時に雲が来るか）**
- 韓国の静止気象衛星GK2Aの0.5 km画像（2023年8月〜2026年10月の5〜10月、8〜15時の毎正時）から作りました。5〜7月は3年分、8〜10月は4年分です。上のひまわりの層とは衛星も期間も違うので、値を混ぜて引き算しないでください。
- `low_0800`〜`low_1500` は各時刻の頻度、`afternoon_minus_morning` は13・14・15時の平均から8・9・10時の平均を引いた差です。正なら昼すぎに多く、負なら朝に多い所です。最後の層は、その差から、まわりの同じ標高の平均を引いたものです。
- 再現性：日付を2組に分けた「昼すぎ−朝」（同じ標高での差）の相関は中央値0.69でした。別の衛星（ひまわり、V1.3）の「15時−8時」とは、日当たりの影響を除いても平均0.84で合い、74区画すべてで同じ向きでした。
- 合格は74区画中60区画です（日付の2組の相関が0.5以上で、ひまわりと同じ向き）。不合格は、北海道の北部・東部と南西諸島に多くあります。
- 地上の観測：標高400〜3,000 mの湿度計103地点では、標高などをそろえると、昼すぎの雲が朝より10ポイント多い地点ほど、飽差の「昼すぎ−朝」が0.34 kPa（95%区間 0.20〜0.44）小さい関係がありました。ただし、雲の量そのものも考えに入れると0.15 kPa（0.01〜0.26）に下がり、予測の改善はわずかです。時刻の情報は、雲の量と一緒に使ってください。

**精度**
- 500 m版の合否：山のある緯度経度1°の74区画のうち、73区画が合格しました。基準は、日付を2組に分けた相関が0.5以上で、Sentinel-2との相関の95%区間が0より上であることです。「同じ標高での差」の相関の中央値は、日付の2組で0.86、Sentinel-2と0.70、ひまわり8号の期間と9号の期間で0.82でした。Sentinel-2はV1.3の作り方を選ぶのにも使ったので、完全に独立な検証ではありません。
- 500 m版とLandsat：森林の17山域で、まわりとの差の相関は、約5 kmの範囲で平均0.54、約2.5 kmで0.41でした。Landsatは作り方を選ぶのには使っていませんが、V1.3とV1.3.1の採否の判断には使いました。
- 次の3つはV1.3で確かめました。
  - 8:00：GK2Aと同じ日どうしで比べ、74区画すべてで合いました（標高と日当たりの影響を除いた相関の平均0.92。10:30は0.89）。雲の判定の規則と太陽の向きが同じなので、両方に共通する間違いは見つけられません。
  - 12:00と15:00：13:30ごろに通る衛星VIIRSの雲（2026年9月25日〜11月30日）と、73区画中72区画で同じ向きに合いました（相関の平均0.50）。
  - 地上の観測：気象庁の山の湿度計99地点（標高400 m以上）では、標高をそろえても、低い雲の頻度が10ポイント高い地点ほど、雨のない昼の飽差（空気の乾き）が0.35 kPa小さい関係がありました。雲が乾きを止める効果の大きさではありません。また、数十km離れた地点どうしの違いでは、気候データCHELSAに足す情報は確かめられませんでした。
- 100 m版：開発に使っていない4つの山の森林で、Landsatと比べました。周囲約2.5 kmとの差の相関は平均0.48（Landsatの雑音を補正すると0.85）で、標高だけの0.39、500 m版の0.34を上回りました。
- 表は `validation_*.csv` にあります。

**使うときの注意**
- まず、品質ファイルの第1層が1（合格）の所に絞ってください。
- 5〜10月は観測の約50%が上空の雲で隠れ、`warm` では「低い雲なし」と数えています。`warm_corrected` に替えても結論が変わらないか確かめてください。2つの層の順位の相関は0.96ですが、`warm` の上位25%に入る画素のうち、`warm_corrected` でも上位25%に入るのは約4分の3です。1時間ごとの層も、隠れた時刻を「低い雲なし」と数えています。
- 1画素の値ではなく、まわりの数画素の平均を使うと安全です。500 m版で確かめられた細かさは、九州の山で約2.5 kmです。
- 昼だけです。5〜7月は5年分、8〜10月は7年分で、平年値ではありません。2022年12月〜2023年7月は含みません。
- 100 m版は直接の観測ではなく、ひまわりの約2.5 km平均に、地形とSentinel-2から推定した細かい差を足したものです。朝10:30だけに使ってください。
- 湖の上の値も含みます（500 m版）。
- 斜面が雲の中に入る時刻を、この雲の判定とふもとの気温・湿度から当てる試みは、基準に届きませんでした。霧の頻度や霧水の量には換算できません。

## English
Share of daytime observations with visible low cloud, from Himawari-8 (August 2020 – November 2022) and Himawari-9 (August 2023 – November 2026) images four times a day (08:00, 10:30, 12:00, 15:00 JST). The "equal-elevation difference" layers subtract the mean of the surrounding land at the same elevation, so cloud and elevation can be separated in ecological analyses.

- **Changes from V1.3.** (1) The ~2 km stripes seen mainly at 08:00 and 15:00 are fixed. They came from deciding "hidden by high cloud" in steps on the ~2 km cloud-height grid; the edge is now smooth, and stripe strength falls by 82% at 08:00 and 91% at 15:00. (2) Accuracy improves slightly: the correlation with Landsat for local differences in 17 forested mountain areas rises from 0.52 to 0.54 (within ~5 km) and from 0.39 to 0.41 (within ~2.5 km), each on 14 of 17. The gain at 100 m is very small. (3) Hourly layers are added. Period, hours, cloud threshold and existing file layouts are unchanged. The equal-elevation difference correlates at 0.99 with V1.3.
- **Hourly layers (`kiri_slope_cloud_hourly_500m.tif`):** low-cloud frequency at each full hour from 08:00 to 15:00 JST, from the Korean satellite GK2A (May–October, August 2023 – October 2026: three years for May–July, four for August–October); `afternoon_minus_morning` is the mean of 13–15 h minus the mean of 8–10 h, followed by its equal-elevation difference. Satellite and period differ from the Himawari layers, so do not subtract one from the other. Split-half correlation of the afternoon-minus-morning pattern has a median of 0.69; it agrees with Himawari (15:00 minus 08:00, V1.3) in all 74 cells (mean 0.84 after removing elevation and sun angle). 60 of 74 cells pass; failures are mostly in northern and eastern Hokkaido and the Nansei Islands. At 103 humidity stations between 400 and 3,000 m, 10 points more cloud in the afternoon than in the morning went with a 0.34 kPa (95% interval 0.20–0.44) smaller afternoon-minus-morning vapour pressure deficit; with mean cloud amount also in the model this falls to 0.15 kPa (0.01–0.26) and prediction hardly improves. Use timing together with cloud amount.
- **Values:** multiply by 0.0001 to get a fraction (terra in R does this by itself). Nodata: 65535 (frequency), −32768 (difference and hourly layers). EPSG:4326, Cloud Optimized GeoTIFF.
- **Main layer:** `warm` (May–October). Winter and spring layers are for reference only because of snow.
- **Quality:** use areas with check = 1 (500 m, hourly) or 1 = forest (100 m).
- **Accuracy (500 m), pass or fail:** 73 of 74 one-degree mountain cells passed: split-half correlation ≥ 0.5 and a positive 95% interval for the correlation with Sentinel-2. Median correlations of the equal-elevation difference: 0.86 (split halves), 0.70 (Sentinel-2) and 0.82 (Himawari-8 years against Himawari-9 years). Sentinel-2 also helped to choose the V1.3 method, so it is not a fully independent test.
- **Accuracy (500 m), Landsat:** mean correlation for local differences 0.54 within ~5 km and 0.41 within ~2.5 km. Landsat was not used to choose methods, but it was used to accept V1.3 and V1.3.1.
- **Checked with V1.3:** 08:00 against same-day GK2A images in 74 of 74 cells (mean correlation 0.92 after removing elevation and sun angle; 0.89 at 10:30; same detection rule and same sun, so shared errors would not show); 12:00 and 15:00 against VIIRS clouds at about 13:30 (25 September – 30 November 2026) in 72 of 73 cells, mean correlation 0.50; and 99 JMA humidity stations at or above 400 m, where places with 10 percentage points more low cloud had a 0.35 kPa lower rain-free daytime vapour pressure deficit at equal elevation. This is an association, not the drying prevented by cloud. For differences between stations tens of kilometres apart, no information beyond the CHELSA climate data could be confirmed.
- **Accuracy (100 m):** in forests of four mountains never used in development, correlation with Landsat for differences within ~2.5 km averaged 0.48 (0.85 after correcting for Landsat noise), against 0.39 for elevation alone and 0.34 for the 500 m product.
- **Limits:** daytime only; five years for May–July and seven for August–October, not a climatological normal. Low cloud hidden under high cloud (about 50% of May–October observations) is counted as absent in all layers except `warm_corrected`, which leaves those times out. Repeat analyses with `warm_corrected`: the rank correlation of the two layers is 0.96, but only about three quarters of the pixels in the top quarter of `warm` stay there. Averages over a few pixels are safer than single-pixel values. The effective detail of the 500 m product is about 2.5 km (tested in Kyushu). The 100 m product is an estimate that adds terrain- and Sentinel-2-based detail to the Himawari mean; use it for 10:30 only. Lakes are included in the 500 m product. An attempt to tell when slopes are inside cloud, from this cloud test and lowland temperature and humidity, did not meet its preset criteria. The values cannot be converted to fog frequency or fog water.

## Use / 使い方
`example.R` (terra), `example.py` (rasterio)

## License and citation / ライセンスと引用
CC BY 4.0. Keep the notices in `ATTRIBUTION.md`. 出典表記（`ATTRIBUTION.md`）を必ず残してください。

> zuizui0223 (2026) kiri slope cloud V1.3.1: daytime low-cloud frequency on the mountain slopes of Japan (500 m and 100 m). https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.3.1

Methods and full results / 手法と全結果: https://github.com/zuizui0223/kiri/tree/slope-cloud-v1.3.1/docs (`STRIPE_*`, `DIURNAL_*`, `SLOPE_GK2A_*`, `SLOPE_V13_*`, `SLOPE_V12_FULL_*`, `SLOPE_VIIRS_*`, `PLANT_FOG_*`, `SLOPE_JAPAN_*`, `SLOPE_V1_*`, `FINE100_*`, `FINE_JAPAN_*`)

`validation_500m_cells.csv`: lat, lon = south-west corner of the 1° cell; n = pixels ≥ 200 m; r2 = share of variance explained by elevation; t1 = split-half correlation; t2, t2lo = correlation with Sentinel-2 and its lower 95% limit; t_h8_h9 = correlation between the Himawari-8 and Himawari-9 periods; ok = passed.

`validation_hourly_cells.csv`: t_halves = split-half correlation of the afternoon-minus-morning difference at equal elevation; t_himawari = correlation with Himawari V1.3, 15:00 minus 08:00; `_sun_removed` = after also removing the sun angle on the slope; r_sun = correlation with the sun angle; sd_equal_elevation = standard deviation (fraction); ok = passed.
