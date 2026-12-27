# kiri slope cloud V1.3.2
**Daytime low-cloud frequency on the mountain slopes of Japan (500 m and 100 m)**
日本の山の斜面に、昼に低い雲がかかる頻度（500 m・100 m）

> **This is not a fog dataset.** It does not tell whether a cloud touches the ground.
> **霧のデータではありません。** 雲が地面に触れているかは区別していません。

## 日本語
ひまわり8号（2020年8月〜2022年11月）と9号（2023年8月〜2026年11月）の画像（毎日4回、日本時間 8:00、10:30、12:00、15:00）から、低い雲が見えた割合を求めました。5〜10月の層は、韓国の衛星GK2Aと合わせて精度を上げています。標高の影響を除いた「同じ標高での差」も付けたので、生物の分布と雲の関係を、標高と分けて調べられます。

| ファイル | 格子 | 中身 |
|---|---|---|
| `kiri_slope_cloud_500m.tif` | 0.005° | 頻度16層（下の表） |
| `kiri_slope_cloud_500m_equal_elevation_difference.tif` | 0.005° | 5〜10月の頻度（`warm`）− まわりの同じ標高の平均（標高200 m以上） |
| `kiri_slope_cloud_500m_quality.tif` | 0.005° | 1 検証（1 合格、2 未検証、3 不合格、0 標高200 m未満）、2 雪または欠測の月数、3 5〜10月の観測数÷20、4 標高÷20 |
| `kiri_slope_cloud_hourly_500m.tif` | 0.005° | 8〜15時の1時間ごとの頻度8層（5〜10月）、昼すぎ−朝の差、その「同じ標高での差」（下の説明） |
| `kiri_slope_cloud_hourly_500m_quality.tif` | 0.005° | 1 検証（1 合格、2 未検証、3 不合格、0 標高200 m未満）、2 最も少ない時刻の観測数÷5 |
| `kiri_slope_cloud_100m.tif` | 0.001° | 朝10:30の頻度（5〜10月） |
| `kiri_slope_cloud_100m_equal_elevation_difference.tif` | 0.001° | 上の頻度 − まわりの同じ標高の平均（標高200 m以上） |
| `kiri_slope_cloud_100m_quality.tif` | 0.001° | 1 森林（検証した方法）、2 ほかの土地（未検証）、0 値なし |

頻度と差は整数です。**0.0001を掛けると割合（0〜1）** になります（Rのterraは自動で掛けます）。座標はEPSG:4326です。

| 500 m版の層 | 意味 |
|---|---|
| warm | 5〜10月（**主な層**）★ |
| annual、MAM、JJA、SON、DJF | 年、季節（冬と春は雪のため参考値。annualとDJFは山の26%で欠測） |
| warm_0800、1030、1200、1500 | 5〜10月の時刻別 ★ |
| wind_N、E、S、W | 5〜10月の風向き別（風が吹いてくる向き、850 hPa、3 m/s以上） |
| warm_high | 上空の雲で隠れた割合 |
| warm_corrected | 5〜10月。上空の雲で隠れた時刻を除いて数えた頻度 ★ |

★ ひまわりとGK2Aの2機を合わせた値。ほかの層はひまわりだけです。

**V1.3.1からの変更**
- **1時間ごとの層の誤りを直しました。** V1.3.1の `kiri_slope_cloud_hourly_500m.tif` には、処理の誤りが2つありました。(1) 北〜東向きの海岸から約2 km以内の約1.5万画素で、頻度が10ポイント以上低く出ていました。(2) 残雪のある高山の約900画素で、雪を雲と数え、10ポイント以上高く出ていました。V1.3.1のこのファイルを使った解析は、V1.3.2に替えてください。ほかのファイルには影響ありません。
- **★の層と100 m版を、ひまわりとGK2Aの2つの衛星から作り直しました。** GK2Aは別の方向・別の画素で同じ雲を見るので、装置ごとの癖が減ります。広い範囲の水準はひまわりのままで、約10 kmより細かい違いだけを半分ずつ混ぜています。残雪のある高山など、山地の4.5%の画素はひまわりだけの値です。
- **良くなったとはっきり言えるのは10:30です。** 製品づくりに使っていなかった12の山域の森林で、Landsatとの差の相関は、約5 kmの範囲で0.41から0.45、約2.5 kmで0.32から0.36に上がりました（どちらも12山域すべて）。100 m版も、学習に使っていない16山域すべてで少し上がりました（平均0.458→0.465）。12:00と15:00は、VIIRSとの比較で、約2.5 kmより細かい部分がわずかに上がっただけです（0.473→0.478）。8:00は、混ぜた後に確かめる独立なデータがありません。
- 年・季節・風向き別の層と `warm_high` は、V1.3.1と同じです。V1.3.1までの変更（位置の修正、縞の修正）は、各版の公開ページを見てください。

**1時間ごとの層（何時に雲が来るか）**
- 韓国の静止気象衛星GK2Aの0.5 km画像（2023年8月〜2026年10月の5〜10月、8〜15時の毎正時）から作りました。5〜7月は3年分、8〜10月は4年分です。上の500 m版の層とは期間も基準も違うので、値を混ぜて引き算しないでください。5〜10月のどれかの月に雪が残る画素（標高の高い山地の4.5%）は値なしです。
- `low_0800`〜`low_1500` は各時刻の頻度、`afternoon_minus_morning` は13・14・15時の平均から8・9・10時の平均を引いた差です。正なら昼すぎに多く、負なら朝に多い所です。最後の層は、その差から、まわりの同じ標高の平均を引いたものです。
- 再現性：日付を2組に分けた「昼すぎ−朝」（同じ標高での差）の相関は中央値0.70でした。別の衛星（ひまわり、V1.3）の「15時−8時」とは、日当たりの影響を除いても平均0.86で合い、72区画すべてで同じ向きでした。
- 合格は72区画中59区画です（日付の2組の相関が0.5以上で、ひまわりと同じ向き）。不合格は、北海道の北部・東部と南西諸島に多くあります。
- 直した後も、12時と15時には、標高200 m以上の約1%の画素（中部山岳の険しい斜面に多い）で、GK2Aがひまわりより5ポイント以上高くなっています。10ポイント以上高い画素は411です。7〜8月の昼すぎに集中し、残雪では説明できません。どちらが正しいかは確かめていないので、このような山の昼すぎの値は、まわりの平均で使ってください。
- 地上の観測：標高400〜1,350 mの湿度計102地点では、標高などをそろえると、昼すぎの雲が朝より10ポイント多い地点ほど、飽差の「昼すぎ−朝」が0.33 kPa（95%区間 0.19〜0.45）小さい関係がありました。ただし、雲の量そのものも考えに入れると0.14 kPa（0.01〜0.26）に下がり、予測の改善はわずかです。時刻の情報は、雲の量と一緒に使ってください。

**精度**

| 対象 | 確かめた相手 | 結果 |
|---|---|---|
| 10:30（500 m） | Landsat、製品づくりに使っていない12山域の森林 | 差の相関 約5 km 0.45、約2.5 km 0.36（V1.3.1は0.41と0.32、V1.2は0.31と0.26） |
| 10:30（500 m） | Landsat、以前から使っている17山域 | 約5 km 0.57、約2.5 km 0.44 |
| 10:30（100 m） | Landsat、学習に使っていない16山域 | 約2.5 km 0.465（標高だけなら0.361）。Landsatの雑音を補正すると0.87 |
| 12:00・15:00 | VIIRS（13:30ごろ、2020〜2026年の5〜10月、1,615場面） | 「同じ標高での差」の相関の平均0.79、72区画すべてで同じ向き。V1.3.1の8:00の地図とは0.17しか合わず、時刻の違いも表している |
| 8:00（ひまわりだけ） | GK2A（同じ日どうし、V1.3で確認） | 相関の平均0.92、74区画すべてで一致 |
| 1時間ごとの層 | 気象台など149地点の日照計（5〜8月） | 「晴れ」の時の日照は晴天の91〜93%、「低い雲」の時は29〜37% |
| `warm` | 気象庁の山の湿度計99地点（V1.3で確認） | 標高をそろえても、低い雲が10ポイント多い地点ほど、雨のない昼の飽差（空気の乾き）が0.35 kPa小さい |
| 500 m版の区画の合否 | 日付の2分割とSentinel-2 | 山のある緯度経度1°の74区画中73区画が合格 |

- Landsatの12山域と17山域、VIIRSは、2つの衛星を合わせるかどうかの判断に使いました。12:00と15:00は、GK2Aの誤りを直す前の試験では合格せず、直した後に同じ手順と基準で合格しました。まったく触れていない山での値は、少し低くなる可能性があります。
- GK2AとVIIRSの比較は、ひまわりと同じ太陽・同じ日の雲を見ています。雲の場所は確かめられますが、共通の誤判定は見つけられません。0.92や0.79は「正確さ92%、79%」ではありません。
- 日照計の地点はほとんどが平地です（標高400 m以上は10地点）。「低い雲」と判定した時刻の24〜35%（時刻による）では、前後1時間の半分以上で日が差していました。
- 湿度計の関係は、雲が乾きを止める効果の大きさではありません。数十km離れた地点どうしの違いでは、気候データCHELSAに足す情報は確かめられませんでした。
- 区画の合否の基準は、日付を2組に分けた相関が0.5以上で、Sentinel-2との相関の95%区間が0より上であることです。
- 早朝（6・7時）と夕方（16・17時）の層も試しましたが、決めておいた基準に届かなかったので、入れていません。
- 表は `validation_*.csv` にあります。

**使うときの注意**
- まず、品質ファイルの第1層が1（合格）の所に絞ってください。
- 5〜10月は観測の約50%が上空の雲で隠れ、`warm` では「低い雲なし」と数えています。`warm_corrected` に替えても結論が変わらないか確かめてください。2つの層の順位の相関は0.96ですが、`warm` の上位25%に入る画素のうち、`warm_corrected` でも上位25%に入るのは約4分の3です。1時間ごとの層も、隠れた時刻を「低い雲なし」と数えています。
- **「隠れた」時刻を晴れと同じに扱わないでください。** 日照計では、隠れた時刻の日照（晴天の28〜36%）は、低い雲の時刻と同じくらい少なくなっていました。
- 1画素の値ではなく、まわりの数画素の平均を使うと安全です。500 m版で確かめられた細かさは、九州の山で約2.5 kmです。
- 昼だけです。5〜7月は5年分、8〜10月は7年分で、平年値ではありません。2022年12月〜2023年7月は含みません。
- ★の層と、年・季節・風向き別の層を引き算しないでください（★だけに2機目の細かい差が入っています）。
- 100 m版は直接の観測ではなく、衛星2機の約2.5 km平均に、地形とSentinel-2から推定した細かい差を足したものです。朝10:30だけに使ってください。
- 湖の上の値も含みます（500 m版）。
- 斜面が雲の中に入る時刻を、この雲の判定とふもとの気温・湿度から当てる試みは、基準に届きませんでした。霧の頻度や霧水の量には換算できません。

## English
Share of daytime observations with visible low cloud, from Himawari-8 (August 2020 – November 2022) and Himawari-9 (August 2023 – November 2026) images four times a day (08:00, 10:30, 12:00, 15:00 JST); the May–October layers also use the Korean satellite GK2A. The "equal-elevation difference" layers subtract the mean of the surrounding land at the same elevation, so cloud and elevation can be separated in ecological analyses.

- **Correction of the V1.3.1 hourly file.** `kiri_slope_cloud_hourly_500m.tif` in V1.3.1 had two processing errors: values 10 or more percentage points too low in about 15,000 pixels within about 2 km of coasts facing north to east, and values 10 or more points too high in about 900 high-mountain pixels where late snow was counted as cloud. Please replace it with the file in V1.3.2. The other V1.3.1 files are not affected.
- **Two satellites in the May–October layers.** `warm`, `warm_corrected`, `warm_0800`, `warm_1030`, `warm_1200`, `warm_1500`, the equal-elevation difference and the 100 m product now combine Himawari with the Korean satellite GK2A, which sees the same clouds from another direction and on another pixel grid. The broad level stays that of Himawari; only differences finer than about 10 km are mixed half and half. In 4.5% of the mountain pixels, mostly high mountains with late snow, the values are from Himawari alone. The annual, seasonal and wind-direction layers and `warm_high` are Himawari only and unchanged; do not subtract them from the combined layers.
- **The clear gain is at 10:30.** In forests of 12 mountain areas never used in development, the correlation with Landsat for local differences rises from 0.41 to 0.45 (within ~5 km) and from 0.32 to 0.36 (within ~2.5 km), in all 12 areas. At 100 m it rises slightly in all 16 areas not used for training (mean 0.458 to 0.465). At 12:00 and 15:00 the only gain against VIIRS is small and limited to detail finer than ~2.5 km (0.473 to 0.478). At 08:00 no independent data remain to test the mix.
- **Hourly layers (`kiri_slope_cloud_hourly_500m.tif`):** low-cloud frequency at each full hour from 08:00 to 15:00 JST, from GK2A alone (May–October, August 2023 – October 2026: three years for May–July, four for August–October); `afternoon_minus_morning` is the mean of 13–15 h minus the mean of 8–10 h, followed by its equal-elevation difference. Pixels with snow in any of these months (4.5% of the mountain pixels, at high elevation) have no value. The period differs from the other layers, so do not subtract one from the other. Split-half correlation of the afternoon-minus-morning pattern has a median of 0.70; it agrees with Himawari (15:00 minus 08:00, V1.3) in all 72 cells (mean 0.86 after removing elevation and sun angle). 59 of 72 cells pass; failures are mostly in northern and eastern Hokkaido and the Nansei Islands. After the correction, about 1% of the pixels at or above 200 m, mostly steep slopes in central Japan, are still 5 or more points higher than Himawari at 12:00 and 15:00 (411 pixels: 10 or more), mainly in July and August afternoons; snow does not explain this and it is not known which satellite is right, so use averages over several pixels there. At 102 humidity stations between 400 and 1,350 m, 10 points more cloud in the afternoon than in the morning went with a 0.33 kPa (95% interval 0.19–0.45) smaller afternoon-minus-morning vapour pressure deficit; with mean cloud amount also in the model this falls to 0.14 kPa (0.01–0.26) and prediction hardly improves. Use timing together with cloud amount.
- **Values:** multiply by 0.0001 to get a fraction (terra in R does this by itself). Nodata: 65535 (frequency), −32768 (difference and hourly layers). EPSG:4326, Cloud Optimized GeoTIFF.
- **Main layer:** `warm` (May–October). Winter and spring layers are for reference only because of snow.
- **Quality:** use areas with check = 1 (500 m, hourly) or 1 = forest (100 m).
- **Accuracy, 10:30:** correlation with Landsat for local differences, 500 m: 0.45 (~5 km) and 0.36 (~2.5 km) in 12 new mountain areas; 0.57 and 0.44 in the 17 areas used before. 100 m: 0.465 within ~2.5 km in 16 areas not used for training (elevation alone 0.361; 0.87 after correcting for Landsat noise). Both sets of areas and the VIIRS data were used to decide whether to combine the satellites, so values in untouched mountains may be somewhat lower. The 12:00 and 15:00 mix failed its test before the GK2A errors were corrected and passed the same test with the same criteria afterwards.
- **Accuracy, 12:00 and 15:00:** mean correlation 0.79 with VIIRS at about 13:30 (May–October 2020–2026, 1,615 scenes) for differences at equal elevation, positive in all 72 cells; only 0.17 for the V1.3.1 08:00 map, so the hours do differ as they should.
- **Accuracy, 08:00 (Himawari alone, checked with V1.3):** mean correlation 0.92 with same-day GK2A images, 74 of 74 cells.
- **Hourly layers against sunshine recorders** at 149 weather stations (May–August, mostly lowland): sunshine was 91–93% of the clear-sky value when the satellite said clear and 29–37% when it said low cloud. In 24–35% of the low-cloud cases, depending on the hour, the sun still shone for more than half of the surrounding two hours.
- **Humidity (checked with V1.3):** at 99 JMA stations at or above 400 m, places with 10 percentage points more low cloud had a 0.35 kPa lower rain-free daytime vapour pressure deficit at equal elevation. This is an association, not the drying prevented by cloud. For differences between stations tens of kilometres apart, no information beyond the CHELSA climate data could be confirmed.
- **Pass or fail:** 73 of 74 one-degree mountain cells passed (split-half correlation ≥ 0.5 and a positive 95% interval for the correlation with Sentinel-2).
- GK2A, VIIRS and Himawari see the same sun and largely the same days, so shared errors would not show. Correlations are not percentages of correct pixels. Early-morning (06–07 h) and evening (16–17 h) layers were tried but missed the preset criteria and are not included.
- **Times hidden by high cloud are not sunny times:** sunshine then (28–36% of clear sky) was as low as under low cloud.
- **Limits:** daytime only; five years for May–July and seven for August–October, not a climatological normal. Low cloud hidden under high cloud (about 50% of May–October observations) is counted as absent in all layers except `warm_corrected`, which leaves those times out. Repeat analyses with `warm_corrected`: the rank correlation of the two layers is 0.96, but only about three quarters of the pixels in the top quarter of `warm` stay there. Averages over a few pixels are safer than single-pixel values. The effective detail of the 500 m product is about 2.5 km (tested in Kyushu). The 100 m product is an estimate that adds terrain- and Sentinel-2-based detail to the mean of the two satellites; use it for 10:30 only. Lakes are included in the 500 m product. An attempt to tell when slopes are inside cloud, from this cloud test and lowland temperature and humidity, did not meet its preset criteria. The values cannot be converted to fog frequency or fog water.

## Use / 使い方
`example.R` (terra), `example.py` (rasterio)

## License and citation / ライセンスと引用
CC BY 4.0. Keep the notices in `ATTRIBUTION.md`. 出典表記（`ATTRIBUTION.md`）を必ず残してください。

> zuizui0223 (2026) kiri slope cloud V1.3.2: daytime low-cloud frequency on the mountain slopes of Japan (500 m and 100 m). https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.3.2

Methods and full results / 手法と全結果: https://github.com/zuizui0223/kiri/tree/slope-cloud-v1.3.2/docs (`GK2A_FIX`, `HOLDOUT12_*`, `COMPOSITE_PLAN`, `AFTERNOON_*`, `DAWN_*`, `STRIPE_*`, `DIURNAL_*`, `SLOPE_GK2A_*`, `SLOPE_V13_*`, `SLOPE_V12_FULL_*`, `SLOPE_VIIRS_*`, `PLANT_FOG_*`, `SLOPE_JAPAN_*`, `SLOPE_V1_*`, `FINE100_*`, `FINE_JAPAN_*`)

`validation_500m_cells.csv`: lat, lon = south-west corner of the 1° cell; n = pixels ≥ 200 m; r2 = share of variance explained by elevation; t1 = split-half correlation; t2, t2lo = correlation with Sentinel-2 and its lower 95% limit; t_h8_h9 = correlation between the Himawari-8 and Himawari-9 periods; ok = passed.

`validation_hourly_cells.csv`: t_halves = split-half correlation of the afternoon-minus-morning difference at equal elevation; t_himawari = correlation with Himawari V1.3, 15:00 minus 08:00; `_sun_removed` = after also removing the sun angle on the slope; r_sun = correlation with the sun angle; sd_equal_elevation = standard deviation (fraction); ok = passed.

`validation_100m_test_mountains.csv`: correlation with Landsat for differences within ~2.5 km in 16 areas not used for training. `validation_500m_1030_new_mountains.csv`: correlation of each version with Landsat in the 12 new areas, by scale.
