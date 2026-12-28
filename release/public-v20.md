**11〜4月の昼間の低層雲地図（500 m）を追加しました。** データ、検証表、R・Pythonの抽出例は Assets の **slope-cloud-v2.0.zip** に収録しています。V1.9の地図と検証表はすべて同じです。

## 冬半年の地図

- ひまわり8・9号の日本時間10時30分、12時、15時の画像から、昼間の低層雲総量、月別総量、同じ標高の周辺地点との差、品質情報を作成しました。
- **積雪の影響などで冬の値があるのは、夏半年の陸域画素の47.3%です。** 欠測は雲の頻度ゼロを意味しません。冬の品質ファイルの第2層で255は観測不足または海を表します。
- 夏冬の比較には `total_low_cloud_estimate` と `day_total_nov_apr` を使ってください。夜間地図は5〜10月のみです。地上の霧や雲の植生への接触は判定できません。

## 検証

気象台88地点の目視記録（1973〜2019年）を使い、評価地点から40 km以内の観測を較正から外しました。冬半年の平均絶対誤差は2.2ポイントで、夏半年の地図に全国一律の差を加えた場合は6.0ポイントでした。目視と衛星の観測期間は異なります。標高400 m以上の5地点では誤差は3.6ポイントで、月別地図は冬半年の地図に全国共通の季節変化を加えた場合と同程度でした。

## English

Download **slope-cloud-v2.0.zip** under Assets. V2.0 adds 500 m daytime maps for November–April, including monthly estimates, local differences at similar elevations and quality flags. The new maps cover 47.3% of the warm-season land pixels, mainly because of snow masking. Missing values must not be interpreted as zero cloud frequency. Nighttime coverage remains limited to May–October. The maps do not measure ground fog.

[README](https://github.com/zuizui0223/kiri/blob/slope-cloud-v2.0/release/slope-cloud-v2.0/README.md) · [Build and validation](https://github.com/zuizui0223/kiri/actions/runs/52306757993) · zuizui0223 · CC BY 4.0 · Please retain the notices in ATTRIBUTION.md.

SHA-256 (`slope-cloud-v2.0.zip`) `ed92646c7042804ff6ff9c7559210ec004005121c401597062f5ee43531f3e39`