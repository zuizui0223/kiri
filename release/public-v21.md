**九州と周辺の島で、5〜10月と11〜4月の昼間の低層雲を同じ100 m格子で比較できるようになりました。** データ、検証表、R・Pythonの抽出例は Assets の **slope-cloud-v2.1.zip** に収録しています。V2.0の地図と検証表は変更していません。

## 使い方

- 新しい100 m版の範囲は北緯27〜35度、東経128.5〜132.5度です。各期間に低層雲の頻度と総量の推定、同標高の周囲との差、品質情報を収録しました。
- 季節差は `day_total_may_oct` と `day_total_nov_apr` で比較してください。衛星から見えた割合は観測時刻と推定方法が異なります。
- 100 m化で改善したのは近隣地点間の差の推定です。絶対量の精度は500 m版に準じます。検証対象は森林（品質1）です。品質4には500 m版の値を使用しています。地表の霧や雲の植生への接触は判定できません。

## 検証

周囲約2.5 kmとの差について、冬のVIIRS観測との相関は九州15山域で0.435から0.513に、夏のLandsatとVIIRSの平均との相関は九州7山域で0.601から0.661に上がりました。いずれも500 m版との比較です。

## English

Download **slope-cloud-v2.1.zip** under Assets. V2.1 adds matching 100 m daytime maps for May–October and November–April in Kyushu and nearby islands. The V2.0 maps and validation tables are unchanged. The improvement concerns local spatial contrasts in forests (quality 1). Absolute amounts retain the accuracy of the 500 m product. Quality 4 uses the 500 m values. The maps do not measure ground fog.

[README](https://github.com/zuizui0223/kiri/blob/slope-cloud-v2.1/release/slope-cloud-v2.1/README.md) · [Build and validation](https://github.com/zuizui0223/kiri/actions/runs/52335208188) · zuizui0223 · CC BY 4.0 · Please retain the notices in ATTRIBUTION.md.

SHA-256 (`slope-cloud-v2.1.zip`) `e06cd3082c7116de26e59e3f955d1509e7c02746fd8524f944b63ae83ab7464b`