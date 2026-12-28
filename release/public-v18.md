日本全国の山地を対象とした昼間の低層雲データです。**地表の霧や、雲が植生に接している時間は判定できません。**

Assets の **slope-cloud-v1.8.zip** にGeoTIFF 14点、検証表、日英の説明書、R・Python用の抽出ツールを収録しています。

## V1.8の変更点

- 5〜10月の低層雲総量を日本時間9時と15時に分けた500 m地図 `kiri_slope_cloud_500m_total_morning_afternoon.tif` を追加しました。2時刻の平均はV1.7の季節平均と必ずしも一致しません。季節平均には従来の `kiri_slope_cloud_500m_total_estimate.tif` を使用してください。
- `kiri_points.R` と `kiri_points.py` で調査地点の緯度経度から各層の値と注意事項を手元で一括取得できます。
- 100 m・250 m版を含む既存の地図はV1.7と同じです。

## 検証と限界

気象台144地点で9時・15時の目視下層雲量と比較した平均絶対誤差は2.43ポイントでした。V1.7に共通の時刻差を加えた場合は2.89ポイントです。九州22地点で2.24、標高400 m以上12地点で3.11ポイントでした。

一方、2026年の61空港の雲層報告から近似した雲量に対する誤差はV1.8が4.46、V1.7の季節平均を両時刻に使うと4.25ポイントでした。空港と気象台では雲量の定義と対象期間が異なります。空港のうち標高400 m以上は1地点で、山岳斜面の順位改善は未確認です。

## English

V1.8 adds estimated total low cloud at 09:00 and 15:00 JST for May–October at 500 m across Japan, plus R and Python tools for local extraction at survey points. All previous maps are unchanged. Use the seasonal layer for seasonal means. **This dataset does not measure ground fog.**

Mean absolute error at 144 weather stations was 2.43 percentage points versus 2.89 for V1.7 with a common time adjustment. Against a different 2026 cloud-cover proxy at 61 airports, error was 4.46 versus 4.25 for the unchanged seasonal mean. Improved ranking on mountain slopes remains unconfirmed.

[Build](https://github.com/zuizui0223/kiri/actions/runs/52228402277) · [Airport evaluation](https://github.com/zuizui0223/kiri/actions/runs/52230247132) · [Methods and results](https://github.com/zuizui0223/kiri/tree/44e7cd8caa154703a9d744d96392f0e7bf76f98e/docs/v17-elevation-transfer/physics)

zuizui0223 · CC BY 4.0 · Please retain the notices in ATTRIBUTION.md.

SHA-256 (`slope-cloud-v1.8.zip`) `b51caa15ca815d506f431a0a1d769a0d38f3053065e71f62905c6c00e1819c32`
