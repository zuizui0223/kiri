日本全国の山地を対象とした昼間の低層雲データです（500 m・250 m・100 m）。地表の霧や植生への雲の接触は判定できません。

**V1.8をお使いの方は、Assets の slope-cloud-v1.8.1.zip から `kiri_slope_cloud_500m_total_morning_afternoon.tif` を取り出し、差し替えてください。** その他の地図はV1.8と同じです。

## 修正内容

V1.8では9時と15時の低層雲総量の平均が、5〜10月の季節平均より約0.49ポイント低くなっていました。V1.8.1では両時刻に値のある1,534,505画素で、季節平均とのずれを最大0.005ポイントに抑えました。15時と9時の差の変化は最大0.01ポイントです。

## 検証

- 2020〜2025年の空港64地点の通報から近似した雲量に対する平均絶対誤差は、V1.8の4.43から4.28ポイントに下がりました。空港の多くは低地です。
- 気象台の目視観測と比較した平均絶対誤差は全国144地点で2.42、九州22地点で2.23、標高400 m以上の12地点で2.95ポイントでした。
- 標高400 m以上の湿度観測102地点で、低層雲の割合を使うと、雨のない日の昼の飽差の予測誤差が0.197から0.140 kPaに下がりました。雲と飽差の観測年は異なります。詳しくは同梱の説明書をご覧ください。

## English

V1.8.1 corrects the 500 m estimates of total low cloud at 09:00 and 15:00 JST across Japan. Their mean now agrees with the May–October seasonal estimate to within 0.005 percentage points. Please replace `kiri_slope_cloud_500m_total_morning_afternoon.tif`. All other maps remain unchanged from V1.8. The data do not indicate ground fog.

Mean absolute error against a low-cloud proxy at 64 mostly lowland airports fell from 4.43 to 4.28 percentage points. The comparison covers 2020–2025.

[Build and validation](https://github.com/zuizui0223/kiri/actions/runs/52244430196) · zuizui0223 · CC BY 4.0 · Please retain the notices in ATTRIBUTION.md.

SHA-256 (`slope-cloud-v1.8.1.zip`) `d389af83e475773d23d56627fe3a95900f6524ae860988f69b4c047b8eee48c9`
