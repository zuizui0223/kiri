# Release page for slope-cloud-v1.9 (text to paste)
Tag: `slope-cloud-v1.9`
Title: kiri slope cloud V1.9: low-cloud frequency on the mountain slopes of Japan by day and at night (500 m, 250 m and 100 m)

---

日本の山の斜面に、昼と夜に低い雲がかかる頻度（500 m・250 m・100 m）です。**霧のデータではありません。**

**V1.8からの変更：夜の低い雲を追加し、朝と昼すぎの総量の水準を直しました**
- **夜（午前1時半ごろ、5〜10月）の低い雲**：3機の衛星の赤外画像（375 m、2023〜2026年）から作りました。見えた割合、総量の推定、月ごとの総量、「同じ標高での差」、品質の5種類です。
- **昼と夜では、雲の多い所が違います。** 昼は山の上ほど多く、夜は盆地や谷に多くなります。「同じ標高での差」の相関は0.23しかなく、昼の地図は夜の代わりになりません。
- 確かめ：空港52地点の通報で、昼の版と同等以上に見分けました。月明かりの画像（別の原理）とは「同じ標高での差」の相関が0.60（満月に近い晩なら0.72）、74区画すべてで正でした。気象台の目視（3時）との誤差は3.1ポイント、九州で2.5ポイントです。
- **朝（9時）と昼すぎ（15時）の総量**の水準を直しました。V1.8では平均0.5ポイント低くなっていました。この層を使っている方は置き換えてください。
- `kiri_points.R`・`kiri_points.py` は夜の層も読み取ります。ほかの昼の地図はV1.7・V1.8と同じです。
- 夜の地図は1時半ごろだけです。夜明けの霧は、これより多い可能性があります。雲が地面に触れているかは分かりません。

Share of observations with visible low cloud on the mountain slopes of Japan by day and at night (500 m, 250 m and 100 m). **Not a fog dataset.** V1.9 adds low cloud at about 01:30 JST (May–October, 2023–2026) from the 375 m thermal bands of Suomi-NPP, NOAA-20 and NOAA-21: visible share, total estimate, monthly totals, equal-elevation difference and quality. Cloud sits in other places at night than by day (correlation of the equal-elevation patterns 0.23), in basins and valleys rather than on upper slopes. It was checked against airport reports, observers at 03:00 JST (mean error 3.1 points at 76 stations) and moonlit images, a different principle (correlation 0.60, or 0.72 near full moon; positive in all 74 cells). V1.9 also corrects the level of the 09:00 and 15:00 JST totals (V1.8 was 0.5 points low on average). All other daytime maps are the same as in V1.7 and V1.8.

CC BY 4.0. Keep the notices in ATTRIBUTION.md.
