# Release page for slope-cloud-v1.8.1 (text to paste)
Tag: `slope-cloud-v1.8.1`
Title: kiri slope cloud V1.8.1: daytime low-cloud frequency on the mountain slopes of Japan (500 m, 250 m and 100 m)

---

日本の山の斜面に、昼に低い雲がかかる頻度（500 m・250 m・100 m）です。**霧のデータではありません。**

**V1.8からの変更：朝と昼すぎの総量の水準を直しました**
- V1.8では、朝（9時）と昼すぎ（15時）の総量の平均が、5〜10月の総量の推定と少しずれていました（平均0.5ポイント）。V1.8.1では一致します。`kiri_slope_cloud_500m_total_morning_afternoon.tif` を使っている方は置き換えてください。
- 作るのに使っていない空港64地点の通報（2020〜2025年）で、誤差は4.43→4.28ポイント。「昼すぎ−朝」の差の誤差は1.91ポイントで、全国共通の差（2.50）より小さくなりました。気象台144地点では2.4、九州22地点で2.2、標高400 m以上の12地点で3.0ポイントです。空港の雲量は近似で、ほとんどが低地です。
- 説明書に、山の乾きとの関係を足しました。標高400 m以上の湿度計102地点で、低い雲の割合を使うと、雨のない日の昼の飽差の予測誤差が0.197→0.140 kPaに下がります（雲と飽差は違う年）。
- ほかの地図はV1.7・V1.8と同じです。

Share of daytime observations with visible low cloud on the mountain slopes of Japan (500 m, 250 m and 100 m). **Not a fog dataset.** V1.8.1 corrects the level of the 09:00 and 15:00 JST totals so that their mean equals the May–October total estimate (V1.8 differed by 0.5 points on average). At 64 airports not used for the maps the error fell from 4.43 to 4.28 percentage points. Please replace `kiri_slope_cloud_500m_total_morning_afternoon.tif`; all other maps are the same as in V1.7 and V1.8.

CC BY 4.0. Keep the notices in ATTRIBUTION.md.
