# Release page for slope-cloud-v1.7 (text to paste)
Tag: `slope-cloud-v1.7`
Title: kiri slope cloud V1.7: daytime low-cloud frequency on the mountain slopes of Japan (500 m, 250 m and 100 m)

---

日本の山の斜面に、昼に低い雲がかかる頻度（500 m・250 m・100 m）です。**霧のデータではありません。**

**V1.6からの変更：低い雲の「総量の推定」を地域に合わせ、月ごとの地図を追加しました**
- **5〜10月の総量**（`kiri_slope_cloud_500m_total_estimate.tif`）：V1.6は、気象台の目視より九州で約2.6ポイント多く、南西諸島で少なめでした。まわりの地点との差で直しました。40 km以内の地点を抜いた予測の誤差は、九州で3.1→2.1ポイント、全国で2.8→2.2ポイントです。
- **月ごとの総量**（`kiri_slope_cloud_500m_total_by_month.tif`、5月〜10月の6層、新しいファイル）：誤差は九州で2.7ポイント、全国で2.8ポイントです（5〜10月の地図を各月に使うと6.8と5.1）。梅雨・盛夏・秋の違いや、開花期・成長期の雲を調べられます。
- 月で変わるのは雲の量と、約16 kmより大きな模様だけです。細かい模様はどの月も同じです。南西諸島（北緯30度より南）では、月ごとの地図は5〜10月の地図より良いとは言えません。
- 農地・草地などの森林以外の土地も確かめました。森林と混ざる500 m画素では、ずれの平均は0ポイントで、値は変えていません。
- ほかのファイルはV1.6と同じです。V1.6の総量の推定を使った方は、差し替えてください。

Share of daytime observations with visible low cloud on the mountain slopes of Japan (500 m, 250 m and 100 m). **Not a fog dataset.** V1.7 adjusts the estimate of the total low-cloud amount by region and adds one map for each month from May to October. Predicting each weather station without those within 40 km, the mean error falls from 3.1 to 2.1 percentage points in Kyushu and from 2.8 to 2.2 over Japan; the monthly maps have a mean error of 2.7 and 2.8 points (6.8 and 5.1 when the May–October map is used for every month). Only the amount and patterns broader than about 16 km change from month to month. South of 30° N the monthly maps are not better than the May–October map. All other files are the same as in V1.6.

CC BY 4.0. Keep the notices in ATTRIBUTION.md.
