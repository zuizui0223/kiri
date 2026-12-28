# Release page for slope-cloud-v2.1 (text to paste)
Files: artifact `slope-cloud-v2.1` of run 52335208188 (sha256 e06cd3082c7116de26e59e3f955d1509e7c02746fd8524f944b63ae83ab7464b). Do not use runs 52323853238 and 52327221742 (earlier versions).
Tag: `slope-cloud-v2.1`
Title: kiri slope cloud V2.1: low-cloud frequency in Japan, with 100 m daytime maps of Kyushu for summer and winter

---

日本の山の斜面に低い雲がかかる頻度（昼は一年を通して、夜は5〜10月。500 m・250 m・100 m）です。**霧のデータではありません。**

**V2.0からの変更：九州の昼の雲を、夏も冬も100 mにしました**
- 九州と周辺の島の、昼の平均で見えた割合と総量の推定を、5〜10月と11〜4月で同じ100 mの格子にそろえました。「同じ標高での差」と品質が付きます。
- **冬**：500 m版より細かい差を、地形と、冬のSentinel-2とMODISの画像から推定しました。学習に使っていない6山域のLandsatと、周囲約2.5 kmとの差の相関が0.32（冬の500 m版0.23、夏の朝の100 m版0.26、標高だけ0.19）。別の衛星・別の時刻（VIIRS、13時半ごろ）でも、九州15山域のすべてで500 m版より良くなりました。雲の数え方を変えた正解（CFMask）では、夏の100 m版との差は小さく、九州の4山域では同じでした。
- **夏**：公開中の朝の100 m版と昼すぎの250 m版を合わせて、昼の平均にしました。九州7山域のすべてで、500 m版や、合わせる前の2つの地図より、衛星の観測（LandsatとVIIRSの平均）に近くなりました。
- 良くなるのは近くの画素どうしの順番です。雲の量の正しさは500 m版と同じです。
- **冬の雲は、冬の乾きの目印になります。** 標高400 m以上の湿度計32地点で、冬の飽差の予測誤差が、冬の総量を足すと約4割小さくなります。夏の総量では変わりません。
- V2.0までのファイルは、すべてV2.0と同じです。`kiri_points.R`・`kiri_points.py` は、これらの層も読み取ります。

Share of observations with visible low cloud on the mountain slopes of Japan. **Not a fog dataset.** V2.1 adds 100 m daytime maps of Kyushu and nearby islands for May–October and November–April (mean visible share and total estimate, equal-elevation difference, quality). The winter fine differences come from terrain and winter images of Sentinel-2 and MODIS: in six mountain areas not used for training the correlation with winter Landsat within ~2.5 km is 0.32 (500 m winter map 0.23, 100 m summer-morning map 0.26, elevation alone 0.19), and against VIIRS at about 13:30, not used for the map, it is better than the 500 m map in all 15 areas of Kyushu. With another cloud mask (CFMask) the gain over the 100 m summer map is small, and absent in the four Kyushu areas not used for training. The summer map combines the two published fine maps (10:30 and early afternoon) and agrees better with the mean of Landsat and VIIRS than either of them in all seven areas tested. Amounts are as good as in the 500 m maps, not better. Winter cloud also marks winter dryness: at 32 humidity stations above 400 m it lowers the error of the predicted winter vapour pressure deficit by about 40%, which the summer map does not. All V2.0 files are unchanged.

CC BY 4.0. Keep the notices in ATTRIBUTION.md.
