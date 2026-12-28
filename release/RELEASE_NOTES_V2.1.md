# Release page for slope-cloud-v2.1 (text to paste)
Files: artifact `slope-cloud-v2.1` of run RUN (sha256 SHA).
Tag: `slope-cloud-v2.1`
Title: kiri slope cloud V2.1: low-cloud frequency in Japan, with a 100 m winter map of Kyushu

---

日本の山の斜面に低い雲がかかる頻度（昼は一年を通して、夜は5〜10月。500 m・250 m・100 m）です。**霧のデータではありません。**

**V2.0からの変更：九州の冬の100 m版を追加しました**
- **九州と周辺の島の、冬半年（11〜4月）の昼の低い雲を100 mにしました。** 朝10:30、昼の平均、総量の推定の3層と、「同じ標高での差」、品質です。地形と、冬のSentinel-2とMODISの画像から、500 m版より細かい差を推定しました。
- 確かめ：学習に使っていない6山域のLandsatと、周囲約2.5 kmとの差の相関が0.32（冬の500 m版0.23、夏の100 m版0.26、標高だけ0.19）。雑音を補正すると0.87です。雲の数え方を変えた正解（CFMask）では、夏の100 m版との差は小さく、九州の4山域では同じでした。雲の量の正しさは500 m版と同じです。
- **冬の雲は、冬の乾きの目印になります。** 標高400 m以上の湿度計32地点で、冬の飽差の予測誤差が、冬の総量を足すと約4割小さくなります。夏の総量では変わりません。
- V2.0までのファイルは、すべてV2.0と同じです。`kiri_points.R`・`kiri_points.py` は、この層も読み取ります。

Share of observations with visible low cloud on the mountain slopes of Japan. **Not a fog dataset.** V2.1 adds a 100 m map of Kyushu for November–April by day (10:30 JST, daytime mean, daytime total), with an equal-elevation difference and a quality file. The fine differences come from terrain and winter images of Sentinel-2 and MODIS. In six mountain areas not used for training, the correlation with winter Landsat within ~2.5 km is 0.32 (500 m winter map 0.23, 100 m summer map 0.26, elevation alone 0.19), or 0.87 after correcting for noise. With another cloud mask (CFMask) the gain over the 100 m summer map is small, and absent in the four areas of Kyushu. Amounts are as good as in the 500 m map, not better. Winter cloud also marks winter dryness: at 32 humidity stations above 400 m it lowers the error of the predicted winter vapour pressure deficit by about 40%, which the summer map does not. All V2.0 files are unchanged.

CC BY 4.0. Keep the notices in ATTRIBUTION.md.
