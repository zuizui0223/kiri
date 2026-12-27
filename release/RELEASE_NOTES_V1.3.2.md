# Release page for slope-cloud-v1.3.2 (text to paste)
Tag: `slope-cloud-v1.3.2`
Title: kiri slope cloud V1.3.2: daytime low-cloud frequency on the mountain slopes of Japan

---

日本の山の斜面に、昼に低い雲がかかる頻度（500 m・100 m）です。**霧のデータではありません。**

**訂正：V1.3.1の1時間ごとの層（`kiri_slope_cloud_hourly_500m.tif`）に誤りがありました**
- 北〜東向きの海岸から約2 km以内の約1.5万画素で低すぎ、残雪のある高山の約900画素で高すぎました（どちらも10ポイント以上）。V1.3.2で直しました。このファイルを使った解析は、差し替えてください。V1.3.1のほかのファイルには影響ありません。

**V1.3.1からの変更**
- 5〜10月の層と100 m版を、ひまわりと韓国の衛星GK2Aの2機から作り直しました。10:30は、製品づくりに使っていない12の山域すべてで、Landsatとの一致が上がりました（約5 kmの範囲の差の相関 0.41→0.45、約2.5 km 0.32→0.36）。12:00と15:00の改善はごく小さく、8:00は独立には確かめていません。
- 年・季節・風向き別の層は変えていません。
- 検証を大きく増やしました：12:00・15:00はVIIRSの1,615場面（72区画すべてで同じ向き）、1時間ごとの層は気象台など149地点の日照計。

**注意**：地上の霧の頻度には換算できません。上空の雲で隠れた時刻（5〜10月の約50%）は「低い雲なし」と数えていますが、その時刻も日照は少なく、晴れではありません。使い方と精度はREADME.mdを見てください。

Share of daytime observations with visible low cloud on the mountain slopes of Japan (500 m and 100 m). **Not a fog dataset.** **Correction:** the hourly file in V1.3.1 was too low within about 2 km of coasts facing north to east (about 15,000 pixels) and too high on high mountains with late snow (about 900 pixels); please replace it. V1.3.2 also rebuilds the May–October layers and the 100 m product from two satellites (Himawari and GK2A): at 10:30, agreement with Landsat rises in all 12 mountain areas never used in development (0.41 to 0.45 within ~5 km). See README.md for accuracy and limits.

CC BY 4.0. Keep the notices in ATTRIBUTION.md.
