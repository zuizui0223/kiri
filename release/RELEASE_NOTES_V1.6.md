# Release page for slope-cloud-v1.6 (text to paste)
Tag: `slope-cloud-v1.6`
Title: kiri slope cloud V1.6: daytime low-cloud frequency on the mountain slopes of Japan (500 m, 250 m and 100 m)

---

日本の山の斜面に、昼に低い雲がかかる頻度（500 m・250 m・100 m）です。**霧のデータではありません。**

**V1.5からの変更：低い雲の「総量の推定」を追加しました**（`kiri_slope_cloud_500m_total_estimate.tif`）
- これまでの `warm` は、上空の雲で隠れた時刻（約50%）を「低い雲なし」と数えるので、量としては大きく下回っていました。
- 気象台の人が目で見た下層雲量の記録から、隠れた時刻に低い雲がある割合（標高とともに57%から増える）を求めて足しました。式に使っていない75地点で、誤差は平均3.0ポイントです（`warm` は28.0ポイント）。
- 全国や山どうしの比較、雲の量には総量の推定を、1つの山の中の違いには「同じ標高での差」や100 m版・250 m版を使ってください。標高と雲の関係を調べる目的には、総量の推定を使わないでください（式が標高を含みます）。
- ほかのファイルはV1.5と同じです。

Share of daytime observations with visible low cloud on the mountain slopes of Japan (500 m, 250 m and 100 m). **Not a fog dataset.** V1.6 adds an estimate of the total low-cloud amount, including low cloud hidden under high cloud, based on low-cloud amounts recorded by eye at Japanese weather stations. At 75 stations not used for the formula the mean error is 3.0 percentage points (`warm`: 28.0). Use it to compare regions or for the amount itself, not to study how cloud changes with elevation, because the formula contains elevation. All other files are the same as in V1.5.

CC BY 4.0. Keep the notices in ATTRIBUTION.md.
