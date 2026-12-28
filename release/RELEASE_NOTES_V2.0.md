# Release page for slope-cloud-v2.0 (text to paste)
Files: artifact `slope-cloud-v2.0` of run 52306757993 (sha256 ed92646c7042804ff6ff9c7559210ec004005121c401597062f5ee43531f3e39). Do not use runs 52304396535 and 52305800883 (snow band and a caution not final).
Tag: `slope-cloud-v2.0`
Title: kiri slope cloud V2.0: low-cloud frequency on the mountain slopes of Japan, by day through the year and at night from May to October (500 m, 250 m and 100 m)

---

日本の山の斜面に低い雲がかかる頻度（昼は一年を通して、夜は5〜10月。500 m・250 m・100 m）です。**霧のデータではありません。**

**V1.9からの変更：冬半年（11〜4月）の昼の低い雲を追加しました**
- **冬半年と11月〜4月の月ごとの地図**：ひまわり8・9号の毎日の画像（10:30、12:00、15:00。2020〜2026年）から作りました。見えた割合、総量の推定、月ごとの総量、「同じ標高での差」、品質の5種類です。
- **冬と夏では、雲の多い所が違います。** 九州では、1月は背振・英彦山・屋久島に多く、尾鈴山など太平洋側で少なくなります。夏の地図は冬の代わりになりません（「同じ標高での差」の相関0.40、九州0.53）。
- 確かめ：気象台の目視88地点との誤差は2.2ポイント（夏の地図を流用すると6.0）、九州22地点で2.2ポイントです。地図作りに使っていない九州95地点の日照時間とも合いました（1月の相関 −0.95）。
- 雪の多い所（北海道、本州の日本海側、高い山など、陸の約53%）は値がありません。九州はほぼ全域にあります。
- 冬の夜の層はありません。冬は昼と夜の模様が似ているので、冬の夜には冬の昼の地図を使ってください。
- V1.9までのファイルは、すべてV1.9と同じです。`kiri_points.R`・`kiri_points.py` は冬の層も読み取ります。

Share of observations with visible low cloud on the mountain slopes of Japan (500 m, 250 m and 100 m). **Not a fog dataset.** V2.0 adds the cold half of the year (November–April) by day, from daily Himawari images of 2020–2026: visible share, total estimate, six monthly totals, equal-elevation difference and quality. Winter cloud sits in other places than summer cloud (correlation of the equal-elevation patterns 0.40, Kyushu 0.53). Mean error against observers at 88 weather stations 2.2 points (6.0 when the May–October map is used instead), at 22 stations in Kyushu 2.2; sunshine normals at 95 stations in Kyushu, not used for the maps, agree (correlation −0.95 in January). Places with much snow (about 53% of the land) have no value; Kyushu is almost complete. There is no winter night layer: in winter the patterns of day and night are alike. All V1.9 files are unchanged.

CC BY 4.0. Keep the notices in ATTRIBUTION.md.
