# Release page for slope-cloud-v1.5 (text to paste)
Tag: `slope-cloud-v1.5`
Title: kiri slope cloud V1.5: daytime low-cloud frequency on the mountain slopes of Japan (500 m, 250 m and 100 m)

---

日本の山の斜面に、昼に低い雲がかかる頻度（500 m・250 m・100 m）です。**霧のデータではありません。**

**V1.3.2からの変更**
- **朝10:30の100 m版の細かさを上げました。** NASAの衛星Terraの250 m画像（MODIS、2001〜2019年）を足しました。一度も使っていない14の山域の森林で、Landsatとの相関は、約2.5 kmの範囲で0.409→0.426、500 m画素の中で0.271→0.280です。
- **昼すぎ（13時ごろ）の250 m版を追加しました。** 衛星Aquaの250 m画像から作りました。同じ14山域で、別の衛星VIIRSとの相関は0.586で、500 m版（0.459）や朝の100 m版（0.526）より良く合います。
- 500 m版と1時間ごとの層は、V1.3.2と同じファイルです。V1.4は実験の名前で、公開版はありません。

**注意**：100 m版と250 m版は推定で、確かめたのは森林だけです。農地・草地・岩場・市街地（品質が2）は未検証です。地上の霧の頻度には換算できません。使い方と精度はREADME.mdを見てください。

Share of daytime observations with visible low cloud on the mountain slopes of Japan (500 m, 250 m and 100 m). **Not a fog dataset.** V1.5 sharpens the 100 m map (10:30) with daily 250 m images of the Terra satellite and adds a 250 m map for the early afternoon (about 13:00) from the Aqua satellite. Both were confirmed in 14 mountain areas never used before: 0.409 to 0.426 against Landsat, and 0.586 against VIIRS (500 m product: 0.459). The 500 m and hourly files are the same as in V1.3.2. The fine maps are estimates checked in forest only. See README.md for accuracy and limits.

CC BY 4.0. Keep the notices in ATTRIBUTION.md.
