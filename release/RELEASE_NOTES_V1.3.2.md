# Release page for slope-cloud-v1.3.2 (text to paste)
Tag: `slope-cloud-v1.3.2`
Title: kiri slope cloud V1.3.2: daytime low-cloud frequency on the mountain slopes of Japan

---

日本の山の斜面に、昼に低い雲がかかる頻度（500 m・100 m）です。**霧のデータではありません。**

**V1.3.1からの変更**
- 10:30の層と100 m版を、ひまわりと韓国の衛星GK2Aの2機から作り直し、精度を上げました。製品づくりに使っていない12の山域すべてで、Landsatとの一致が上がりました（約5 kmの範囲の差の相関 0.40→0.45、約2.5 km 0.31→0.35）。
- ほかの層はV1.3.1と同じです。ひまわりだけの10:30の層も `warm_1030_himawari` として残しました。
- 検証を大きく増やしました：12:00・15:00はVIIRSの1,615場面（74区画すべてで一致）、1時間ごとの層は気象台など149地点の日照計。

**注意**：地上の霧の頻度には換算できません。上空の雲で隠れた時刻（5〜10月の約50%）は「低い雲なし」と数えていますが、その時刻も日照は少なく、晴れではありません。使い方と精度はREADME.mdを見てください。

Share of daytime observations with visible low cloud on the mountain slopes of Japan (500 m and 100 m). **Not a fog dataset.** V1.3.2 rebuilds the 10:30 layer and the 100 m product from two satellites (Himawari and GK2A); agreement with Landsat rises in all 12 mountain areas never used in development (0.40 to 0.45 within ~5 km). Other layers are unchanged from V1.3.1. See README.md for accuracy and limits.

CC BY 4.0. Keep the notices in ATTRIBUTION.md.
