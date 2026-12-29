# Kiri RealFog Japan v1.1 | 標高600 m以上の山地

**標高600 m未満は欠測です。v1.0で穴埋めしないでください。** 低地での過大推定を確認し、今回の配布範囲を山地に限定しました。

[全国山地版 ZIP](https://github.com/zuizui0223/kiri/releases/download/realfog-japan-v1.1/realfog-japan-v1.1.zip) · [使い方と精度](https://github.com/zuizui0223/kiri/blob/realfog-japan-v1.1/release/realfog-japan-v1.1/README.md)

- 地上視程1 km未満の霧と、雨のない霧の推定頻度。1991〜2020年、約500 m、344,609画素。月別12か月、季節別・時刻別（日本時間0時から3時間ごと）。時刻別はv1.0とバンド番号が異なります。18時は第7バンドです。
- 地形の標高に合わせて補正量を調整。国内600 m以上の9局で共通6時刻の平均絶対誤差はv1.0の2.58から1.77ポイントに減りました。6局を補正に使用しており独立検証ではありません。
- 離れた山や時期の比較向けです。同じ山の同標高の斜面差や近接地点の生育地比較には使えません。雪の多い山の冬と屋久島山頂は未検証です。
- データはCC BY 4.0。出典は同梱のATTRIBUTION.mdを参照してください。

**Mountain dataset only.** No data below 600 m. Do not fill these areas with v1.0. This release includes monthly and three-hourly estimates of fog and fog without rain. The ZIP contains 10 GeoTIFFs, checksums, citations and R/Python examples.

[計算・検証記録](https://github.com/zuizui0223/kiri/blob/5d3aa15551950ea255a58130660c93ca81488a37/docs/REALFOG6_RESULTS.md)