# RealFog Japan v1.1 | 標高600 m以上の山地の霧

[**データ一式（ZIP・36 MB）**](https://github.com/zuizui0223/kiri/releases/download/realfog-japan-v1.1/realfog-japan-v1.1.zip) · [正式リリース](https://github.com/zuizui0223/kiri/releases/tag/realfog-japan-v1.1) · [SHA-256](https://github.com/zuizui0223/kiri/releases/download/realfog-japan-v1.1/realfog-japan-v1.1.zip.sha256) · [データ仕様と検証](../../release/realfog-japan-v1.1/README.md)

地上視程1 km未満の霧の推定頻度を、1991〜2020年、約500 m格子で収録しました。対象は地形データ上の標高が600 m以上の344,609画素です。離れた山や、同じ山の季節・時刻を比較するためのデータです。

> [!WARNING]
> **標高600 m未満ではRealFog Japan v1.0を使用しないでください。** 標高200 m未満の180局で、霧の頻度は実測0.48%に対して補正後2.97%、補正前も1.47%でした。低地の過大推定は補正を外しても残ります。欠測は霧ゼロを意味しません。
>
> **Do not use RealFog Japan v1.0 below 600 m.** Both corrected and uncorrected estimates overstate lowland fog frequency.

## すべての霧

![標高600 m以上の8時刻の霧頻度。5〜10月は03時、11〜4月は06時の山地平均が最も高い。](realfog-japan.png)

## 雨のない霧

![標高600 m以上の雨のない霧の季節別・時刻別推定頻度。](rain-free.png)

数値は各時刻の有効画素の単純平均です。2枚で同じ色尺度を使用しています。対象範囲が違うため、旧版の全国平均と直接比較できません。

## 読み取り方

- `fog` は雨を伴う場合を含む霧、`fog_without_rain` は雨のない霧。季節・年のファイルは第1バンドが5〜10月、第2バンドが11〜4月、第3バンドが年平均です。
- `by_month` は1月〜12月の順です。`by_hour` は季節ごとに次の8バンドが入っています。**18時は旧版の第5バンドから第7バンドに変更**しました。

| 日本時間 | 00 | 03 | 06 | 09 | 12 | 15 | 18 | 21 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| バンド | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |

頻度の生の整数値は65535を除外し、0.0001倍すると割合、100で割ると％になります。倍率を自動適用するソフトでは二重換算に注意してください。品質区分 `flag` は0が対象外、1が600〜2,000 m、2が2,000 m超です。

```python
import rasterio
with rasterio.open("RealFog_Japan_v1.1_fog_by_hour_may-oct.tif") as src:
    evening_pct = src.read(7, masked=True).astype("float32") / 100
```

[地点抽出のPython例](../../release/realfog-japan-v1.1/example.py) · [R例](../../release/realfog-japan-v1.1/example.R) · [作図コード](render_real.py)

## 検証と適用範囲

日本の山岳9局で両版に共通する6時刻を平均した地図を比較すると、平均絶対誤差は2.58から1.77ポイントに減りました。6局は補正決定にも使用したため独立検証ではありません。雪の多い山の冬と屋久島の山頂は未検証です。同じ山の同標高地点の順位、近距離の生育地の差、霧水量、連続湿潤時間の推定には使えません。

[旧版v1.0の公開記録](https://github.com/zuizui0223/kiri/releases/tag/realfog-japan-v1.0)は再現用です。過去のv1.0による解析はv1.1の検証に含めていません。

## 引用

zuizui0223 (2026). [Kiri RealFog Japan v1.1: share of hours in fog on the mountains of Japan, 1991–2020](https://github.com/zuizui0223/kiri/releases/tag/realfog-japan-v1.1). [CITATION.cff](../../release/realfog-japan-v1.1/CITATION.cff) · [出典と利用条件](../../release/realfog-japan-v1.1/ATTRIBUTION.md)
