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

日本の山岳9局で両版に共通する6時刻を平均した地図を比較すると、平均絶対誤差は2.58から1.77ポイントに減りました。6局は補正決定にも使用したため独立検証ではありません。雪の多い山の冬は未検証です。屋久島の太忠岳では写真からの推定値を上回りました。同じ山の同標高地点の順位、近距離の生育地の差、霧水量、連続湿潤時間の推定には使えません。

[旧版v1.0の公開記録](https://github.com/zuizui0223/kiri/releases/tag/realfog-japan-v1.0)は再現用です。過去のv1.0による解析はv1.1の検証に含めていません。

## 写真による確かめ（2026年12月30日）

国立公園のライブカメラの写真から読んだ霧（[写真から推定した山岳斜面の霧頻度 v1.0](../../data/slope-fog-photos-v1.0/README.md)）と、同じ時刻・同じ標高のRealFog Japan v1.1を比べました。どの写真も、RealFogの作成には使っていません。9・12・15時の値です。写真側の霧頻度は、斜面の遮蔽率を観測局の視程記録で補正した推定値です。基準判読はAI（Claude）が行い、人による検証は未実施です。

| 斜面 | 上部：写真 | 上部：RealFog | 中腹：写真 | 中腹：RealFog | 時刻ごとの見分け（AUC） |
|---|---:|---:|---:|---:|---:|
| **屋久島 太忠岳** | 36.9% | **51.1%** | 32.1% | **47.3%** | 0.84 |
| 霧島 韓国岳 | 34.5 | 34.0 | 30.1 | 29.4 | 0.91 |
| 九重 三俣山 | 34.0 | 30.8 | 17.9 | 20.7 | 0.89 |
| 阿蘇 根子岳 | 20.5 | 17.3 | 11.9 | 9.5 | 0.93 |
| **大山 烏ヶ山** | 39.3 | **23.7** | 29.0 | **19.7** | 0.88 |
| 大山 大山寺側 | 43.1 | 36.1 | 35.0 | 29.2 | 0.88 |
| 蒜山三座 | 18.3 | 24.3 | 15.4 | 13.7 | 0.93 |
| 穂高（上高地から） | 32.7 | 37.5 | 20.0 | 26.7 | 0.89 |

上部は一番高い2つの標高帯、中腹は標高の真ん中の3分の1です。ずれは平均6.2ポイントでした。

- **屋久島・太忠岳の撮影斜面では過大推定です。** 屋久島をほかの山と比べる時は、写真の値を使うか、屋久島を除いても結論が変わらないかを確かめてください。
- **朝と午後の比較は控えてください。** 5〜10月の9時から15時の変化は、屋久島で写真+19ポイントに対しRealFogは+1、烏ヶ山で+2に対し−6でした。
- **値の幅の目安**：8つの斜面のずれから、対数オッズで±0.40（約3分の2）、±0.88（95%）です。たとえば19%なら14〜26%、9〜35%です。同じ山の値は、まとめて上か下に動くと考えてください。
- 写真の霧の割合にも、見えない割合を視程1 km未満に直す時の不確かさがあります。夜は確かめていません。

*Against photographs of eight slopes, v1.1 differs by 6.2 points on average (AUC 0.89). It is too high on Yakushima and too low at Karasugasen (Mt. Daisen). Avoid comparing morning with afternoon.*

## 引用

zuizui0223 (2026). [Kiri RealFog Japan v1.1: share of hours in fog on the mountains of Japan, 1991–2020](https://github.com/zuizui0223/kiri/releases/tag/realfog-japan-v1.1). [CITATION.cff](../../release/realfog-japan-v1.1/CITATION.cff) · [出典と利用条件](../../release/realfog-japan-v1.1/ATTRIBUTION.md)
