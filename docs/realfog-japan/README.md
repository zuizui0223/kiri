# RealFog Japan v1.0 | 全国の霧頻度

[**全国データをダウンロード（ZIP・50 MB）**](https://github.com/zuizui0223/kiri/releases/download/realfog-japan-v1.0/realfog-japan-v1.0.zip) · [正式リリース](https://github.com/zuizui0223/kiri/releases/tag/realfog-japan-v1.0) · [補正前後の比較表](https://github.com/zuizui0223/kiri/releases/download/realfog-japan-v1.0/comparison.csv) · [SHA-256](https://github.com/zuizui0223/kiri/releases/download/realfog-japan-v1.0/realfog-japan-v1.0.zip.sha256)

地上視程が1 km未満となる霧の頻度を1991〜2020年の標本日から推定しました。雨を伴う場合も含みます。衛星で低い雲を捉える [Slope Cloud V2.2](../../README.md) とは対象が異なります。

![全国12面の霧頻度地図。両季節とも全国平均は6時刻のうち03時が最も高く、12時が最も低い。](realfog-japan.png)

## 標高600 m未満では使わないでください

公開後に、日本の観測局197か所で地図の値を確かめました（1996〜2021年のうち8年、12月29日）。

| 標高 | 局 | 実測 | v1.0（補正あり） | v1.0（補正なし） | 場所ごとの相関 |
|---|---:|---:|---:|---:|---:|
| 200 m未満 | 180 | 0.48% | 2.97% | 1.47% | 0.44 |
| 200〜600 m | 8 | 0.46% | 2.33% | 1.20% | −0.24 |
| 600 m以上 | 9 | 12.6% | 11.7% | 7.7% | 0.97 |

山頂の6局で決めた補正を、低地にも同じ強さでかけたことが原因です。低地では補正なしの値も多めで、霧の多い盆地（人吉、津山、新庄など）を見落とします。下の全国平均の表も、低地の過大な値を含みます。[点検の記録](https://github.com/zuizui0223/kiri/blob/analysis/v1.3-cloud-position-20261226/docs/REALFOG6_RESULTS.md)

## 夕方や夜の霧を調べる

夕方は第5バンド（18時）、夜は第6バンド（21時）、明け方は第1バンド（03時）を使います。時刻は日本時間で、18時は日没に連動しません。全国の有効画素を等重みで平均した補正後の推定頻度を示します。

| 季節 | 1 · 03時 | 2 · 09時 | 3 · 12時 | 4 · 15時 | 5 · 18時 | 6 · 21時 |
|---|---:|---:|---:|---:|---:|---:|
| 5〜10月 | 10.77% | 6.17% | 4.53% | 4.74% | 6.55% | 8.38% |
| 11〜4月 | 6.21% | 4.04% | 2.50% | 2.69% | 4.02% | 4.59% |

各季節90日、合計180日を抽出し、同じ標本日で6時刻を比較しました。各時刻の頻度から連続した霧の持続時間や霧日数は求められません。

## GeoTIFFを読む

1. 5〜10月は `may-oct`、11〜4月は `nov-apr` のファイルを選びます。主データは `_corrected_500m.tif`、補正前は `_uncorrected_500m.tif` です。
2. 有効な値を100で割ると％になります。65535は欠測です。格子はWGS84、0.005度、全国1,532,282画素です。
3. QGISではバンドを指定し、季節を比較するときは同じ色範囲を使います。Pythonで暖候期の18時を読む例を示します。

```python
import rasterio
with rasterio.open("RealFog_Japan_may-oct_corrected_500m.tif") as src:
    evening_pct = src.read(5, masked=True).astype("float32") / 100
```

## 補正と精度

日本の山岳6局で1局ずつ除外して評価した結果、季節別の平均絶対誤差は5.60から2.57ポイントに減りました。公開版は6局すべてで決めた補正値＋0.755を各時刻の対数オッズに加え、空間補間と平均を行っています。6局の結果には補正の選択に使った情報が含まれます。

雲仙岳では補正後に過大推定となりました。標高700 m前後の中腹や標高帯をまたぐ比較では補正前の地図でも結論を確認してください。同じ山の同標高の斜面間の違いは未検証です。

[検証記録](https://github.com/zuizui0223/kiri/blob/realfog-japan-v1.0/docs/REALFOG5_RESULTS.md) · [データ仕様](https://github.com/zuizui0223/kiri/blob/realfog-japan-v1.0/release/realfog-japan-v1.0/README.md) · [出典](https://github.com/zuizui0223/kiri/blob/realfog-japan-v1.0/release/realfog-japan-v1.0/ATTRIBUTION.md) · [作図コード](render_real.py)

## 引用

zuizui0223 (2026). [Kiri RealFog Japan v1.0, 1991–2020](https://github.com/zuizui0223/kiri/releases/tag/realfog-japan-v1.0).
