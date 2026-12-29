# kiri slope cloud V2.2

## 日本全国の夏冬の低層雲地図

V2.1の九州版と同じ手法で、日中の低層雲を全国の0.001度格子（約100 m）に拡張しました。V2.1の地図と検証CSVはすべて残しています。従来の層と観測期間の説明は README_V21.md を参照してください。夜間は引き続き5〜10月の500 m版です。地上の霧や植生への雲の接触は判定できません。

| 新規ファイル | バンドの順序 |
|---|---|
| `kiri_slope_cloud_100m_japan_may_oct.tif` | 5〜10月の昼に見えた低層雲の割合、遮蔽を補正した総量推定 |
| `kiri_slope_cloud_100m_japan_nov_apr.tif` | 11〜4月の10時30分に見えた割合、昼に見えた割合、遮蔽を補正した総量推定 |
| 各期間の `_equal_elevation_difference.tif` | 昼に見えた割合と周囲の同標高平均の差 |
| 各期間の `_quality.tif` | 1 森林の検証手法、2 その他の土地、3 入力を限定した森林、4 500 m版で補完、0 欠測 |

季節の比較には総量のバンドを使ってください。頻度と差は格納値に0.0001を一度だけ掛けます。欠測は頻度65535、差−32768です。積雪等の影響で、夏の有効画素は36,102,953、冬は17,545,873です。両季節とも品質1の画素は10,477,739です。位置誤差が100 mを超える記録の局所差は慎重に扱ってください。

## 地点抽出と検証

経度 lon、緯度 lat（WGS84）を含むCSVから、下記のいずれかで抽出できます。100 mはその地点の画素、500 mの頻度は周囲3×3画素の平均です。100 mの季節別品質は land_100m_may_oct と land_100m_nov_apr、従来の10時30分版は land_100m です。

```
python kiri_points.py points.csv out.csv .
Rscript kiri_points.R points.csv out.csv .
```

開発・検証に使った山域と重ならない領域で、Landsatの雲判定と同日のTerraの雲頂気圧（680 hPa以上）を組み合わせて比較しました。森林の可視低層雲頻度の平均絶対誤差と山域内順位が同時に改善したのは夏15/15、冬9/12山域です。平均誤差の減少はそれぞれ0.032、0.036ポイントです。冬は800 hPa以上に絞ると誤差改善の95%区間にゼロが入ります。雲頂気圧は粗く、観測時刻も完全には一致しません。遮蔽下の総量の正確さはこの比較から判断できません。

当初の反射率による積雪候補判定は全画素を除外したため、採点前にLandsat品質フラグへ変更しました。雪の割合5%以下、60観測以上、標高200 m以上、品質1の条件で評価しました。手順・条件別結果は [検証記録](https://github.com/zuizui0223/kiri/tree/fcfa7d8d325055ecafcc8f2acbf558387449b166/docs/japan-v21) にあります。

## Japan seasonal daytime maps

The new Japan layers use the V2.1 Kyushu method and a common 0.001° WGS84 grid. All V2.1 rasters and their documentation remain available in this package. The accompanying scripts now use the Japan seasonal layers. See README_V21.md for earlier products. The new summer file contains daytime visible frequency and estimated total, in that order. The winter file adds a 10:30 visible band before those two. Use the last band for cross-season comparisons. The difference layers compare visible frequency with nearby locations at similar elevation. Apply scale 0.0001 only once. Mask frequency 65535 and difference −32768 before scaling. Quality codes are 1 forest method tested here, 2 other land, 3 forest with limited inputs, 4 coarse fallback, 0 missing. Snow limits winter coverage.

In held-out forest windows, the 100 m layers reduced mean absolute error by 0.032 and 0.036 percentage points in summer and winter respectively against a Landsat and Terra cloud-top proxy. Both error and rank improved in 15/15 summer and 9/12 winter areas. The winter error improvement is uncertain with a stricter pressure threshold. The original spectral snow screen excluded every pixel and was replaced before scoring by Landsat QA snow at the same 5% cutoff. The test concerns visible low cloud. It cannot verify total amounts under high clouds or ground fog.

## Citation

zuizui0223 (2026). kiri slope cloud V2.2. CC BY 4.0. See CITATION.cff and keep the source notices in ATTRIBUTION.md.
