# V1.2 上層雲の影響を調べる補助データ

> 新しい版があります：[V1.3](../v13/README.md)。A newer version is available.

[元データ](https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.2) · [作成コード](https://github.com/zuizui0223/kiri/blob/main/docs/v12/audit.py) · [区画別集計](https://github.com/zuizui0223/kiri/blob/main/docs/v12/sensitivity_by_cell.csv)

V1.2の500 m格子で、5〜10月に上層雲が下を隠した時刻の扱いを変えた場合の差を示します。値が大きい場所では、2通りの頻度で解析を繰り返し、推定結果の変化を確認してください。差の大きさだけでは、真の低層雲頻度や推定誤差は分かりません。

[GitHub Actionsで補助GeoTIFFを取得](https://github.com/zuizui0223/kiri/actions/runs/51924903418)（ログインが必要、保存期限あり）。期限後は下記の手順で再作成できます。

## GIS

`kiri_v12_sensitivity.tif` はEPSG:4326、Float32、欠測値 −9999 です。元の品質第1層が1で、元の3層がすべて有効な画素に限定しました。値は換算済みです。

| バンド | 内容 | 単位 |
|---|---|---|
| 1 | warm、上層雲で隠れた時刻も含む低層雲頻度 | % |
| 2 | warm_high、上層雲で隠れた観測の割合 | % |
| 3 | warm_corrected − warm | パーセントポイント |

第1層と第3層を足すと上層雲で隠れた時刻を除いた頻度になります。図は元データの全有効域を示し、集計と補助GeoTIFFは合格区画の有効画素に絞っています。

## 結果と再現方法

898,267画素の中央値は warm 18.98%、warm_corrected 39.38%でした。画素ごとの差の中央値は19.35ポイントです。各画素を等重みで集計し、面積加重はしていません。第2層が50%以上の画素は63.85%です。CSVの座標は1度区画の南西角です。相関は同じ観測から作った2層の比較で、独立な精度検証には使えません。

NumPy、SciPy、Matplotlib、GDALのPythonバインディングがある環境で、V1.2のZIPを別のフォルダに展開し、展開先を作業ディレクトリにして `python /path/to/audit.py` を実行します。出力は同名ファイルを上書きします。

## English

This derivative compares two denominators for visible low-cloud frequency. Band 1 is warm-season frequency in percent, band 2 the percentage obscured by upper clouds, and band 3 the conditional frequency minus band 1 in percentage points. No additional scaling is needed. The difference is a sensitivity diagnostic, not an estimate of ground fog or measurement error.

Source: zuizui0223 (2026), kiri slope cloud V1.2. Derived by masking, rescaling and subtraction. CC BY 4.0. Retain ATTRIBUTION.md and the source notices when redistributing.
