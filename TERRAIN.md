# 風上地形と山域内の霧頻度

**風向に沿った補正は採用しない。** 既存MCIよりRMSEが悪化し、方向を反転した対照にも劣った。全方位平均の地形でMCIの残差を補正する案は探索的候補。

| モデル | 山域内RMSE（ポイント） | 山域内Spearman ρ |
|---|---:|---:|
| MCI（cif_day） |6.775|.410|
| 標高とMCIの再推定 |7.391|.293|
| 上記＋風上地形（path） |7.630|.436|
| 上記の地形を逆向きに変更 |6.690|.492|
| 上記の地形を全方位平均に変更 |6.799|.530|
| MCI固定＋風上地形（offset） |7.603|.375|
| MCI固定＋逆向き地形 |6.506|.548|
| MCI固定＋全方位平均地形 |6.520|.518|

## 設計

- ranges.csvの36地点、既存の5地域区分を維持。2023–24年の朝の無降水時の霧頻度（fog）を目的変数とした。地域名は入力のグループ名で厳密な地形境界ではない。
- 追加気象場は2017–22年と2025年の毎月2日、09 UTC、168時刻。2023–24年を除外。既存MCIは入力値を固定。年別の観測頻度を未知年へ予測する試験ではない。2017–22年だけでも風上pathは7.681、.441、風上offsetは7.679、.361。
- 61タイルから各地点72方位、30 kmまで30 m間隔で測地線上の表面高度を抽出。ERA5の地点標高＋200 mの風から風上方位を5度単位に丸めた。直線断面であり流跡線ではない。ガウス平滑化（標準偏差90 m、感度分析30、300 m）後、風上端から地点までの正味標高差、累積正上昇量、最後の3 kmの累積正上昇量、300 m以遠の地点より高い尾根の最大超過高度と最大仰角の正接を計算。時刻平均して地点の特徴量とした。revは地形だけ180度反転。meanは72方位等重みで風に依存せず、時期別の一致は独立再現に数えない。
- 地域内で中心化し、1地域ずつ除外、学習側で標準化しリッジ回帰（罰則4）。pathは標高、MCI、地形5項を同時に学習。追加検証のoffsetはMCIとの差を地形5項で予測。観測平均は偏差の評価に使用。各地域のRMSEと順位相関を等重み平均。絶対頻度の較正は対象外。
- 風上pathのRMSEはアルプスで5.46から11.01、バルカンで5.22から3.11。全方位offsetで両指標が改善したのはバルカン、カルパチア、スデーテンの3群。5群で複数仕様を比較したため独立検証が必要。標高差が100 mを超える地点は21/36。差が100 m以内の15地点に限ると評価可能な4地点以上の群は2群10地点のみ。観測所座標とDEMの整合を要確認。

## 記録

[地形抽出](https://github.com/zuizui0223/kiri/actions/runs/50554704115) ・ [最初の検証](https://github.com/zuizui0223/kiri/actions/runs/50554830879) ・ [固定補正を含む全結果](https://github.com/zuizui0223/kiri/actions/runs/50554882594)

[感度分析](results/terrain/summary.csv) ・ [山域別](results/terrain/main_scores.csv) ・ [予測偏差](results/terrain/main_predictions.csv) ・ [特徴量](results/terrain/sites.csv) ・ [標高差](results/terrain/station_check.csv) ・ [タイル一覧](results/terrain/sources.csv)

再実行にはrays.pyの出力と、ERA5のActions実行50553342511と50553786687のcap*.npzをそれぞれfirst、secondに展開してterrain.pyを実行する。Actionsの成果物には保存期限がある。

Derived from Copernicus DEM GLO-30 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA. Contains modified Copernicus Climate Change Service ERA5 information. Station observations from NOAA ISD via the preceding Kiri analyses.
