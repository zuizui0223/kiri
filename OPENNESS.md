# 霧頻度の地形補正と座標の感度分析

[TERRAIN.md](TERRAIN.md) と同じ36地点、5地域、2023–24年の朝の無降水時の霧頻度を使用。既存の地域区分は広域のグループで厳密な山系境界とは限らない。各地域を順番に外し、残る地域でMCIの残差を学習した。目的変数と予測値の地域内偏差を比較し、RMSE（百分率ポイント）とSpearman順位相関を地域等重みで平均。新規説明変数は静的地形だけ。観測年の気象を追加せず、MCIは元の地点値を固定した。別年の霧観測への転移は検証していない。

## 位置の扱い

[Meteostat](https://bulk.meteostat.net/v2/stations/full.json.gz) のWMO番号候補を照合。先頭5桁の一致だけでは重複や誤対応があるため、距離1.5 km以内かつ標高差75 m以内に限定した。catalogでは条件に合う座標を使用。checkedではさらに30 mグリッドで登録標高との絶対差が30 m超縮む7地点だけ変更。標高差の中央値119→63 m、100 m超21→15地点。真の設置位置を確定するものではなく、元の座標・MCIは上書きしない。rawは元座標。match300とmatch1000は標高差100 m超の場合に指定半径内で標高差＋水平距離×0.08が最小のセルを選んだ仮想位置。

## 多尺度比較

72方位、半径300 m・1 km・3 km・10 km。突出度は中心標高と距離で重み付けした周辺標高平均との差。天空率は地平線仰角の余弦の二乗の方位平均。遮蔽度は地点より高い最大比高の方位平均。尾根距離は150、450、900 mスケールの平滑面で対向する両側よりスケールの3%以上高いセルまでの最短距離（上限3 km）。学習側の標準偏差で尺度を揃えリッジ回帰（罰則4、感度分析1と16）。

| checked | RMSE | ρ |
|---|---:|---:|
| MCI | 6.775 | .410 |
| 突出度 | 7.099 | .450 |
| 天空率 | 7.081 | .391 |
| 遮蔽度 | 7.303 | .371 |
| 尾根距離 | 10.238 | .187 |
| 全15変数 | 9.008 | .366 |

突出度は元座標で6.637、.460。候補座標では4地域で誤差が減るもののアルプスで5.456から9.179へ拡大。天空率の1 km仮想位置での小幅改善（6.751、.453）は実位置での再現を要する。

[グリッド作成](https://github.com/zuizui0223/kiri/actions/runs/50555125702) ・ [多尺度検証](https://github.com/zuizui0223/kiri/actions/runs/50555298882) ・ [感度分析](results/openness/summary.csv) ・ [地域別](results/openness/main.csv) ・ [座標候補](locations.csv) ・ [採用したセル](results/openness/checked.csv)

## 前回の30 km全方位補正の再検証

7地点を台帳候補の緯度経度に変更し、前回と同じ30 km断面を再抽出した。全方位平均の地形5項だけで固定MCIの残差を予測するoffsetを比較。以前の風向情報はこのモデルに入らない。

元座標の6.520、.518から、候補座標では6.696、.499。既存MCIより平均誤差は1.17%低く、順位相関は.089高い。両指標が改善したのはアルプス（RMSE差は約0.003ポイント）、バルカン、スデーテン。カルパチアでは順位相関が.286から−.024へ低下し、Harz群でも両指標が悪化。既存5群の再解析であり、未使用山域による独立追試が必要。β1には反映しない。

[再実行](https://github.com/zuizui0223/kiri/actions/runs/50555347492) ・ [地域別の比較](results/openness/repeat30_scores.csv) ・ [地点別偏差](results/openness/repeat30_pred.csv)

Derived from Copernicus DEM GLO-30 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA. Station metadata from Meteostat, observations and MCI as in TERRAIN.md.
