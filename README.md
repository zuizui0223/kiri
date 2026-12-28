# ヤマトグサと、夏の低い雲：結果

手順：docs/THELIGONUM_PLAN.md

ヤマトグサの区画 65、比べる区画 4422（約5 km）。気候をそろえる前の7・8月の総量：ある区画 54.4%、ほか 48.7%

## 1・2. 気候と標高をそろえた後の効果

|足す雲|係数（1標準偏差あたりの対数オッズ、95%区間）|留保した区画のAUC|対数損失|
|---|---|---:|---:|
|なし（気候・標高だけ）|—|0.805|0.6162|
|kiri 7・8月の総量|**+1.12（+0.02〜+2.30）**|0.805|0.6209|
|EarthEnv 7・8月|+1.00（+0.07〜+1.99）|0.814|0.6113|
|両方|—|0.808|0.6222|

kiri 5〜10月の総量の係数：+1.01（-0.12〜+2.37）

佐渡（1区画）を除いた係数：+1.04（-0.01〜+2.27）

月ごとの係数（kiri／EarthEnv）：5月 +0.41／+0.71、6月 +0.46／+0.74、7月 +1.07／+1.24、8月 +1.09／+0.76、9月 +1.09／+0.80、10月 +1.00／+0.47

## 3. ほかの種との比較（同じ手順、40区画以上の716種）

ヤマトグサの係数の順位：kiri 上位 3%（25種が同じかそれ以上）、EarthEnv 上位 3%

|群|種数|7・8月の係数の平均：kiri|EarthEnv|ほかの維管束植物との差（kiri）|p（並べ替え）|
|---|---:|---:|---:|---:|---:|
|ほかの維管束植物|709|-0.023|+0.226|—|—|
|コケシノブ科|0|—|—|—|—|
|着生の多いシダ・ラン|7|+0.030|+0.295|+0.053|0.811|
|ほかのシダ|0|—|—|—|—|
|苔類|0|—|—|—|—|
|蘚類|0|—|—|—|—|

係数の大きい25種（記述。多重検定の補正なし）：Viola vaginata（+2.06、53）、Orobanche minor（+1.97、76）、Delphinium anthriscifolium（+1.88、58）、Carpinus laxiflora（+1.81、41）、Hamamelis japonica（+1.70、44）、Schizocodon soldanelloides（+1.65、50）、Vaccinium vitis-idaea（+1.57、41）、Cyperus eragrostis（+1.49、42）、Lithocarpus edulis（+1.49、91）、Cephalotaxus harringtonia（+1.43、45）、Ilex crenata（+1.35、83）、Viola rostrata（+1.35、64）、Catharanthus roseus（+1.30、45）、Weigela hortensis（+1.30、62）、Solanum pseudocapsicum（+1.29、43）、Betula ermanii（+1.29、60）、Abies firma（+1.22、56）、Quercus acuta（+1.22、50）、Lilium auratum（+1.22、146）、Hydrangea macrophylla（+1.20、117）、Ilex macropoda（+1.18、40）、Rhododendron brachycarpum（+1.15、41）、Pteris cretica（+1.14、83）、Aesculus turbinata（+1.13、87）、Lindera praecox（+1.12、44）

## 判定

- 係数の区間の下限が0より上：満たす
- 留保した区画の対数損失が下がる：満たさない
- 上位10%：満たす
- 佐渡を除いても同じ向き：はい

→ **確かめられない**

Run 52229996873.
