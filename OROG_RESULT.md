# 霧頻度の変動幅と地点順位の外部検証

ドイツの山地33局（302–983 m）、2010年共通552時刻、18,216局時。順位相関は上がったが、既に過大だった地点間差と絶対誤差がさらに拡大。統合補正をβ1には採用しない。

|モデル|地点間SD|MAE|平均を引いたMAE|順位相関|
|---|---:|---:|---:|---:|
|観測による代理判定|3.45|–|–|–|
|既存MCI|5.27|4.99|2.81|.315|
|＋風向別地形|10.19|5.25|4.68|.443|
|＋雲層との位置関係|8.04|5.19|4.34|.336|
|＋飽和持続|5.90|5.04|3.14|.300|
|3項統合|14.07|5.84|6.84|.422|

SD・誤差はパーセントポイント。観測平均3.81%、モデル平均8.59%。統合でRMSEは6.19から12.45ポイント。Hoherodskopf/Vogelsbergで観測14.86%に対して21.68%→60.61%、Kleiner Inselsbergで14.13%に対して23.00%→50.62%。いずれも最下層の代用なし。補正の指数変換が既に高い地点の値をさらに増幅した。

- 空間8群のいずれを除外しても順位相関は上昇（差+.081〜+.159）。3局以上の7群内では順位改善2群、同値4群、低下1群。MAE減少4群。変動幅・MAE・順位の同時改善は1群。これらは固定予測の記述的診断。群の境界は山系の厳密な区分ではない。
- 06時と12時を分けても順位上昇とMAE増加が併存。天気符号を使える4局・344時刻では順位相関.400のまま、MAE 8.85→11.99ポイント。4局と33局では母集団も判定方法も異なる。
- 最下層代用の重みは平均50.6%。事後にmain.csvでbelow=0の11局に絞っても、固定した予測で順位相関.223→.542、MAE 7.51→14.36ポイント。日本の高山で見られた地点差の圧縮を一般化できない。

## 再現方法と限界

- [事前仕様](OROG_PLAN.md)を観測値取得前に固定。台帳 layer_base の prior と baseline の和集合7,179地点から10 km超のドイツ気象局（DWD）候補116局から、周囲の起伏と局高度で33局を選定。独立性はこの台帳の範囲内。高山の山頂に限定していない。
- 2010年06・12 UTCに、視程1 km未満・当時間降水0.1 mm未満・地上相対湿度95%以上を満たす頻度を評価。分母には雨天も含めた。低視程と無降水の組合せ、低視程のみも比較。天気符号がある4局では報告なしを除き、50%以上の記録がある局についてWW 130・135かつ視程1 km未満を補助的に検証。観測法・機器や報告の違いが残る。
- [地形](orog_dem.py) はCopernicus GLO-90、16方位、1・2・3・4・5・7・10・15・20・25・30 kmを抽出。最寄りの風上方位の突出度を風速で加重。ERA5モデル面109–137の高度、雲量、風、比湿、気温、海面気圧を用いた。[特徴計算](orog_features.py)で50 m刻みのMCIを観測高度に内挿し、4列を双線形補間。below は最下層以下となる列の重み。雲層の境界は隣接高度の中点。雲底の変動は各時刻の層との位置関係を通じて反映し、雲底高度の標準偏差も保存。局高度の気圧は海面気圧と気温から静力学近似。水面基準の推定RHが95%以上の連続時間を当時刻含め最大3時間まで集計。
- [評価](orog_test.py)で観測局の平均MCIを保ち、予測値だけで補正。月別平年図の評価とは異なる。全局で共通の日時が主解析。availableは各局で利用できる全時刻。地点等重みの標本標準偏差とMAE、平均を引いたMAE、Spearman相関を算出。200 km完全連結法で3局以上の群内も別集計。地域を一つずつ外した結果は同じ予測値を再集計し、正は改善を表す。
- [候補台帳](https://github.com/zuizui0223/kiri/actions/runs/50590742350)・[標高](https://github.com/zuizui0223/kiri/actions/runs/50591032190)・[DWD取得](https://github.com/zuizui0223/kiri/actions/runs/50591141266)・[ERA5](https://github.com/zuizui0223/kiri/actions/runs/50591014437)・[集計](https://github.com/zuizui0223/kiri/actions/runs/50591634961)

[観測所別結果](results/orog/main.csv)・[モデル別](results/orog/metrics.csv)・[地域内](results/orog/groups.csv)・[地域除外](results/orog/leave.csv)・[記録数](results/orog/coverage.csv)

Sources: Deutscher Wetterdienst, Climate Data Center [hourly archive](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/). Contains modified Copernicus Climate Change Service information (ERA5). Derived from Copernicus DEM GLO-90 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA.
