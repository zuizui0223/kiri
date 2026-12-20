# 九州の山岳2地点への霧頻度モデルの外挿

[観測の内訳](coverage.csv) ・ [地点別頻度](sites.csv) ・ [予測精度](scores.csv) ・ [月再抽出](paired.csv)

2024年の空港だけで学習したモデルを雲仙岳と阿蘇山に適用。両山に共通する昼間の霧判定で、風向別の累積上昇量と風上水蒸気輸送を組み合わせた主解析（joint）は気象モデルより誤差が小さかったが、従来の斜面補正（old）と時刻別MCI基準のどちらも上回れなかった。全モデルが両年とも阿蘇山＞雲仙岳の1組を再現し、順位の改善は示せない。

|山岳2地点の平均絶対誤差（ポイント）|2008|2013|
|---|---:|---:|
|MCI|0.901|0.627|
|weather|1.413|0.808|
|old|1.135|0.514|
|joint|1.260|0.693|
|oldPlus|1.152|0.573|
|logOnly|0.896|0.428|
|logJoint|1.025|0.501|

2008年631共通時刻で阿蘇山16報、雲仙岳4報。2013年611共通時刻で10報と2報。観測差1.90、1.31ポイントに対し joint は0.32、0.14ポイント。判定不能な低視程が多く、降水中の霧は過小に数え得る。低視程全体でも joint は old より誤差が大きい。

200 m上限に達した割合は空港13.65%、両山100%。山岳の主解析では上昇指標の地形部分に変動が残らなかった。上限を対数変換に替える事後検討で logOnly の誤差は両年とも縮小したが、輸送量を加えた logJoint は logOnly に劣る。水蒸気供給による追加改善は確認できず、独立山域への一般化は保留。

低標高3地点を含む5地点の順位相関は old 0.600、0.205、joint 0.900、0.872、逆向き対照0.800、0.872。地形の向き固有の効果や山岳内の順位改善の証拠とはいえない。

## データと比較方法

- 学習は[2024年九州11空港のMETAR](../kyushu_fog/README.md)のみ（11,867報、霧55報）。空港モデルの説明変数と標準化を学習側で決め、全空港に一度当てはめて固定。山岳記録を使った調整・再較正は行わない。最高の空港DSM標高は271 m。年・高度・観測方式の違いも含む外挿である。
- テストは NOAA ISD Global Hourly の FM-12。JAの地点番号47818と47821。観測所の位置はISDの分単位の丸めを避け、[雲仙岳](https://codh.ex.nii.ac.jp/digital-typhoon/amedas/84519/)と[阿蘇山](https://codh.ex.nii.ac.jp/digital-typhoon/amedas/86156/)の当時の座標を採用。拡張評価は[気象庁の地点表](https://www.data.jma.go.jp/stats/data/mdrr/normal/2020/doc/kaisetsu.pdf)を参照して日田、人吉、都城を追加。低標高の3地点は山岳の反復に含めない。
- 2008年と2013年の毎日9時・15時（日本時間）。霧は視程1 km未満かつ自動通報AW1で[霧の符号30〜35](https://xwiki.avinor.no/spaces/ADD/pages/152634255/Present%2BWeather%2BCodes%2BWMO%2BSYNOP%2B4680%2BWMO%2B4678)。視程1 km以上で霧符号なしを陰性。それ以外は除外。lowは視程だけで低視程を数え、降雨等も含む感度分析。各比較内で全地点が判定できる共通時刻だけを使った。年間全時間の霧頻度とは異なる。
- MCI は[前回の時刻別鉛直補間](../../scripts/kfog_score.py)と早朝区分。weather は気温露点差、風速、境界層高度・降水量の対数変換、低雲量、湿潤度と低雲量の積、湿潤度を加えたモデル。old はさらに前回の地点と風上1〜5 kmの平均標高差による補正を加える。全モデルがL2ロジスティック回帰。
- slopeOnly はweatherに風向別の累積上昇量を追加。Copernicus GLO-90を使い、ERA5の10 m風に沿い風上4.95 kmから地点まで90 m間隔で上り部分を積算。200 mで頭打ちにし、200で割って exp(−気温露点差/2) と min(風速/4,1) を掛けた。fluxOnly はweatherに風上10・20・30 kmの2 m水蒸気密度（露点と気温から計算、g/m³）と地点方向の10 m風速の正の成分の積を平均し、log(1+平均輸送量)を追加。鉛直積算の水蒸気輸送量ではない。
- joint はweatherに両者と、上昇指標 × min(平均輸送量/100,1) を加える。reverseFlow は水蒸気の計算を保ち地形経路だけを反転した対照。空港データの雲量と旧上昇指標の再現誤差はコードで確認。ERA5は0.25°で、90 mは地形の解像度。
- sites の observed と各予測は百分率。raw は較正前の地表高度雲量。scores の mae_pp は等重み平均絶対誤差、gap は阿蘇山−雲仙岳（ポイント）、correct はその符号の一致、rho は5地点のみの順位相関。paired は各年で同じ月を両山同時に12回復元抽出し、基準MAE−joint MAE の95%範囲を5,000回で算出。正なら改善。地点や学習の不確実性は含まず、山域一般への推論に使えない。


## 実行と再現

[2008年の気象とNOAA通報](https://github.com/zuizui0223/kiri/actions/runs/50556329728) ・ [2013年の気象](https://github.com/zuizui0223/kiri/actions/runs/50556435172) ・ [主解析](https://github.com/zuizui0223/kiri/actions/runs/50556523135) ・ [追加検証](https://github.com/zuizui0223/kiri/actions/runs/50556728486) ・ [解析コード](../../scripts/km_score.py)

追加検証で主解析も再計算した。oldPlus は旧指標を残して joint の3項を追加。logOnly は累積上昇量の200 m上限の代わりに log(1+累積上昇量/100) を使う。logJoint は logOnly に水蒸気輸送の対数項とその積を追加した。oldLogPlus は旧指標も残す。いずれも主解析で累積上昇量の大きさを確認した後の感度分析。

km-score.yml は保存期間内の成果物を参照。期限切れ時は km-data.yml、km-repeat.yml と前回の kfog-data.yml を再実行し、参照先の run-id を更新する。前回の一括再実行では空港の気象と教師データは同一run内。最終runの成果物には地点時刻別の holdout.csv.gz を含む。ここでの集計表はログの有効数字7桁。

Data sources: NOAA Global Hourly / ISD, Iowa Environmental Mesonet JP_ASOS, Copernicus GLO-90, global-land-mask, modified C3S ERA5 data via Google Cloud ARCO. 
