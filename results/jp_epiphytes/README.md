# 全国の着生生物候補と観測霧頻度

## 対象と計算

GBIF JP、1970–2025年、PRESENT、座標あり、地理的問題フラグなし、標本・人による観察・OBSERVATION。国コードによる選択。学名完全一致、異名は受容名キーで検索。summary.csv の all は精度条件なし、unknown は未記載、legacy は未記載または1 km以下、数値は記載された正の不確実性の上限(m)。cells は0.01°格子、blocks は0.5°区画。recent は2011年以降。wood/rock は語句の一致で、生育基質の確証ではない。属・科と下位分類群は重複し得る。データセットと種別件数は取得runの成果物に保存。動的検索のため出版前にはGBIF DOI付きの再取得が必要。

観測所周囲は1970–2023年に限定し、格子中心の近似距離で範囲を決定。各群の記録格子数にlog1pを適用。Usnea・Alectoria・Bryoriaの和集合、Barbella flagellifera・B. pendulaの和集合、コケシノブ科の3群。広義ではBarbella 2種をMeteoriaceaeとLejeuneaceaeの和集合に置換。全種が懸垂性とは限らない。記録ゼロは未検出を含む。

[2024年の観測パネル](https://github.com/zuizui0223/kiri/actions/runs/50556702125) を使用。NOAA FM-15、03/09/15/21時JST付近のFGまたはFZFGかつ視程1 km未満。判別可能な報告のうちの割合。10か月以上、計200報以上。7地域を順に丸ごと除外し、訓練内で標準化したリッジ回帰（α=10）で地点頻度を推定し0–1に制限。訓練で定数の列は除外。地点を等重みとし、地域内RMSE（ポイント）とSpearman順位相関を地域等重みで平均。順位は4地点以上かつ両方に変動がある地域だけ。

weather は露点差、下層雲量、高湿度・下層雲の同時成立、地形・風を含む霧形成条件の成立、標高、夜間報告割合の地点平均。control はさらにParmelia・Hypnum・Dryopterisの記録格子数を加える。three と wide はcontrol＋上記3群または広義3群。単群もcontrolに追加。25 kmを代表例とし、全半径と精度条件を開示。探索的比較であり、同一年の再解析による観測所間の空間推定。独立年・山頂・平年値での評価や90 m MCIの直接検定ではない。

## 実行と結果

[地衣類・蘚苔類など](https://github.com/zuizui0223/kiri/actions/runs/50560736325) の0,1,3,4,5,7と、[シダ年別取得](https://github.com/zuizui0223/kiri/actions/runs/50560806116) の2,6を使用。[評価](https://github.com/zuizui0223/kiri/actions/runs/50560966980) は全100局。再取得時は jp-epi-score.yml のrun-idを更新。観測データの再構築は元の年間評価ブランチ参照。coverage.csv は周囲に1格子以上あった局数（threeとwideは各3群の同時充足）、metrics.csv は地域平均、regions25.csv は地域別の代表半径結果。

25 km、1 km以内明記の3群がそろう局はゼロ。未記載込みの広義3群は7局。後者のwideは対照群も含み、weatherより平均RMSEが0.7584から0.7358ポイントに低下、順位相関は0.3183から0.3262。RMSE改善4/7地域。Centralを除くと平均RMSEの利得が消える。生物情報が霧そのものを表すとは判定できない。植生・降水・採集履歴や提供者の偏りも残る。地点単位の有無やMCI補正への採用は保留。ナツツバキ属は未使用。
