# 九州の乾燥季とコケシノブ科の記録

[追記・学名の訂正](../traits/)　GBIFの集計名で交雑記号が省かれた2分類群を確認した。以下は雑種を含む初回集計。

1991–2020年の月別VPDとMCIを同じ期間に合わせた。**科全体ではVPD最大月のMCIを加えても本土で記録予測が改善しなかった。Vandenboschia × quelpaertensis には季節に対応する探索的な予測信号がある。** 霧による乾燥緩和が分布を広げたという因果結論は出せない。

![月のずれと記録格子](comparison.png)

## 結果

本土905格子、対象科203格子、0.5度の24区画。VPD最大月にMCIと二乗項を追加し、さらにMCI×VPDを追加したときの、基準からの合計改善率（対数損失）を比較した。

|対象|記録格子|基準からの改善率|
|---|---:|---:|
|科全体|203|−0.40%|
|Hymenophyllum barbatum|72|−0.87%|
|Crepidomanes parvulum|44|−0.06%|
|Crepidomanes latealatum|43|−1.39%|
|Hymenophyllum polyanthos|36|+1.02%|
|Vandenboschia × stenosiphon|25|−1.14%|
|Vandenboschia auriculata|22|+3.19%|
|Vandenboschia × quelpaertensis|21|+5.57%|

科全体では交互作用だけの増分が−0.052%。最少降水月では同増分+0.508%だが、基準からの合計は+0.329%（区画再抽出−0.392〜+0.905%）。VPD最大月と降水最小月は異なり、本土の対象気候セルでは最少降水月が全て1月または12月。VPD最大月は8月が最多。年間平均VPDが高い3年の平均を使った場合も交互作用の増分は−0.007%。

V. quelpaertensis は基準→MCIと二乗→交互作用のAUCが0.571→0.661→0.676。順次の対数損失改善率は+4.906%、+0.697%。合計+5.570%（評価区画を復元抽出した中央95%範囲+1.735〜+8.746%）。主要提供元限定+5.67%、空間区画1度+3.92%、標高スプライン追加+5.40%。VPD最大月を固定してMCIだけを0〜11か月ずらした12設定の中で、同月が最多の改善。月区分と年平均MCI・二乗・年平均MCI×VPDを基準にも加えると増分は+3.39%。さらに空間項等を加えると+2.60%。月をずらした比較は独立反復や有意性検定ではない。

同種ではMCI四分位群の記録数は低い順に6、12、2、1。標高も各群平均387、528、735、899 mと異なる。モデルのMCIに対する局所傾き（線形予測子の微分）が正なのは全格子の40.6%、同種の記録格子では13/21。交互作用係数は正でも一様な正応答ではない。前回の2020年7月単月のVPDを使った設定と交互作用の向きが異なり、季節・データ・共変量も違うため、符号の再現とはいえない。

## 制約

V. quelpaertensis は1971–2004年の35記録、10区画、21格子。座標不確実性は全件未記載。出典2件は18格子と13格子で重複がある。屋久島の評価対象39格子には同種の記録なし。陽性ゼロの行はAUCを欠測とし、損失の改善を転用成功と解釈しない。科全体は島で22格子に記録。今回の対象種・月の比較は探索後の選択で多重性未補正。年ごとの雲水や採集日の気象は扱わない。

## 方法と再現

- [TerraClimate](https://www.climatologylab.org/terraclimate.html) のNKN THREDDS集約データから1991–2020年の月平均VPD（kPa）と月降水量（mm）を360か月取得。気候セルは約4 km。最寄りの気候セルを対応付け、セルごとに各月平均のVPD最大月と降水最少月を選択。同値なら先の月。MCIは既存のKiri 1991–2020年ベータ版strict、未較正指数、月4日×8時刻サンプリング。地形以外の気象が90 mで独立に観測されているわけではない。
- [前段](../interaction/)と同じGBIFの他3科の種名付き記録のうちMCI有効地点だけで環境変数を作り、0.01度格子内で記録単位の平均を取る。座標不確実性1 km超は除外し不明は含む。1970–2025年の対象科の格子内記録が応答。未記録は不在を意味しない。本土20格子以上の7分類群も評価。
- 基準は位置、標高と二乗、他3科の記録数・種数の対数、主要提供元と2010年以前の割合、標高の23×23画素近傍平均からの差、南北・東西の標高勾配、勾配の大きさ、対応する降水量のlog1p、VPDと二乗、標高と標高二乗それぞれとVPDの積。地形はDSM由来の代理値。樹冠被覆は未調整。訓練内標準化、L2ロジスティック回帰C=0.1。本土は区画を順番に外し、屋久島は本土全体から予測。改善率は100×(1−追加後損失/比較元損失)。4,999回の区画復元抽出で再学習はしていない。
- results.csv の peak はVPD最大月、annual は年平均、peak_annual は最大月のVPDと年平均MCI、extreme は最大月のVPD上位3年平均、dryyear は年平均VPDの上位3年平均、lowrain は最少降水月、summer は6–9月平均、simple は標高×VPD項を除外、weak はC=1。extreme、dryyear のMCIと降水は平年値のまま。lo、hi は交互作用単独の増分。robust.csv は基準からstage 1（MCIと二乗）、stage 2（さらに交互作用）までの合計と再抽出範囲。rotate.csv の0〜11は最大VPD月からの月差、12〜23は最少降水月からの月差に12を加算。offset.csv は科全体で年平均MCI関係を基準に入れた月別偏差の比較。direction.csv は同種の傾き診断。flexibleは位置の二次項と積、標高三次項、月別割合とVPDの積を追加。
- [入力](../README.md)のGBIF、DEM、Kiri_MCI_N30_N34.zipを用意し、[気候データ取得ジョブ](https://github.com/zuizui0223/kiri/actions/runs/49756067771)の vpd.npz、ppt.npz をkyushu/に展開。再取得は fetch.py に vpd または ppt を渡す。kyushu/ から以下を実行。座標入りファイルは公開物から除外した。

      python combine.py
      python community/land.py
      sha256sum -c season/inputs.sha256
      export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
      for k in terrain climate test offset rotate robust direction check plot; do python season/$k.py || exit 1; done

Contains modified Copernicus DEM GLO-90, ESA WorldCover 2021 and Copernicus Climate Change Service ERA5 information. TerraClimate synthesis by Abatzoglou et al. (2018), doi:10.1038/sdata.2017.191. GBIF dataset keys and licences are retained in the source downloads.
