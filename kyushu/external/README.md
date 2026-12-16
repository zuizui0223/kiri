# コウヤコケシノブの九州モデルを四国と紀伊半島で検証

九州で事後選択した Hymenophyllum barbatum について、VPD最大月のMCIと年平均MCIの差を加える利得は両地域で再現しなかった。九州内部では+3.36%を再現。外部での比較はモデルの移植性に関するもので、霧の生理的効果を否定しない。

|検証先|記録格子 / 評価格子|基準→追加のAUC|対数損失改善率（区画再抽出範囲）|12か月中の順位|
|---|---:|---:|---:|---:|
|四国|38 / 670|0.725 → 0.682|−10.87%（−19.50〜−4.62）|12|
|紀伊半島|18 / 263|0.728 → 0.725|−14.54%（−18.18〜−9.94）|10|

追加後の平均予測確率は四国2.00%、紀伊0.49%。実測の記録割合5.67%、6.84%より低い。座標を除く補助解析では平均予測7.97%、7.62%まで回復したが、改善率は−2.81%、+0.08%でいずれも再抽出範囲がゼロを含む。座標による外挿に敏感で、季節情報の安定した利得は得られなかった。

オシダ科を背景から除き九州でも学習し直す補助解析（limited.py）では四国336格子、紀伊124格子。固定式のAUCは両地域とも上がったが対数損失改善率は−3.60%、−2.47%。背景と標本が同時に変わる。主解析の陽性格子で位置不確実性が既知のものは四国2、紀伊0。別地域でも標本採集の偏りは残る。

## 設計と再現方法

[設計を記録したコミット](https://github.com/zuizui0223/kiri/commit/b7f8310ae462ce9be172bca950c1b7680881ba38)で地域・候補・主比較を指定し、同じコミットの[Actions](https://github.com/zuizui0223/kiri/actions/runs/49761350081)で取得を開始した。個別の実装や追加診断を含む完全な事前登録ではない。

- GBIFの1970–2025年の日本の4科の座標付き記録を使用。地理的問題フラグ、位置不確実性1 km超を除外。不明を含む。DEMの標高正の8近傍連結成分で四国本島と本州を区別し、紀伊は東経135度以上137度未満、北緯34.6度未満の本州部分で近似。両地域とも北緯32.6度以上、東経132度以上。海岸・島嶼の境界に誤差があり得る。
- 気象は1991–2020年の月別TerraClimateとMCI strict。TerraClimateは最近傍、MCIは記録地点の該当画素。気象・地形・採集努力は対象科以外の3科から[前段](../substrate/)の13分類群を外した記録で作り、0.01度格子に集約。対象種は同じ格子に記録があれば陽性とした。未記録には未検出が含まれる。
- fixed は九州821格子（陽性65）で標準化と係数推定を完結。L2ロジスティック回帰 C=0.1。oldは前段の簡易基準式を同じ821格子の背景に適用。baseは年平均気候・VPD最大月の構成・年平均MCIの項を含む。peakで最大月MCIと年平均MCIの差、差の二乗、差と最大月VPDの積を追加。最大月は各地点で決め、九州にない月のダミー係数はゼロ。unseen_month はそのような地点を含む格子数。no_xyは東西の外挿を調べるため緯度経度の2列を除いて九州のみで学習した補助解析。
- gain_pct は100×（1−loss_peak/loss_base）。gain_vs_old は簡易基準に対する改善率。正なら改善。lo/hiは0.5度区画ごとに損失を集計し、対で4,999回再抽出した中央95%範囲。訓練・候補選択の不確実性を含まない。months.csv はMCI参照月のみ0〜11か月先へ循環移動した各モデルの転用結果。rankは0か月の対数損失の小さい順の順位。mean_base、mean_peakは予測確率の平均。AUCは順位の指標であり、確率の較正を評価しない。

[季節解析](../season/)の climate.py まで実行し、kyushu/external/raw/ に上記Actionsの成功6成果物を展開。一括取得が時間切れになったオシダ科は[1990年以降の5区分](https://github.com/zuizui0223/kiri/actions/runs/49764618578)と[1970–1989年の5区分](https://github.com/zuizui0223/kiri/actions/runs/49766182643)を同じ場所に展開。リポジトリ直下に Kiri_MCI_N30_N34.zip を置き、kyushu/external/ で以下を実行。取得値は更新され得る。GBIFの出典と利用条件は各記録の datasetKey、key、license を参照。座標入り中間データはコミットしない。

    python combine.py
    sha256sum -c inputs.sha256
    python prepare.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python evaluate.py
    python check.py
    OPENBLAS_NUM_THREADS=1 python limited.py

Contains modified Copernicus DEM GLO-90 and Copernicus Climate Change Service ERA5 information. TerraClimate, Abatzoglou et al. (2018), doi:10.1038/sdata.2017.191.
