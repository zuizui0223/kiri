# 九州のシダ記録による雲中指数・乾燥緩和の検証

主対象は九州本土。屋久島は別集計。気象の計算にシダの有無を使わず、シダ記録を生態応答の学習に使う。シダ4科が記録された0.01度格子の中で、コケシノブ科を含む格子を予測する。未記録は不在を示さない。未調査地への分布確率でもない。

## 再計算

Python 3.12、numpy 2、pandas、scipy、scikit-learn、rasterio、requests。リポジトリの kyushu/ で実行。raw inputs are excluded from Git. GBIF results can change with database updates.

1. [2011–2025](https://github.com/zuizui0223/kiri/actions/runs/49690197046) の ferns.csv.gz と [1970–2010](https://github.com/zuizui0223/kiri/actions/runs/49690444524) の historical.csv.gz、[地形](https://github.com/zuizui0223/kiri/actions/runs/49691401049) の Copernicus*.tif を展開。occ.py、historical.py、dem.py で再取得できる。GBIF APIの出典識別子・利用条件は各レコードのkey、datasetKey、licenseを参照。
2. Kiri_MCI_N30_N34.zip（既存の1991–2020年ベータ版）を1階層上に置く。[7月気象](https://github.com/zuizui0223/kiri/actions/runs/49690340147) の8つの07_*.npzをkyushu/に展開。再取得にはリポジトリ直下で python -m scripts.kyushu_july 7 PART をPART=0〜7について実行する。xarray、zarr、gcsfsも必要。
3. 次を実行する。

       export OPENBLAS_NUM_THREADS=1
       python extract.py
       python field.py
       python relief.py
       python test.py
       python source_check.py
       python transfer.py

台湾の参考計算のみ、別途 ../relief/ で前回の入力（Kiri_VPD_relief.zip）のもと vpd.py、compare.py、diagnosis.py、bio.py、association.py の順に実行し、kyushu/ で python taiwan.py。

## 設計

日本国内、北緯30–34度・東経129–132度のGBIF座標つき記録。対象はコケシノブ科、ウラボシ科、オシダ科、チャセンシダ科。座標エラーのある記録をAPIで除外。地形の正標高画素の8近傍連結で九州本土と屋久島を近似するため海岸や河口の区分には誤差がある。座標不確実性が1 kmを超えるものを除き、不明は探索解析に含む。knownは1 km以下の明示あり。MCIは最低層代用のない山岳画素のみ。毎月4日×8時刻の地表高度の雲量を集計した未較正指数。

2020年7月のERA5の221大気列、モデル面91–137の気温・比湿・気圧から飽差を求めて地表高度へ鉛直・水平補間。気象の解像度は地形より粗い。下端を下回る標高には最低層を代用し、その割合を調整。期間共通の場所の指標であり標本採集時の天候を復元しない。

11–17時（日本時間）、前時の雲量0.05未満から0.25以上になった時刻を抽出。同地点・同時刻で2日以上離れ、前時雲量0.05未満、対象窓の地表高度の雲量がゼロの別日を対照とした。前時のVPD差0.10 kPa、前時までの1時間変化の差0.15 kPa、前時の短波放射差150 W/m²を上限とし、前時雲量差と日差も加えた規格化距離で最大3日選択。前時VPDに対照の平均変化を加えた値（下限0）から再解析値を引いた。上空の雲や降雨、気塊交替は制御しておらず因果効果は未同定。cut=0.05は薄い雲を許容。3時間窓では15時開始まで、雲出現後に晴れた場合も含めて同じ対照日を追う。

weather.csv の risk は推定値が閾値以上の延べ地点時間、avoided はそのうち再解析値が閾値未満、reverseは逆向き。net_hours は両者の差、net_load は閾値を超える分の積算差（kPa h）、net_run は各窓内の最長連続超過時間の差の合計。窓が重なるため暦時間の合計ではない。lo、hi は日を復元抽出した記述的な95%範囲。0.30、0.50、0.75、1.00 kPa は探索値で生理閾値ではない。

結果の単位は格子。気象指標は推定可能な地点ごとに窓平均、その後記録単位で格子平均。対象地点を限定した各解析では該当する記録だけから格子ラベルを作る。標高と二乗、主要な市民科学データ元の割合、座標と記録数（対数）の有無、ブロック幅0.2・0.5度の計8設定。気象モデルは最低層代用率を加え、緩和指標には雲中時間と雲なし推定VPDも加える。各ブロックを順に外し、訓練内標準化とL2ロジスティック回帰（C=1）。gainは対数損失の改善率%、betaは訓練係数中央値。8設定は独立反復ではない。intervals.csvは0.5度・座標と件数込みの評価区画の復元抽出。source_check.csv は同じ提供元・年代区分・0.5度区画・標高200 m帯で両群がある層のみで格子差を層間等重みで平均、層内置換9,999回、両側・未補正。transfer.py は過去と重複しない2021–25年の位置精度既知の格子へ転用可能かを点検する。

Contains modified Copernicus DEM GLO-90, ESA WorldCover 2021 and Copernicus Climate Change Service ERA5 information.
