# 山岳の実データを指標別の製品へ接続する

2026-12-14 / research prototype

> **版の区別:** 本文はv1の記録。現在の[山岳ビューv2](MOUNTAIN_VIEWER_V2.md)では37指標を統合し、年昼・年夜・夜−昼の3指標を標本割合付きの条件平均へ修正した。本文中の旧昼夜値・旧集計法はv1の証跡として保持する。全標本年間・月別など他18指標はv2と一致する。

佐渡北部を含む N38E138 と、屋久島を含む N30E130 の2タイルについて、既存のMCI実計算を、意味と出典が付いた単一指標COGへ接続した。各タイル21層、合計42層に加え、地点JSON、月別・250 m標高帯別CSV、比較図を出す。

今回の量は **DSM表面の高度に評価したERA5モデル雲量（cloud fraction）の診断値** である。地上の霧発生確率、水量、視程、持続時間には改名しない。ERA5の雲量は瞬間値であり、cloud liquid water / cloud ice water は別の変数として定義されている。[ERA5公式仕様](https://confluence.ecmwf.int/pages/viewpage.action?pageId=216495524)

## 実際に用いた入力

| 項目 | 値 |
|---|---|
| 元の計算 | [MCI run 49179663232](https://github.com/zuizui0223/kiri/actions/runs/49179663232) |
| 元コード | product/mountain-immersion-v1 / dd9cbd4d9b1d86d2d524bcd719915fb195a09e64 |
| 実際の対象期間 | **2011–2020年** |
| 時間標本 | 各年各月4日、各日00・03・06・09・12・15・18・21 UTC |
| 標本数 | 各月320時点、12か月合計3,840時点 |
| native大気入力 | 0.25°のERA5列、モデル面88–137 |
| 高度参照表 | 各native列の50 m刻みの格子 |
| 地形 | Copernicus GLO-90 DSM、ESA WorldCover 2021による陸域mask |
| 製品格子 | EPSG:4326、3秒角、各タイル1,200×1,200画素 |
| 対象高さ | DSM表面から0 m |
| 校正 | なし。モデル診断値として保持 |

Copernicus DEMは植生や建物を含むDSMである。DSM表面から0 mを裸地面、林床、特定の林冠高度と同一視しない。大気モデルの高度とDSMの厳密な鉛直基準の整合も、この書き出しでは新たに検証していない。[Copernicus DEM公式仕様](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM)

3秒角の格子は配布・地形照合の格子である。0.25°より細かな大気構造が独立に観測されたことを示さない。

## 21層の内容

| 層 | 数 | 解釈 |
|---|---:|---|
| annual_model_cloud_fraction | 1 | 月別の標本平均を月の日数で加重した年間診断値 |
| monthly_model_cloud_fraction_01–12 | 12 | それぞれの月に取得した標本の平均 |
| day_model_cloud_fraction / night_model_cloud_fraction | 2 | 各月の昼・夜を別々に平均し、月の日数で加重 |
| dry_weighted_model_cloud_fraction | 1 | 降水量が閾値未満の標本だけを分子へ寄与させ、全有効標本数で割った値 |
| lowest_level_substitution_share | 1 | 最下層の値を代用した標本割合を、元の高度・水平補間と月加重で集計 |
| mountain_class | 1 | 元のKapos分類1–6。対象内の0は非山岳、DSM対象外はNaN |
| dsm_height_m | 1 | DSMの絶対高度 |
| 昼夜差 / 月別最大−最小 | 2 | 同じ出力値から求めた差。誤差幅・信頼区間ではない |

月加重は非うるう年の各月の日数 / 365。年間値は3,840標本の単純平均ではない。年間の昼・夜も月内で各層を平均した後に月加重するため、年間値は年間昼値と年間夜値の単純平均ではない。

dry-weightedの閾値は元コードの降水量0.1 mm/h未満。この指標は「乾いた標本に条件付けた平均」でも、水分供給量でもない。

最下層代用は、対象高度が最下モデル面の中心高度以下となった場合の処理を示す。モデル地面より下だけを意味しない。原データの below_model_share という名称を、その意味が分かる名称に変えた。

## 山岳だけの集計

mountain_class > 0 と、全ての比較対象指標が有限である画素の共通部分を固定して集計する。nativeな分類バンドを読むため、元COGの平均化されたoverviewの小数分類値を使用しない。

面積平均は、半径6,371 kmの球面を仮定した各緯度帯の画素面積で加重する。250 m標高帯は左閉・右開の区間である。クラス分類は、元コードによる30秒角の勾配・半径7 kmの起伏を使う近似であり、タイル境界付近では起伏の計算範囲が切れる。

| 指標 | N38E138：佐渡北部を含む | N30E130：屋久島を含む |
|---|---:|---:|
| DSM対象画素 | 78,885 | 112,373 |
| 山岳画素 | 32,073 | 48,378 |
| 山岳の年間モデル雲量平均 | 0.027903 | 0.082107 |
| 月別平均が最大になる月 | 5月 | 6月 |
| その月のモデル雲量平均 | 0.045531 | 0.163986 |
| 昼の年間集計 | 0.028840 | 0.082636 |
| 夜の年間集計 | 0.028760 | 0.081352 |
| 山岳での最下層代用率の平均 | 0 | 0 |

これらは各タイルのモデル診断値の記述的比較であり、観測された霧頻度や地域差の有意性を示していない。N38E138は北緯38–39°・東経138–139°、N30E130は北緯30–31°・東経130–131°のタイルであり、島全体・島単独の境界とは一致しない。

![山岳実データの地図・月別・標高帯比較](assets/mountain_real_data_2011_2020.png)

## 数値と出典の検証

1. 各月のNPZ metadata・summary・ledgerを照合し、期待される3,840時点の全取得、重複なし、期間一致を確認した。
2. 12か月のnative列ID・高度窓lo/hiが同一であること、各列の有効・欠測数、昼夜分類、雲量積算の範囲を検査した。200列すべてで予定標本が有効で、欠測列標本は0だった。
3. 凍結した元コードと12か月の集計配列から、2タイルの全対象画素・17指標を独立に再計算した。元COGとfloat32で完全一致し、有限／欠測maskの相違も0だった。
4. 2タイルが参照するnative列はそれぞれ11列・21列。全月・全問い合わせで、再正規化前の水平補間支持重みは丸め誤差内で1だった。この事実は対象ファイルに限る。
5. 42枚のCOGを読み戻し、値・欠測・単位・grid・出典をNPZ・manifestと照合した。8地点のJSONも一致した。対象の52テストはskipなしで成功した。結果は [検証記録](MOUNTAIN_REAL_DATA_VERIFICATION.json) に保存した。

再計算できるのは保存された月別集計からの出力である。元の時点別ERA5鉛直プロファイルはこのartifactに残っておらず、モデル入力取得そのものや各イベントの時間順序をこの再現検証で復元していない。

## 再実行

~~~bash
python -m pip install -r requirements-product.txt matplotlib
python -m scripts.audit_mci_sampling \
  --acc data/mci_source_months \
  --start-year 2011 --end-year 2020 \
  --output data/mci_sampling_audit.json

python -m scripts.export_sampled_cloud_product \
  --source data/mci_source_sado/N38E138_mci_v1_pilot.tif \
  --sampling-audit data/mci_sampling_audit.json \
  --provenance data/mountain_real_data_2011_2020/N38E138_provenance.json \
  --points data/mountain_real_data_2011_2020/N38E138_points.json \
  --output data/mountain_real_data_2011_2020/N38E138 \
  --cog

python -m scripts.summarize_mountain_products \
  --product data/mountain_real_data_2011_2020/N38E138 \
  --label 'North Sado tile (N38E138)' \
  --product data/mountain_real_data_2011_2020/N30E130 \
  --label 'Yakushima-area tile (N30E130)' \
  --output data/mountain_real_data_2011_2020/report --figure
~~~

各製品ディレクトリは新規の出力先を指定する。屋久島を含むタイルにも同じexportを適用する。入力ファイル、sampling audit、provenance、地点の選び方、再現監査は配布パッケージに含める。

## 製品としての位置付け

この経路は疎な時点標本に対応する。連続区間が定義された入力を扱う [既存の時間積算インターフェース](MOUNTAIN_PRODUCT.md) と、入力の時間的な意味を分けている。月別集計から年間霧時間やイベント持続時間を逆算しない。

地図の基礎は山の表面に対応した2次元指標である。DSMを使って地形上へ貼り付ければ立体的に閲覧できるが、この出力から大気中の霧の体積や鉛直分布を推定したことにはならない。鉛直方向や持続時間を追加するには、その軸を保った入力系列と独立検証が必要になる。
