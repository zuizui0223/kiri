# 高標高観測所での検証を再計算する

[結果の解釈](README.md) ・ [当初の条件](../docs/LEE_OBS_PLAN.md) ・ [2021年の追加検証](../docs/LEE_OBS_REPEAT.md)

## 観測所と入力

[2019年の計画表](plan_2019.csv)と[2023年の計画表](plan_2023.csv)は本リポジトリにある。2021年も後者をそのまま使い、報告年だけを変更する。観測所番号は先頭にゼロを含むため文字列として扱う。計画表を作り直す場合は[48地点の元ファイル](https://github.com/zuizui0223/kiri/actions/runs/49303581044/artifacts/16760855488)と[501地点の元ファイル](https://github.com/zuizui0223/kiri/actions/runs/49182455640/artifacts/16705036701)にある reference_sites.csv.gz をこの順に python -m scripts.lee_obs_plan に渡す。後者から標高で180地点を選ぶ。抽出時に霧の成績は使わない。

- [地形・2019年・2023年の取得](https://github.com/zuizui0223/kiri/actions/runs/49689138160)で作成した12個の obs-inputs のZIPを、すべて work/obs 直下に展開して結合する。terrain/2019、terrain/2023、reports/2019、reports/2023 ができる。
- [2021年の追加取得](https://github.com/zuizui0223/kiri/actions/runs/49689887968)で作成した8個の obs-repeat も同様に展開する。reports/2021 が加わる。
- [GitHubでの独立した再計算](https://github.com/zuizui0223/kiri/actions/runs/49690176958)の[2023年の予測値と集計](https://github.com/zuizui0223/kiri/actions/runs/49690176958/artifacts/16950651787)および[2021年の予測値と集計](https://github.com/zuizui0223/kiri/actions/runs/49690176958/artifacts/16950091907)を保存した。これらの一時配布ファイルは期限付き。地点別成績と集計はリポジトリ内にも収録した。
- 配布期限後は次の取得手順を実行できる。元データに更新があれば結果が変わる可能性がある。ISD原本の取得時のSHA-256と失敗記録は [support.csv](support.csv) と [repeat2021/support.csv](repeat2021/support.csv) を参照。地形の取得台帳は各 terrain フォルダに出力する。

## コマンド

リポジトリ直下、Python 3.12で実行。取得済みの入力があれば、後半の集計から始める。オンラインで入力を取得する場合は次の通り。

    python -m pip install numpy==2.3.5 pandas==2.2.3 scikit-learn==1.8.0 scipy requests pyproj rasterio matplotlib
    for y in 2019 2023
    do
      python -m scripts.lee_obs_terrain lee_obs/plan_${y}.csv work/obs/terrain/${y}
      python -m scripts.lee_obs_reports lee_obs/plan_${y}.csv work/obs/reports/${y} --year ${y}
    done
    python -m scripts.lee_obs_reports lee_obs/plan_2023.csv work/obs/reports/2021 --year 2021

以下の集計は同名の表を更新する。末尾の図の再作成に Noto Sans CJK を使う。

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
    python -m unittest discover -s tests -p 'test_lee_obs_*.py'
    for y in 2023 2021
    do
      python -m scripts.lee_obs_score work/obs lee_obs --year ${y} --predictions work/forecast_${y}
      python -m scripts.lee_obs_rotation work/obs lee_obs ${y}
    done
    python -m scripts.lee_obs_shared lee_obs
    python -m scripts.lee_obs_plot

## 出力の読み方

| ファイル | 内容 |
|---|---|
| [support.csv](support.csv) | 取得・気象・地形・移行ごとの採用状況。2019年学習地点も含む |
| [sites.csv](sites.csv) | 評価地点ごとの件数、霧報告率、平均予測、ROC AUC、Brierスコア |
| [scores.csv](scores.csv) | row は全行をまとめた値、station は地点平均。auc_eligible は前者で集約AUCの算出可否、後者でAUC対象地点数 |
| [contrasts.csv](contrasts.csv) | after から before を引いた地点別差。AUCは正、Brierは負が改善。lo・hiは10,000回の地点再標本化の2.5・97.5百分位、omit は1地点ずつ除いた平均差の範囲 |
| [rotation_summary.csv](rotation_summary.csv) | 月・時刻をそろえた比較と現地気象もそろえた比較、1 kmと5 km、全地点と起伏300 m以上 |
| [repeat2021](repeat2021/) | 同名の表で2021年の評価を収録。2019年の学習側は変更しない |
| [common_skills.csv](common_skills.csv) | 2年とも評価できる地点で ordered から before を引いた差。まず各地点の2年の差を平均し地点単位で再標本化する |
| [common_rotations.csv](common_rotations.csv) | annual_intersection は各条件で両年に共通の地点、weather_intersection は両年で現地気象までそろえられる共通地点、relief300 は各条件の共通地点のうち起伏が300 m以上の地点 |
| [influence.csv](influence.csv) | 2023年に全方位の地形を加えてBrierスコアが最も下がった3地点に対する事後的な感度分析 |

current は同時刻、onset は陰性から次回陽性、persistence は陽性から次回も陽性。weather は気象・時刻・標高、static は全方位の地形を追加、profile は風上断面の統計を追加、ordered は最大下降幅・位置も追加、opposite は断面を180度反転して同じ手順で学習。感度分析は全体と同じ学習済み予測値に対して評価行を絞る。explicit は現象判定に天気コードが明示されている場合、distance500 は報告位置が計画座標から500 m以内の場合。どちらも移行時には両端の報告で求める。above_freezing は起点の気温が0℃を超える場合。予測値の slot_index は各観測年の1月1日00 UTCを0とする起点の毎時枠。

NOAA Integrated Surface Database, [data format](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf). Derived terrain products produced using Copernicus WorldDEM-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA. All rights reserved.
