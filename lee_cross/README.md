# 雲水の再形成と風上地形

[風向別の地図とオフライン版](wind/README.md)で地点を選び、[風上の地形を反転する試験](../docs/LEE_ORDER.md)と[別山域・別年の予測結果](../docs/LEE_TRANSFER.md)を読める。地図には同じ大気を与えた条件別の判定を収録した。

[同一気象条件](../docs/LEE_COMMON_AIR.md)と[別年の再計算](../docs/LEE_CROSS_YEAR.md)を分けて扱う。[GitHub Actions](https://github.com/zuizui0223/kiri/actions/workflows/lee-replay.yml) で同梱の入力から両方を再計算できる。再計算には Linux、C++17、Python 3.11、numpy、scipy、rasterio が必要。リポジトリのルートから実行する。

    python -m scripts.lee_common_air --workers 2
    for day in 1 2 3 4 5 6 7
    do
      python -m scripts.lee_year 2020 "$day"
      python -m scripts.lee_year 2021 "$day"
    done
    python -m scripts.lee_year_stats
    python -m unittest discover -s tests -p 'test_lee*.py'

図を再作成する場合は Matplotlib と Noto Sans CJK を追加し、`python -m scripts.lee_year_plot` を実行する。[出力図](../docs/assets/Kiri_Lee_Years.png)は年別の日次集計と同一気象48条件の差を示す。

## 出力の読み方

- [year_contrast.csv](year_contrast.csv) は両山域で共通の地形区分を使う。区分ごとに、各山域の全終点該当経路に対するその区分の該当経路の面積加重比を求める。両山域で必要画素数と終点条件を満たす区分に、2つの比の小さい方を割り当て、合計が1になるよう正規化する。shared_mass_pct は正規化前の重み合計の百分率。ref は終点条件を満たす経路に占める再形成の割合、ref250 と ref500 は液水ゼロの区間の長さを変えた結果。repeat は終点が飽和高度以上の経路に占める飽和高度の複数回上向き通過の割合。delta_pp は佐渡北部から屋久島を引いた差（ポイント）。
- period が week の主設定は min_pixels が5。day はその日だけ、omit は指定日を除いた6日間。いずれも期間ごとに重みを計算し直す。fixed では2年の正規化前の週の重みの小さい方を使い、共通の388区分に限定して再正規化する。strata と sado_higher は fixed 行でも各年で条件を満たす区分についての件数を示す。
- [year_totals.csv](year_totals.csv) と [year_wind.csv](year_wind.csv) は地形区分間の重み調整前。day が0の行は7日分。eligible は出発条件に該当、end はそのうち終点条件にも該当、ref はさらに途中での液水の消失と再形成に該当した経路数。割合と風向別の weighted 列は緯度の余弦で面積を補正。風向は風が吹いてくる方角を北から時計回りに示す。
- [year_qa.csv](year_qa.csv) は2020年の地図に対する件数の照合結果。days の日別ファイルは対象画素の計数、16風向別の加重計数、時刻、項目名、タイル名を含む。対象画素の順序は terrain 内の row と col に対応する。

## 入力の出典

- air は両年の7月1〜7日 UTC の毎時ERA5再解析の部分抽出。ARCO ERA5 の model-level-1h-0p25deg.zarr-v1 のモデル面109〜137と full_37-1h-0p25deg-chunk-1.zarr-v3 の地表気圧。Geopotentialを9.80665で除して高度に換算。風上の36格子を収録。2020年の東西風・南北風のみ対象地点補間用の10格子を収録。2021年も対象位置では同じ格子を使用。2020年の入力は前回の[配布物の計算条件](../docs/MOUNTAIN_LEE.md)、2021年は[専用取得実行](https://github.com/zuizui0223/kiri/actions/runs/49681212690)を参照。
- terrain はGLO-90を画素中心に平均したDSMを対象地域と5 kmの風上領域に切り出したもの。各地点の標高・地形区分は前回の出力と同じ。作成元と手順は scripts/lee_terrain.py を参照。組み込みの地形はN30E130が屋久島、N38E138が佐渡北部。佐渡北部では南側のN37E138も風上断面に使用する。
- データは未較正のモデル例であり、地上の霧の観測、視程、降水や水の捕捉量は推定しない。
- Contains modified Copernicus Climate Change Service information. [ERA5](https://doi.org/10.24381/cds.143582cf), accessed via [ARCO ERA5](https://github.com/google-research/arco-era5). Neither the European Commission nor ECMWF is responsible for any use that may be made of this information.
- Derived terrain products produced using Copernicus WorldDEM-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA. All rights reserved.
