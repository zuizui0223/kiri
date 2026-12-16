# 雲水の再形成と風上地形

[同一気象条件](../docs/LEE_COMMON_AIR.md)と[別年の再計算](../docs/LEE_CROSS_YEAR.md)を分けて扱う。[GitHub Actions](https://github.com/zuizui0223/kiri/actions/workflows/lee-replay.yml) で同梱の入力から両方を再計算できる。再計算には Linux、C++17、Python 3.11、numpy、scipy、rasterio が必要。リポジトリのルートから実行する。

    python -m scripts.lee_common_air --workers 2
    for day in 1 2 3 4 5 6 7
    do
      python -m scripts.lee_year 2020 "$day"
      python -m scripts.lee_year 2021 "$day"
    done
    python -m scripts.lee_year_stats
    python -m unittest discover -s tests -p 'test_lee*.py'

## 入力の出典

- air は両年の7月1〜7日 UTC の毎時ERA5再解析の部分抽出。ARCO ERA5 の model-level-1h-0p25deg.zarr-v1 のモデル面109〜137と full_37-1h-0p25deg-chunk-1.zarr-v3 の地表気圧。Geopotentialを9.80665で除して高度に換算。風上の36格子を収録。2020年の東西風・南北風のみ対象地点補間用の10格子を収録。2021年も対象位置では同じ格子を使用。2020年の入力は前回の[配布物の計算条件](../docs/MOUNTAIN_LEE.md)、2021年は[専用取得実行](https://github.com/zuizui0223/kiri/actions/runs/49681212690)を参照。
- terrain はGLO-90を画素中心に平均したDSMを対象地域と5 kmの風上領域に切り出したもの。各地点の標高・地形区分は前回の出力と同じ。作成元と手順は scripts/lee_terrain.py を参照。組み込みの地形はN30E130が屋久島、N38E138が佐渡北部。佐渡北部では南側のN37E138も風上断面に使用する。
- データは未較正のモデル例であり、地上の霧の観測、視程、降水や水の捕捉量は推定しない。
- Contains modified Copernicus Climate Change Service information. [ERA5](https://doi.org/10.24381/cds.143582cf), accessed via [ARCO ERA5](https://github.com/google-research/arco-era5). Neither the European Commission nor ECMWF is responsible for any use that may be made of this information.
- Derived terrain products produced using Copernicus WorldDEM-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA. All rights reserved.
