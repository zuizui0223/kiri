"""Export the 2020 lee COGs without raw meteorology or network access.

Run python -m scripts.lee_export [--source .] [--out dist].
Dependencies: numpy, rasterio, matplotlib, Noto Sans CJK.
The 66 files and their paths are listed in the release's index.csv.
"""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import rasterio

from scripts import lee_view

TILES = ('N30E130', 'N38E138')
WEEKS = ('20200201-07', '20200701-07')
README = """# Kiri 山岳版　尾根を越えた雲水の行方

Kiri_Lee.html をブラウザで開くと、屋久島（N30E130）と佐渡北部（N38E138）の地形と16指標を平面と立体で比較できます。地図の凡例を超える値も、地点を選択して確認できます。

対象期間は2020年2月・7月の各1〜7日 UTC、各168時点。ERA5の0.25度格子の大気を地形に合わせて補間しました。出発点の雲量が5%未満で未飽和、水平風速が1 m/s以上の条件に限定したモデル事例です。

- lee/layers は16指標 × 2山域 × 2期間の単一バンドCOG、layers は各山域の標高です。EPSG:4326、3秒角、欠測値 −9999。0は有効値です。定義・単位・分母は index.csv で確認できます。
- ridge は途中だけで飽和高度に達した時点数。extra_m は最後に飽和高度を下回ってから液水が尽きるか終点に着くまでの平均水平距離。fraction_001 は ridge のうち終点の液水混合比が乾燥空気1 kgあたり0.01 g以上の割合です。
- net_end001 は終点で飽和高度以上かつ液水が基準以上の時点数。reformed_share はそのうち途中で基準に達し、液水ゼロの区間が100 m以上続いた後に再形成した割合です。
- 割合の原値は0〜1で、HTMLは百分率表示です。平均と割合は分母0で欠測、1〜4の値はCOGに残し、図とHTML上では灰色としました。qa.csv は分母の小さい画素も含めた検査値です。

風上5 km、地上100 m、風向と水平風速が一定、雲粒数1億個/kgとした液相モデルです。流線の迂回、混合、降水、沈着、氷相を含みません。特に2月の佐渡北部では氷相の影響に注意してください。霧の実測値や季節の平年値は推定していません。

Derived terrain products produced using Copernicus WorldDEM-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA. All rights reserved.
"""


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def stage(source):
    index, qa = [], []
    for tile in TILES:
        for week in ('static', *WEEKS):
            x = {}
            for key, label, _, _, _, _, _, den in lee_view.FIELDS:
                if (week == 'static') != (key == 'dsm_height_m'):
                    continue
                path = (Path(f'layers/{tile}/static/{tile}_static_dsm_height_m.tif')
                        if week == 'static' else Path(f'lee/layers/{tile}/{week}/{key}.tif'))
                path.parent.mkdir(parents=True, exist_ok=True)
                copyfile(source / path, path)
                with rasterio.open(path) as f:
                    check(f.tags(ns='IMAGE_STRUCTURE').get('LAYOUT') == 'COG' and
                          f.descriptions == (key,) and f.crs.to_epsg() == 4326 and
                          f.nodata == -9999 and f.units[0], path)
                    a = f.read(1, masked=True).astype(float)
                    check(a.count() and np.isfinite(a.compressed()).all() and a.min() >= 0, path)
                    if f.units[0] == 'count':
                        check(a.max() <= 168 and (a.compressed() % 1 == 0).all(), path)
                    x[key] = a
                    index.append(dict(path=path.as_posix(), metric=key, unit=f.units[0],
                                      definition=f.tags().get('definition', label),
                                      denominator=den, valid=a.count(), min=a.min(),
                                      max=a.max(), sha256=digest(path)))
            if week == 'static':
                continue
            for key, *_, den in lee_view.FIELDS[:-1]:
                expected = (x[den] <= 0).filled(True) if den else np.ma.getmaskarray(x['eligible'])
                np.testing.assert_array_equal(expected, np.ma.getmaskarray(x[key]))
            for field, parent in [('warm_ridge','ridge'), ('arrive_001','arrive_any'),
                                  ('arrive_any','ridge'), ('net_repeat','net'), ('net_end001','net'),
                                  ('reformed','net_repeat'), ('reformed','net_end001'),
                                  ('extra_m','after_m'), ('end_gkg','peak_gkg')]:
                check(np.ma.all(x[field] <= x[parent]), (tile, week, field, parent))
            check(np.ma.all(x['ridge'] + x['net'] <= x['eligible']), (tile, week))
            qa.append(dict(tile=tile, week_utc=week, layers=len(x),
                           pixels=x['eligible'].count(),
                           **{k:int(x[k].sum()) for k in ['eligible','ridge','arrive_001',
                                                           'net_end001','reformed']}))
    check(len(index) == 66, 'Expected 64 indicator maps and two DSM files')
    write_csv(Path('index.csv'), index)
    write_csv(Path('qa.csv'), qa)
    Path('README.md').write_text(README, encoding='utf-8')


def render(source):
    import matplotlib
    matplotlib.use('Agg')
    from scripts import lee_plot
    if lee_plot.font == 'sans-serif':
        raise RuntimeError('Install fonts-noto-cjk before exporting Japanese figures')
    # The viewer also verifies grid alignment, ratio values and display encoding.
    lee_view.build()
    lee_plot.maps()
    for name in ('profiles', 'terrain_strata'):
        path = Path('lee') / (name + '.csv')
        if (source / path).is_file():
            copyfile(source / path, path)
            if name == 'profiles':
                lee_plot.profiles()
            else:
                from scripts import lee_compare
                lee_compare.build()


def archive(output):
    paths = sorted(p for p in Path('.').rglob('*') if p.is_file())
    sums = {p.as_posix():digest(p) for p in paths}
    meta = dict(product='Kiri Lee 2020', commit=os.getenv('GITHUB_SHA'), sha256=sums)
    Path('manifest.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    name = 'Kiri_Lee_Release.zip'
    with ZipFile(name, 'w') as z:
        for path in [*paths, Path('manifest.json')]:
            z.writestr(ZipInfo(path.as_posix()), path.read_bytes(), compress_type=ZIP_DEFLATED)
    with ZipFile(name) as z:
        check(z.testzip() is None, 'ZIP checksum failure')
        check(all(sha256(z.read(k)).hexdigest() == v for k,v in sums.items()), 'SHA-256 mismatch')
    checksum = digest(Path(name))
    output.mkdir(parents=True, exist_ok=True)
    for p in [Path(name), Path('manifest.json'), Path('qa.csv'), Path('Kiri_Lee.html'),
              *Path('.').glob('Kiri_Lee*.png')]:
        copyfile(p, output / p.name)
    (output / (name + '.sha256')).write_text(f'{checksum}  {name}\n', encoding='ascii')
    print(f'Verified 66 COGs and {len(sums)} manifest entries. {name} {checksum}')


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--source', type=Path, default=Path('.'))
    arg.add_argument('--out', type=Path, default=Path('dist'))
    args = arg.parse_args()
    source, output = args.source.resolve(), args.out.resolve()
    before = Path.cwd()
    with TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            stage(source)
            render(source)
            archive(output)
        finally:
            os.chdir(before)


if __name__ == '__main__':
    main()
