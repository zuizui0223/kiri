"""Kiri pilot. Export separate lossless COGs with per-layer coverage checks."""
import csv
import hashlib
from pathlib import Path
import numpy as np
import rasterio as rio
from rasterio.windows import Window

ROOT = Path('layers')
NA = -9999.
# Variable, units, Japanese definition
FIELDS = {
    'hourly': [
        ('mean_cf','1','地表高度の平均モデル雲量'),
        ('cf50_samples','samples','雲量が0.5以上の毎時標本数'),
        ('cf50_frequency','1','雲量が0.5以上の標本数を168で割った割合'),
        ('cf50_starts','events','雲量が0.5未満から0.5以上になった回数。週の初時刻を除く'),
        ('cf50_longest_samples','samples','雲量0.5以上の最長連続標本数。n標本なら両端はn−1時間差'),
        ('cf50_left_active','flag','最初の標本で雲量0.5以上なら1。開始時刻不明'),
        ('cf50_right_active','flag','最後の標本で雲量0.5以上なら1。終了時刻不明')],
    'liquid': [
        ('mean_g_m3','g/m3','全時点の格子平均雲液水濃度の平均'),
        ('p95_g_m3','g/m3','全時点の格子平均雲液水濃度の95パーセンタイル'),
        ('cf50_mean_g_m3','g/m3','雲量0.5以上の時点のみの平均濃度。該当なしは欠測')],
    'flux': [
        ('horizontal','g/m2/s','潜在的な水平雲水輸送の大きさの平均'),
        ('slope_flux_1','g/m2/s','雲水輸送の斜面に向かう成分の平均。勾配は両側各1画素の差分')],
    'horizon': [
        ('angle_5km','degree','風上の最大仰角の斜面フラックス加重平均。斜面フラックス計0は欠測'),
        ('share_5km','1','風上最大仰角10度以上のときの斜面フラックス寄与割合。総量0は欠測')],
    'lift': [
        ('valid','samples','風速1 m/s以上で出発大気を補間できた時点数'),
        ('source_cloud','samples','validのうち出発雲量0.05以上の時点数'),
        ('source_sat','samples','validのうち出発雲量0.05未満かつ出発時に飽和の時点数'),
        ('clear','samples','validのうち出発雲量0.05未満かつ出発時に未飽和の時点数'),
        ('high_clear','samples','clearのうち風上の最大仰角が10度以上の時点数'),
        ('net','samples','clearのうち終点までの標高差で飽和に届く時点数'),
        ('ridge_only','samples','clearのうち途中の高所でのみ飽和に届く時点数'),
        ('short','samples','clearのうち途中も終点も飽和に届かない時点数'),
        ('mean_lcl','m','clearにおける飽和に必要な上昇距離の平均'),
        ('mean_rise','m','clearにおける終点までの正味上昇量の平均。下降は0とする'),
        ('net_share','1','netをclearで割った割合。分母0は欠測'),
        ('ridge_share','1','ridge_onlyをclearで割った割合。分母0は欠測')]}
STATIC = [('dsm_height_m','m','山岳の地表面高度。毎時雲量の対象域に限定'),
          ('slope_deg','degree','地表面の傾斜角。勾配は両側各1画素の差分'),
          ('upslope_azimuth','degree','上り方向の方位角。北0度・時計回り。下り斜面の向きは180度を加えて360度で剰余')]
NOTE = """# Kiri 山岳用の単一指標ラスタ

index.csv の相対パスを選び、QGIS等で1枚ずつ開けます。static は両期間で共通です。
dsm_height_m を3D表示の標高に使うと、同じ格子に指標を重ねられます。上が北、右が東、EPSG:4326、3秒角。表示の標高は地表面モデルであり、樹冠等を含む場合があります。

- 2020年2月・7月の各1〜7日 UTC、各168時点。ERA5の0.25度格子からの補間値。観測された霧の発生確率、雲内の濃さ、降水量、沈着量、季節の平年値は推定していません。
- 屋久島と佐渡北部の対象域ごとに同じ矩形で切り出しました。毎時全期間で補間できる山岳部分のみを収録。佐渡はタイル境界で切れます。地形勾配が不明な縁辺では斜面、風上地形、上昇関連の値も欠測になります。欠測は −9999 です。0 は有効値です。
- 単位1は0〜1の無次元比です。雲量0.5は探索用です。最長連続標本数は霧の持続時間そのものを表しません。区間端での打ち切りは left_active と right_active で確認できます。
- horizon は32方位の最大仰角を使います。lift は毎時の風向で5 km風上の地上100 mから同じ地上高を保つ仮定で水面飽和条件を調べます。仰角は両者とも300 m〜5 km。上昇に関する割合は clear を分母とします。少数時点も残しており、図の表示と合わせる場合は clear が12未満の画素を除外してください。
- 単一バンドのCloud Optimized GeoTIFFです。解析には原解像度を使用してください。縮小プレビューは最近傍です。再計算用一式のルートで python -m scripts.lift_tiles を実行できます。

Derived terrain products produced using Copernicus WorldDEM-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
"""

def main():
    rows = []
    for tile,name in [('N30E130','屋久島'),('N38E138','佐渡北部')]:
        with rio.open(f'hourly/{tile}_202002.tif') as seed:
            mask = seed.read_masks(1)>0
            y,x = np.where(mask)
            win = Window(int(x.min()),int(y.min()),int(np.ptp(x))+1,int(np.ptp(y))+1)
            tr = seed.window_transform(win)
            base = seed.transform
            assert seed.crs.to_epsg()==4326 and base.e<0 and base.a>0
        def output(period,kind,meta,a):
            key,unit,label = meta
            file = ROOT/tile/period/f'{tile}_{period}_{key}.tif'
            file.parent.mkdir(exist_ok=True,parents=True)
            assert a.shape == (win.height,win.width)
            valid = a!=NA
            assert np.isfinite(a).all() and valid.any()
            if unit=='1':assert np.all((a[valid]>=0)&(a[valid]<=1))
            with rio.open(file,'w',driver='COG',transform=tr,crs='EPSG:4326',height=win.height,
                          width=win.width,count=1,dtype=a.dtype,nodata=NA,compress='deflate',
                          blocksize=128,overview_resampling='nearest') as dst:
                dst.write(a,1)
                dst.set_band_description(1,key)
                dst.set_band_unit(1,unit)
                dst.update_tags(region=tile,period=period,source=kind,definition=label)
            with rio.open(file) as f:
                assert f.tags(ns='IMAGE_STRUCTURE').get('LAYOUT')=='COG' and f.overviews(1)
                assert f.crs.to_epsg()==4326 and f.transform.almost_equals(tr,precision=1.e-12)
                assert f.units[0]==unit and f.nodata==NA
                assert np.array_equal(f.read(1),a) and np.array_equal(f.read_masks(1)>0,valid)
            rows.append(dict(相対パス=file.relative_to(ROOT).as_posix(),地域=name,期間UTC=period,区分=kind,
                      指標=key,定義=label,単位=unit,欠測値=NA,有効画素数=valid.sum(),
                      最小=a[valid].min(),最大=a[valid].max(),sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
        dsm = np.load(f'cloud/{tile}/summary.npz')['dsm_height_m']
        output('static','cloud',STATIC[0],np.where(mask,dsm,NA)[win.toslices()])
        for m in ('02','07'):
            for kind,fields in FIELDS.items():
                stem = ('2020' if kind=='hourly' else '')+m
                with rio.open(f'{kind}/{tile}_{stem}.tif') as f:
                    assert f.shape==mask.shape and f.transform==base and f.crs.to_epsg()==4326 and f.nodata==NA
                    def read(key):
                        arr = f.read(f.descriptions.index(key)+1)
                        assert not np.any((arr!=NA)&~mask)
                        return arr[win.toslices()]
                    if kind=='flux':
                        for meta in STATIC[1:]:
                            a=read(meta[0])
                            if m=='02': output('static',kind,meta,a)
                            else:
                                with rio.open(ROOT/tile/'static'/f'{tile}_static_{meta[0]}.tif') as first:
                                    assert np.array_equal(a,first.read(1))
                    for meta in fields:
                        if meta[0]=='cf50_frequency':
                            a=read('cf50_samples').astype('float64')
                            a[a!=NA]/=168
                        else:a=read(meta[0])
                        output(f'2020{m}01-07',kind,meta,a)
    with open(ROOT/'index.csv','w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (ROOT/'README.md').write_text(NOTE,encoding='utf-8')
    print('Verified',len(rows),'single-band COGs')

if __name__=='__main__':main()
