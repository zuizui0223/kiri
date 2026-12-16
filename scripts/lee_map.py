"""Kiri. Travel from the last downward saturation crossing to target.
Reproduce the original clear/ridge source mask before solving a second time.
"""
import sys
from pathlib import Path
import numpy as np
import rasterio as rio
from rasterio.windows import Window
from scipy.ndimage import map_coordinates
from scripts.mountain_horizon import load_grid
from scripts.mountain_lift import air,interpolate
from scripts.parcel_lcl import bolton
from scripts.lee_model import integrate
from scripts.mountain_runs import write
from scripts.lee_paths import read_week,sample

ROOT=Path('lee')
FIELDS={'eligible':('count','風上の空気が少雲かつ未飽和で判定可能な時点数'),
        'ridge':('count','経路途中のみで平衡の飽和条件を満たす時点数'),
        'warm_ridge':('count','途中のみのうち経路の計算気温が常に0℃以上の時点数'),
        'net':('count','対象地点までの正味標高差で平衡の飽和条件を満たす時点数'),
        'net_repeat':('count','net のうち飽和高度を複数回上向きに通過した時点数'),
        'net_end001':('count','net のうち終点の液水混合比が0.01 g/kg乾燥空気以上の時点数'),
        'reformed':('count','net_end001 のうち以前にも0.01 g/kg以上となり、液水ゼロが100 m以上続いた後に再形成した時点数'),
        'reformed_share':('1','reformed / net_end001'),
        'arrive_any':('count','ridge のうち終点に液水が残る時点数'),
        'arrive_001':('count','ridge のうち終点で0.01 g/kg乾燥空気以上の時点数'),
        'after_m':('m','最後の下降通過から終点までの平均水平距離'),
        'after_s':('s','最後の下降通過から終点までの平均移流時間'),
        'extra_m':('m','最後の下降通過後、消失または終点までの平均水平距離'),
        'peak_gkg':('g/kg','途中のみの経路における最大液水混合比の平均'),
        'end_gkg':('g/kg','途中のみの経路における終点液水混合比の平均'),
        'fraction_001':('1','arrive_001 / ridge。0〜1で表示')}
def run(tile,m):
    root=ROOT/'layers'/tile/f'2020{m:02d}01-07'
    root.mkdir(parents=True,exist_ok=True)
    with rio.open(f'lift/{tile}_{m:02d}.tif') as f:
        tr=f.transform
        old={k:f.read(f.descriptions.index(k)+1) for k in ['clear','ridge_only','net']}
        r,c=np.where(old['clear']>=0)
        prev={k:v[r,c] for k,v in old.items()}
    with rio.open(f'hourly/{tile}_2020{m:02d}.tif') as f:
        rr,cc=np.where(f.read_masks(1)>0)
        win=Window(int(cc.min()),int(rr.min()),int(np.ptp(cc)+1),int(np.ptp(rr)+1))
        outtr=f.window_transform(win)
        assert f.transform==tr
    lat=tr.f+tr.e*(r+.5);lon=tr.c+tr.a*(c+.5)
    w=np.cos(np.radians(lat))
    h=np.load(f'cloud/{tile}/summary.npz')['dsm_height_m'][r,c].astype(float)
    grid=load_grid(tile)
    assert np.max(abs(grid[r,c]-h))<1.e-4
    raw,wind=read_week('raw',m),read_week('wind',m)
    assert np.array_equal(raw['ids'],wind['ids']) and np.array_equal(raw['utc'],wind['utc'])
    data=air(m)
    sums={k:np.zeros(len(r)) for k in FIELDS if k not in ['fraction_001','reformed_share']}
    check={k:np.zeros(len(r)) for k in prev}
    nflip=total=0
    for t in range(168):
        u,v=sample(raw['ids'],raw['height_gpm'][t:t+1],(wind['u'][t:t+1],wind['v'][t:t+1]),lon,lat,h).astype('f4')[:,0]
        speed=np.hypot(u,v)
        th=np.arctan2(-u.astype(float),-v.astype(float))
        dr=-np.cos(th)/(-111132*tr.e);dc=np.sin(th)/(111320*tr.a*w)
        rr=r+5000*dr;cc=c+5000*dc
        source=map_coordinates(grid,[rr,cc],order=1,cval=np.nan)
        assert np.isfinite(source).all()
        p,T,q,cf=interpolate(data,t,(tr.c+(cc+.5)*tr.a)*4,(tr.f+(rr+.5)*tr.e+90)*4,source+100)
        take=(speed>=1)&np.isfinite(p+T+q+cf)&(q>0)&(cf<.05)
        D=np.zeros(len(r));D[take]=bolton(p[take],T[take],q[take])
        j=np.where(take&(D>0))[0]
        z=np.empty((51,len(j)))
        z[0]=source[j];z[-1]=h[j]
        for k in range(1,50):
            step=(50-k)*100
            z[k]=map_coordinates(grid,[r[j]+step*dr[j],c[j]+step*dc[j]],order=1,cval=np.nan)
        out=integrate(z.T,T[j],p[j],q[j],speed[j],D[j],onlyridge=False)
        old_net=z[-1]-z[0]>=D[j];old_ridge=(z.max(0)-z[0]>=D[j])&~old_net
        check['clear'][j]+=1;check['net'][j]+=old_net;check['ridge_only'][j]+=old_ridge
        ridge=out['ridge_exact'];net=out['net_exact']
        nflip+=int(((old_net!=net)|(old_ridge!=ridge)).sum());total+=len(j)
        a=sums
        a['eligible'][j]+=1;a['ridge'][j]+=ridge;a['net'][j]+=net
        a['net_repeat'][j]+=net&(out['episodes']>=2)
        a['net_end001'][j]+=net&(out['end_gkg']>=.01)
        a['reformed'][j]+=net&(out['end_gkg']>=.01)&(out['maxgap_m']>=100.-1.e-7)
        a['warm_ridge'][j]+=ridge&(out['min_K']>=273.15)
        a['arrive_any'][j]+=ridge&(out['end_gkg']>0.)
        a['arrive_001'][j]+=ridge&(out['end_gkg']>=.01)
        for key in ['after_m','extra_m','end_gkg']:
            a[key][j]+=out[key]*ridge
        a['peak_gkg'][j]+=out['max_gkg']*ridge
        a['after_s'][j]+=out['after_m']/speed[j]
        if t%42==41:print(tile,m,t,total,nflip,flush=True)
    for k in check:np.testing.assert_array_equal(check[k],prev[k])
    assert np.all(sums['arrive_001']<=sums['arrive_any']) and np.all(sums['arrive_any']<=sums['ridge'])
    assert np.all(sums['net']+sums['ridge']<=sums['eligible'])
    den=np.dot(w,sums['ridge'])
    def mean(v):return np.dot(v,w)/den
    summary=dict(tile=tile,month=m,n=len(r),eligible=total,changed=nflip,
          ridge_hours=int(sums['ridge'].sum()),end_any_n=int(sums['arrive_any'].sum()),
          end_001_n=int(sums['arrive_001'].sum()),warm_pct=100*mean(sums['warm_ridge']),
          after_m=mean(sums['after_m']),after_s=mean(sums['after_s']),
          extra_m=mean(sums['extra_m']),end_any_pct=100*mean(sums['arrive_any']),
          end_001_pct=100*mean(sums['arrive_001']),peak_gkg=mean(sums['peak_gkg']),
          end_gkg=mean(sums['end_gkg']),net_repeat_pct=100*np.dot(w,sums['net_repeat'])/np.dot(w,sums['net']))
    summary.update(reformed_n=int(sums['reformed'].sum()),net_end001_n=int(sums['net_end001'].sum()),
                   reformed_pct=100*np.dot(w,sums['reformed'])/np.dot(w,sums['net_end001']))
    assert np.all(sums['reformed']<=sums['net_end001']) and np.all(sums['net_end001']<=sums['net'])
    sums['fraction_001']=sums['arrive_001'];sums['reformed_share']=sums['reformed']
    for k,(unit,label) in FIELDS.items():
        values=sums[k]
        if unit!='count':
            base=sums['net_end001'] if k=='reformed_share' else sums['ridge']
            values=np.divide(values,base,out=np.full_like(values,-9999),where=base>0)
        arr=np.full((int(win.height),int(win.width)),-9999,'f4')
        arr[r-int(win.row_off),c-int(win.col_off)]=values
        path=root/f'{k}.tif'
        with rio.open(path,'w',driver='COG',transform=outtr,crs='EPSG:4326',height=arr.shape[0],
                      width=arr.shape[1],count=1,dtype='float32',nodata=-9999,compress='deflate',
                      blocksize=128,overview_resampling='nearest') as dst:
            dst.write(arr,1);dst.set_band_description(1,k);dst.set_band_unit(1,unit)
            dst.update_tags(region=tile,month=m,model='single_size_liquid_100M_per_kg',definition=label)
        with rio.open(path) as f:
            assert f.tags(ns='IMAGE_STRUCTURE')['LAYOUT']=='COG' and f.transform.almost_equals(outtr)
            np.testing.assert_array_equal(f.read(1),arr)
    write(ROOT/f'map_{tile}_{m:02d}.csv',[summary])
    print(summary)
if __name__=='__main__':
    if len(sys.argv)>1:run(sys.argv[1],int(sys.argv[2]))
    else:
        for month in [2,7]:
            for tile in ['N30E130','N38E138']:run(tile,month)
