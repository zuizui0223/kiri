"""Out-of-year replay of Kiri reformation in the 300–1,000 m common range.
Use the unchanged 2020 sampler and water model. Only run the slow parcel
integration where the endpoint can reach its dry equilibrium saturation level.
"""
from pathlib import Path
import argparse
import numpy as np
from scipy.ndimage import map_coordinates
from scripts.lee_terrain import TILES,targets
from scripts.lee_paths import sample
from scripts.parcel_lcl import bolton,bolton_logsat
from scripts.lee_model import integrate
ROOT=Path('lee_cross')
COUNTS=['support','eligible','net','repeat','end','ref','ref250','ref500']
def archive2020():
    """Extract the reference July week from the earlier offline Lee package."""
    src=[];uv=[]
    for part in range(4):
        name=f'07_{part}.npz'
        with np.load('sourceair/'+name) as s,np.load('wind/'+name) as u:
            assert np.array_equal(s['utc'],u['utc']) and np.array_equal(s['level'],u['level'][18:])
            src.append(dict(s));uv.append(dict(u))
    data={k:np.concatenate([d[k] for d in src]) for k in ('p','T','q','cf','sp','utc','z') if k in src[0]}
    data.update({k:np.concatenate([d[k][:,:,18:] for d in uv]) for k in ['u','v']})
    (ROOT/'air').mkdir(exist_ok=True,parents=True)
    for day in range(7):
        block={k:v[day*24:day*24+24] for k,v in data.items()}
        np.savez_compressed(ROOT/'air'/f'2020070{day+1}.npz',**block,wind_ids=uv[0]['ids'],
                              ids=src[0]['ids'],level=src[0]['level'],pv=src[0]['pv'])
def read(year,day):
    assert year in [2020,2021] and 1<=day<=7
    with np.load(ROOT/'air'/f'{year}070{day}.npz') as f:a=dict(f)
    expected=np.datetime64(f'{year}-07-0{day}T00','h')+np.arange(24)
    np.testing.assert_array_equal(a['utc'],expected)
    assert len(a['ids'])==36 and (np.diff(a['ids'])>0).all()
    np.testing.assert_array_equal(a['level'],np.arange(109,138))
    assert (np.diff(a['z'],axis=2)<0).all()
    for k in ['z','u','v','T','q','cf','sp','pv']:assert np.isfinite(a[k]).all()
    A,B=a['pv'];ph=A+B*a['sp'][...,None]
    a['p']=(ph[...,1:]+ph[...,:-1])/2.
    assert (np.diff(a['p'],axis=2)>0).all()
    return a

def endpoint(T,p,q,rise):
    """Predict saturation under dry reference pressure and temperature."""
    td=T-(9.80665/1004)*rise
    return np.log(p*q/(.622+.378*q))+(1004/287.05)*np.log(td/T)>=bolton_logsat(td)
def compute(s,a,on_end=None):
    h,w=s['h'],s['w']
    stats=np.zeros((len(COUNTS),len(h)),np.uint8)
    sectors=np.zeros((16,len(COUNTS)))
    wx=a.get('wind_ids',a['ids']);wi=np.searchsorted(a['ids'],wx)
    assert np.array_equal(a['ids'][wi],wx)
    lo,sx,_,la,_,sy=s['tr']
    for t in range(24):
        sl=slice(t,t+1)
        u,v=sample(wx,a['z'][sl,wi],(a['u'][sl],a['v'][sl]),s['lon'],s['lat'],h).astype('f4')[:,0]
        spd=np.hypot(u,v);angle=np.arctan2(-u.astype(float),-v.astype(float))
        ok=np.isfinite(spd)
        sec=np.floor(((np.degrees(np.where(ok,angle,0))+11.25)%360)/22.5).astype(int)
        dr=-np.cos(angle)/s['dy'];dc=np.sin(angle)/s['dx']
        ii=np.flatnonzero(ok&(spd>=1))
        z0=map_coordinates(s['grid'],[s['r'][ii]+5000*dr[ii],s['c'][ii]+5000*dc[ii]],order=1,cval=np.nan)
        assert np.isfinite(z0).all()
        lon=lo+sx*(s['col'][ii]+5000*dc[ii]+.5)
        lat=la+sy*(s['row'][ii]+5000*dr[ii]+.5)
        p,T,q,cf=sample(a['ids'],a['z'][sl],[a[k][sl] for k in ['p','T','q','cf']],lon,lat,z0+100)[:,0]
        valid=np.isfinite(T+p+q+cf)&(q>0)
        use=valid&(cf<.05)
        D=np.zeros_like(T);D[use]=bolton(p[use],T[use],q[use])
        eligible=use&(D>0)
        net=np.zeros(len(ii),bool)
        net[eligible]=endpoint(T[eligible],p[eligible],q[eligible],(h[ii]-z0)[eligible])
        zidx=np.flatnonzero(net);j=ii[zidx]
        # From 5 km upstream to the terrain-following reference at the target.
        dist=np.arange(5000,0,-100)
        z=np.empty((len(j),51))
        z[:,:50]=map_coordinates(s['grid'],[s['r'][j,None]+dr[j,None]*dist,
                              s['c'][j,None]+dc[j,None]*dist],order=1,cval=np.nan)
        z[:,50]=h[j]
        out=integrate(z,T[zidx],p[zidx],q[zidx],spd[j],D[zidx])
        assert out['net_exact'].all()
        end=out['end_gkg']>=.01;repeat=out['episodes']>=2
        ref=[end&(out['maxgap_m']>=gap-1.e-7) for gap in [100,250,500]]
        assert not np.any(ref[0]&~repeat)
        if on_end is not None and end.any():
            idx=j[end]
            src=zidx[end]
            on_end(t,idx,z[end],angle[idx],spd[idx],T[src],p[src],q[src],D[src],
                   repeat[end],ref[0][end])
        for k,sel in enumerate([ii[valid],ii[eligible],j,j[repeat],j[end],*[j[flag] for flag in ref]]):
            stats[k,sel]+=1
            sectors[:,k]+=np.bincount(sec[sel],weights=w[sel],minlength=16)
    np.testing.assert_allclose(sectors.sum(0),stats@w,atol=1.e-6,rtol=1.e-10)
    return stats,sectors
def run(year,day):
    a=read(year,day);dest=ROOT/'days';dest.mkdir(exist_ok=True,parents=True)
    for tile in TILES:
        s=targets(tile)
        stats,weather=compute(s,a)
        print(year,day,tile,stats.sum(1),flush=True)
        np.savez_compressed(dest/f'{year}070{day}_{tile}.npz',stats=stats,sectors=weather,fields=COUNTS,utc=a['utc'],tile=tile)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('year',type=int)
    ap.add_argument('day',type=int)
    args=ap.parse_args()
    run(args.year,args.day)
