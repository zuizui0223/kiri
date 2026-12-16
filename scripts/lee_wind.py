"""Build the common-air scenario cube and check its conditional rates."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scripts.lee_common_air import BEARINGS, LCLS, P0, T0, WIND, humidity, paths
from scripts.lee_terrain import targets,TILES
from scripts.lee_model import integrate,kernel

ROOT = Path('lee_cross')
WIND_DIR = ROOT/'wind'


def scenarios(site, bearing):
    z = paths(site, bearing)
    states = []
    for lev in LCLS:
        initial = [np.full(len(z),s) for s in (T0,P0,humidity(lev),WIND,lev)]
        out = integrate(z,*initial)
        end = out['net_exact'] & (out['end_gkg'] >= .01)
        ref = end & (out['maxgap_m'] >= 100.-1e-7)
        states.append(end.astype('u1') + ref.astype('u1'))
    return np.stack(states)


def validate(data, sites):
    # Rebuild the shared area weights from the two categorical cubes.
    k = np.union1d(*[s['key'] for s in sites])
    ix = [np.searchsorted(k,s['key']) for s in sites]
    keep = np.all([np.bincount(i,minlength=len(k)) >= 5 for i in ix],axis=0)
    def area(j,mask=1):
        return np.bincount(ix[j],weights=sites[j]['w']*mask,minlength=len(k))[keep]
    A = np.stack([area(j) for j in range(2)])
    w = np.min(A/np.array([s['w'].sum() for s in sites])[:,None],axis=0)
    w /= w.sum()
    with (ROOT/'common_forcing.csv').open() as f:
        compare = {(float(r['upwind_deg']),int(r['lcl_m'])):r for r in csv.DictReader(f)}
    assert len(compare)==48
    for i,b in enumerate(BEARINGS):
        for m,h in enumerate(LCLS):
            r = compare[b,h]
            den = np.stack([area(j,data[j][i,m]>0) for j in range(2)])/A
            num = np.stack([area(j,data[j][i,m]==2) for j in range(2)])/A
            shared = w*den.min(axis=0)
            cond = np.divide(num,den,out=np.zeros_like(den),where=den>0) @ shared/shared.sum()
            for field,val in [('end',den@w),('reformed_all',num@w),('reformed_shared_end',cond)]:
                np.testing.assert_allclose(val*100,[float(r[p+'_'+field+'_pct']) for p in ('yaku','sado')],
                                           rtol=0,atol=.51e-6)


def build(workers):
    WIND_DIR.mkdir(parents=True,exist_ok=True)
    kernel()
    sites = [targets(t) for t in TILES]
    cubes = []
    for tile,s in zip(TILES,sites):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            state = np.stack(list(pool.map(lambda b:scenarios(s,b),BEARINGS)))
        assert state.shape==(16,3,len(s['h']))
        np.savez_compressed(WIND_DIR/(tile+'.npz'),state=state,bearing=BEARINGS,lcl_m=LCLS,
                            row=s['row'],col=s['col'],transform=s['tr'])
        print(tile,np.bincount(state.ravel()),flush=True)
        cubes.append(state)
    validate(cubes,sites)
    print('All 48 scenarios match the reference.')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=2)
    build(ap.parse_args().workers)
