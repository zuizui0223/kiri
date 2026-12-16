"""Extract dry inputs and separate simulated labels. Run one 24-hour block at a time."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import numpy as np
from scripts.lee_model import kernel
from scripts.lee_terrain import TILES,targets
from scripts.lee_year import read,compute,ROOT

TEMP = Path('work/lee_features')
BASIC = 'height slope_bin cos_aspect sin_aspect cos_wind sin_wind speed T p q lift lcl rise_above_lcl'.split()
SUMMARY = 'min max mean sd q10 q25 q50 q75 q90 total_descent max_step n_high'.split()
ORDER = 'max_drop height_before height_after drop_span peak_position valley_position'.split()
LABEL = ['day','hour','pixel','repeat','ref']
NAMES = BASIC+SUMMARY+ORDER+LABEL
YEARS = (2020,2021)


def terrain_features(z,d):
    """Input DSM from 5 km upwind towards the endpoint, dry LCL above origin."""
    assert z.shape==(len(d),51)
    dz = np.diff(z,axis=1)
    rel = z-z[:,0,None]
    heights = np.sort(rel,axis=1)
    summary = [heights[:,0],heights[:,-1],rel.mean(1),rel.std(1),
               *heights[:,[5,12,25,38,45]].T,np.maximum(-dz,0).sum(1),
               np.abs(dz).max(1),(rel>=d[:,None]).sum(1)]
    # Maximize the downhill excursion between an earlier crest and a later low.
    # Ties go to the earliest low and then the earliest occurrence of that crest.
    loss = np.maximum.accumulate(rel,axis=1)-rel
    ii = np.arange(len(z))
    j = loss.argmax(1)
    i = np.argmax(np.where(np.arange(51)<=j[:,None],rel,-np.inf),axis=1)
    drop = loss[ii,j]
    order = [drop,rel[ii,i],rel[ii,j],(j-i)*100,i*100,j*100]
    return summary,order


def extract(task):
    year,day,tile = task
    site = targets(tile)
    batches = []
    def capture(t,idx,z,angle,speed,T,p,q,d,repeat,ref):
        cls = site['key'][idx]
        aspect = (cls%10)*np.pi/4
        lift = z[:,-1]-z[:,0]
        x = [z[:,-1],cls%1000//10,np.cos(aspect),np.sin(aspect),
             np.cos(angle),np.sin(angle),speed,T,p,q,lift,d,lift-d]
        summary,order = terrain_features(z,d)
        labels = [np.full(len(idx),day),np.full(len(idx),t),idx,repeat,ref]
        rows = np.column_stack(x+summary+order+labels).astype('f4')
        assert rows.shape[1]==len(NAMES) and np.isfinite(rows).all()
        batches.append(rows)
    stats,_ = compute(site,read(year,day),on_end=capture)
    rows = np.concatenate(batches)
    name = f'{year}070{day}_{tile}'
    if (ROOT/'days'/(name+'.npz')).exists():
        with np.load(ROOT/'days'/(name+'.npz')) as f:
            np.testing.assert_array_equal(stats,f['stats'])
    pix = rows[:,NAMES.index('pixel')].astype(int)
    np.testing.assert_array_equal(np.bincount(pix,minlength=len(site['h'])),stats[4])
    np.testing.assert_array_equal(np.bincount(pix,weights=rows[:,-1],minlength=len(site['h'])),stats[5])
    np.save(TEMP/(name+'.npy'),rows)
    print(name,rows.shape,flush=True)


def generate(workers,route=None):
    TEMP.mkdir(exist_ok=True,parents=True)
    kernel()
    tasks=[(y,d,t) for y in YEARS for d in range(1,8) for t in TILES
           if route is None or t==TILES[(route+y-2020)%2]]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(extract,tasks))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--route',type=int,choices=[0,1])
    args=parser.parse_args()
    generate(args.workers,args.route)
