"""Consecutive hourly exceedances in area-mean model profiles."""
from pathlib import Path
import csv
import numpy as np

def write(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)

def runs(x,threshold):
    a=np.asarray(x,float)
    active=np.flatnonzero(a>=threshold)
    if not active.size:return []
    return [(int(v[0]),int(v[-1]),bool(v[0]==0 or np.isnan(a[v[0]-1])),
             bool(v[-1]==len(a)-1 or np.isnan(a[v[-1]+1])))
            for v in np.split(active,np.where(np.diff(active)>1)[0]+1)]

def weights(tile,ids,terrain=False):
    a=np.load('diel/'+tile+'.npz')
    x=a['longitude']*4;y=(a['latitude']+90)*4;u=x%1;v=y%1
    corners=(np.floor(y)*1440+np.floor(x)).astype(int)[:,None]+[0,1,1440,1441]
    w=np.stack([(1-u)*(1-v),u*(1-v),(1-u)*v,u*v],axis=1)
    area=a['area_weight']
    matrix=np.array([(w*(corners==k)).sum(1)*area/area.sum() for k in ids])
    q=matrix.sum(1)
    if terrain:
        assert np.allclose(matrix.sum(0),area/area.sum())
        return matrix,a['dsm_m']
    assert np.isclose(q.sum(),1)
    return q

def project(z,y,target):
    if not np.isfinite(z).all() or not (np.diff(z)<0).all():return np.full_like(target,np.nan,dtype=float)
    return np.interp(target,z[::-1],y[::-1],left=np.nan,right=np.nan)

def main():
    out=Path('hourly');out.mkdir(exist_ok=True)
    summary=[];detail=[];hourly=[];grid=[]
    for month in [2,7]:
        files=[np.load(f'raw/{month:02d}_{j}.npz') for j in range(4)]
        ids=files[0]['ids']
        assert all(np.array_equal(f['ids'],ids) and np.array_equal(f['level'],np.arange(91,138)) for f in files)
        times,z,cf,lwc=[np.concatenate([f[k] for f in files]) for k in ('utc','height_gpm','cf','clwc_kgkg')]
        assert np.array_equal(times,np.datetime64(f'2020-{month:02d}-01T00','h')+np.arange(168))
        for tile in ['N30E130','N38E138']:
            w=weights(tile,ids);ii=np.where(w>0)[0]
            if month==2:
                grid.extend(dict(tile=tile,native_id=k,weight=v) for k,v in zip(ids,w) if v>0)
            mat,dsm=weights(tile,ids,True)
            for h in ['DSM',750,1050,1550,2000,2500,3000,3150,3950]:
                if tile=='N38E138' and h!='DSM' and h>3150:continue
                key=dict(tile=tile,month=month,height_gpm=h)
                def get(arr):
                    if h=='DSM':
                        return np.array([sum(np.sum(mat[j]*project(z[t,j],arr[t,j],dsm)) for j in ii) for t in range(168)])
                    return np.array([[project(z[t,j],arr[t,j],h) for j in ii] for t in range(168)])@w[ii]
                x=get(np.where((cf>=0)&(cf<=1),cf,np.nan))
                y=get(np.where((lwc>=0)&(lwc<.1),lwc,np.nan))*1e6
                hourly.extend(dict(**key,utc=str(t)+'Z',cf=a,liquid_mgkg=b) for t,a,b in zip(times,x,y))
                for cut in [.25,.5,.75]:
                    r=runs(x,cut);valid=np.isfinite(x);n=valid.sum()
                    closed=[b-a+1 for a,b,l,u in r if not (l or u)]
                    for a,b,l,u in r:
                        detail.append(dict(**key,threshold=cut,first=str(times[a])+'Z',last=str(times[b])+'Z',
                           samples=b-a+1,span_h=b-a,left_censored=l,right_censored=u,
                           max_cf=x[a:b+1].max(),mean_liquid_mgkg=y[a:b+1].mean()))
                    summary.append(dict(**key,threshold=cut,valid=n,liquid_valid=np.isfinite(y).sum(),
                        mean_cf=np.nanmean(x) if n else '',mean_liquid_mgkg=np.nanmean(y) if np.isfinite(y).any() else '',
                        positive=int((x>=cut).sum()) if n else '',fragments=len(r) if n else '',
                        known_starts=sum(not l for a,b,l,u in r) if n else '',complete=len(closed) if n else '',
                        longest_samples=max((b-a+1 for a,b,l,u in r),default=0) if n else '',
                        mean_complete_samples=np.mean(closed) if closed else ''))
    for name,rows in [('series',hourly),('summary',summary),('runs',detail),('weights',grid)]:
        write(out/(name+'.csv'),rows)
if __name__=='__main__':main()
