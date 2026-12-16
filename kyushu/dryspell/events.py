import numpy as np,pandas as pd
from pathlib import Path
def longest(state):
    # longest consecutive True run, including censored ends
    current=np.zeros(state.shape[1],int)
    peak=current.copy()
    for v in state:
        current=(1+current)*v
        peak=np.maximum(current,peak)
    return peak
def fields(path,d):
    with np.load(path) as a:
        ids=a['ids'];z=a['height_gpm'];cf=a['cf']
        t=a['T'];q=a['q'];sp=a['sp'];pv=a['pv'];utc=a['utc']
        assert np.array_equal(a['level'],np.arange(91,138))
    assert len(set(ids))==221 and np.all(np.diff(z,axis=2)<0)
    assert np.all((t>150)&(t<350)) and np.all((q>=0)&(q<.1))
    assert np.all((sp>20000)&(sp<110000))
    ph=pv[0]+sp[...,None]*pv[1]
    assert np.all(np.diff(ph,axis=-1)>0) and np.allclose(ph[...,-1],sp)
    x=d.x.to_numpy()*4;y=(d.y.to_numpy()+90)*4
    u=x%1;v=y%1
    corners=(y.astype(int)*1440+x.astype(int))[:,None]+[0,1,1440,1441]
    weights=np.stack([(1-u)*(1-v),u*(1-v),(1-u)*v,u*v],axis=1)
    assert np.isin(corners,ids).all()
    height=d.z.to_numpy()
    p=(ph[...,1:]+ph[...,:-1])/2
    temp=t.astype(float)-273.15
    es=.6108*np.exp(17.27*temp/(temp+237.3))
    ea=q*p/(.622+.378*q)/1000
    vpd=np.maximum(es-ea,0.)
    out=np.zeros((len(utc),len(d),3))
    for k,n in enumerate(ids):
        w=(weights*(corners==n)).sum(1)
        use=w>0
        if not use.any():continue
        assert height[use].max()<z[:,k,0].min()
        out[:,use,2]+=w[use]*(height[use]<z[:,k,-1,None])
        for idx,arr in enumerate([cf,vpd]):
            out[:,use,idx]+=w[use]*np.array([np.interp(height[use],z[j,k,::-1],arr[j,k,::-1]) for j in range(len(utc))])
    assert np.isfinite(out).all() and out.min()>=0 and out[:,:,0].max()<=1.000001
    return utc,out

def select(d):
    a=np.load('vpd.npz')
    assert np.array_equal(a['time'].astype('datetime64[M]'),np.datetime64('1991-01','M')+np.arange(360))
    b=d.query("region=='Kyushu'")
    i=np.abs(b.y.values[:,None]-a['lat']).argmin(1)
    j=np.abs(b.x.values[:,None]-a['lon']).argmin(1)
    ij=np.unique(np.c_[i,j],axis=0)
    V=a['x'][7::12,ij[:,0],ij[:,1]]
    r=pd.DataFrame(dict(year=np.arange(1991,2021),cells=len(ij),august_kpa=V.mean(1))).sort_values('august_kpa',ascending=False)
    assert list(r.year.head(3))==[2016,2001,2013]
    r.to_csv('dryspell/selection.csv',index=False)

def sustained(state, length=6):
    # Hours belonging to runs >= length; count the initial segment once.
    run=np.zeros(state.shape[1],int)
    total=run.copy()
    for hour in state:
        run=(run+1)*hour
        total+=length*(run==length)+(run>length).astype(int)
    return total

def metrics(V,C,S):
    v,c=[x.reshape(31,24,-1) for x in (V,C)]
    result=dict(vpd=V.mean(0),sub=S.mean(0),cloud=(C>=.25).mean(0))
    ref=c<=.05
    n=ref.sum(0)
    match=(c>=.25)&(n>=3)
    alt=np.where(match,(v*ref).sum(0)/np.maximum(1,n),v).reshape(V.shape)
    result['supported']=match.mean((0,1))
    result['delta']=(alt-V).mean(0)
    # Sensitivity: nearest qualifying day, earlier day wins ties, no wraparound.
    near=v.copy()
    todo=match.copy()
    for lag in range(1,31):
        for i,j in [(slice(lag,None),slice(None,-lag)),(slice(None,-lag),slice(lag,None))]:
            take=todo[i]&ref[j]
            near[i][take]=v[j][take]
            todo[i][take]=False
        if not todo.any():break
    assert not todo.any()
    near=near.reshape(V.shape)
    result['near_delta']=(near-V).mean(0)
    for tag,threshold in [('05',.5),('10',1.),('15',1.5)]:
        actual=V>=threshold
        base=longest(actual)
        result['peak'+tag]=base
        prolonged=sustained(actual)
        result['sustained'+tag]=prolonged
        result['hours'+tag]=actual.sum(0)
        for prefix,cf in [('mean',alt),('near',near)]:
            dry=cf>=threshold
            result[prefix+'_peak'+tag]=longest(dry)-base
            result[prefix+'_sustained'+tag]=sustained(dry)-prolonged
            result[prefix+'_hours'+tag]=dry.sum(0)-actual.sum(0)
            assert (result[prefix+'_hours'+tag]<=match.sum((0,1))).all()
    return pd.DataFrame(result)

if __name__=='__main__':
    import sys
    d=pd.read_csv('shared/local.csv.gz')
    assert np.allclose(d[['x','y']],pd.read_csv('sites.csv'))
    select(d)
    for year in sys.argv[1:]:
        if year=='2020':
            a=np.load('july.npz')
            V,C,S=[a[k] for k in ('vpd','cf','sub')]
        else:
            files=[fields(f'{year}_08_{k}.npz',d) for k in range(8)]
            assert np.array_equal(np.concatenate([f[0] for f in files]),np.datetime64(year+'-08-01T00','h')+np.arange(744))
            C,V,S=np.concatenate([f[1] for f in files]).transpose(2,0,1)
        out=metrics(V,C,S)
        if year=='2020':
            assert np.allclose(out.delta,d.delta_main) and np.allclose(out.peak05,d.dry_peak)
        out.to_csv('dryspell/local_'+year+'.csv.gz',index=False)
        print(year,out.mean().round(4).to_dict(),flush=True)
