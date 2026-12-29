"""Paired evaluation. One region, one vote. Explicitly separate proxy and screened references."""
from pathlib import Path
import pandas as pd, numpy as np,rasterio as rio
from scipy.stats import spearmanr
from scipy.ndimage import uniform_filter
from rasterio.windows import Window
from j21ref import AREAS,bounds
from j21map import window,wd
import sys

def local(x,m):
    w=uniform_filter(m.astype(float),25)
    return np.where(w>.30,x-uniform_filter(np.where(m,x,0.).astype(float),25)/np.maximum(w,1e-8),np.nan)

def rho(x,y):
    return spearmanr(x,y).statistic if np.ptp(x)>0 and np.ptp(y)>0 else np.nan

def read(p,index,W):
    with rio.open(p) as r:return r.read(index,window=W,masked=True).astype(float).filled(np.nan)
def test(label,key,season,obs,mask,pred):
    for mode in ['frequency','local','centered']:
        arrays=[obs,*pred.values()]
        if mode=='local':arrays=[local(x,mask) for x in arrays]
        if mode=='centered' and mask.any():arrays=[x-x[mask].mean() for x in arrays]
        ok=mask&np.isfinite(sum(arrays))
        audit.append(dict(region=key,season=season,reference=label,mode=mode,n=int(ok.sum()),eligible=ok.sum()>=500))
        if ok.sum()<500:continue
        v,*xs=[x[ok] for x in arrays]
        for name,x in zip(pred,xs):
            results.append(dict(region=key,season=season,reference=label,mode=mode,grid=name,n=len(v),mean_obs=100*v.mean(),mean_model=100*x.mean(),mae=100*np.abs(v-x).mean(),bias=100*(x-v).mean(),rho=rho(x,v)))
out=Path('eval');out.mkdir(exist_ok=True)
audit=[];results=[];snow_audit=[]
refs=sorted(Path('ref').glob('*.npz'))
assert len(refs)==16
assert len(list(Path("height").glob("*.npz")))==16
assert not any(x.stem=='iwaki' for x in refs)
print("reference files",len(refs))
for season in sys.argv[1:]:
    cold=season=='winter'
    main='kiri_slope_cloud_500m_nov_apr_day' if cold else 'kiri_slope_cloud_500m'
    five=wd.v20(main,'day_low_nov_apr' if cold else 'warm')
    tot=wd.v20(main if cold else main+'_total_estimate','day_total_nov_apr' if cold else 'total_low_cloud_estimate')
    for file in refs:
        key=file.stem
        x,y,e,n=bounds(key)
        r,c=round((46-n)*1000),round((x-122)*1000)
        h,b=round((n-y)*1000),round((e-x)*1000)
        W=Window(c,r,b,h)
        native=lambda a:np.repeat(np.repeat(a[r//5:(r+h)//5,c//5:(c+b)//5],5,0),5,1)
        Z=read('z20/kiri_slope_cloud_500m_quality.tif',4,Window(c//5,r//5,b//5,h//5)).repeat(5,0).repeat(5,1)*20
        fine=read('maps/'+season+'.tif',2 if cold else 1,W)*.0001
        total=read('maps/'+season+'.tif',3 if cold else 2,W)*.0001
        Q=read('maps/'+season+'_quality.tif',1,W)
        pred={'native500':native(five),'bilinear500':window(five,r,c,h,b),'fine100':fine}
        support=(Q==1)&(Z>=200)&np.isfinite(sum(pred.values()))
        A=np.load(file)
        qasnow=np.load(Path('height')/file.name)[season+'_qasnow']
        original=support&(A[season+'_snow']<=.05)
        snow_audit.append(dict(season=season,region=key,support=support.sum(),original=original.sum(),qa=(support&(qasnow<=.05)).sum()))
        print(key,season,'quality',np.unique(Q,return_counts=True),'high',(Z>=200).sum(),'valid',*[np.isfinite(a).sum() for a in pred.values()],'support',support.sum(),'obs',np.isfinite(A[season+'_red']).sum(),'snow',(A[season+'_snow']<=.05).sum(),'count',(A[season+'_count']>=60).sum())
        for method in ['red','cf']:
            obs=A[season+'_'+method]
            m=support&np.isfinite(obs)&(qasnow<=.05)&(A[season+('_count' if method=='red' else '_nq')]>=60)
            test(method,key,season,obs,m,pred)
        # Additional proxies are evaluated only if independent inputs were retrieved.
        aux=Path('height')/file.name
        if aux.exists():
            B=np.load(aux)
            for method in ['low','strict']:
                obs=B[season+'_'+method]
                ok=support&np.isfinite(obs)&(qasnow<=.05)&(B[season+'_n']>=60)
                test(method,key,season,obs,ok,pred)
        # Mismatch diagnostic only: all visible cloud vs inferred low cloud including obscuration.
        tp={'native500':native(tot),'bilinear500':window(tot,r,c,h,b),'fine100':total}
        v=A[season+'_red']
        test('total_proxy',key,season,v,support&np.isfinite(v+sum(tp.values()))&(qasnow<=.05)&(A[season+'_count']>=60),tp)
print(pd.DataFrame(audit).groupby('reference').n.max() if audit else 'no regions')
pd.DataFrame(snow_audit).to_csv(out/'snow_audit.csv',index=False)
df=pd.DataFrame(results)
pd.DataFrame(audit).to_csv(out/'support.csv',index=False)
df.to_csv(out/'scores.csv',index=False)
summary=[];paired=[]
rng=np.random.default_rng(210)
for (s,ref,mode),t in df.groupby(['season','reference','mode']):
    for base in ['native500','bilinear500']:
        a=t[t.grid=='fine100'].set_index('region')
        b=t[t.grid==base].set_index('region').loc[a.index]
        z=pd.DataFrame({'dm':a.mae-b.mae,'dr':a.rho-b.rho}).dropna()
        if z.empty:continue
        joint=(z.dm<0)&(z.dr>0)
        ctx=dict(season=s,reference=ref,mode=mode,baseline=base)
        paired.append(z.assign(**ctx,joint=joint).reset_index())
        idx=rng.integers(0,len(z),size=(10000,len(z)))
        def ci(x):return np.quantile(x.to_numpy()[idx].mean(1),[.025,.975])
        ml,mh=ci(z.dm);rl,rh=ci(z.dr)
        a=a.loc[z.index];b=b.loc[z.index]
        summary.append(dict(**ctx,regions=len(z),pixels=a.n.sum(),mae500=b.mae.mean(),mae100=a.mae.mean(),delta_mae=z.dm.mean(),ml=ml,mh=mh,rho500=b.rho.mean(),rho100=a.rho.mean(),delta_rho=z.dr.mean(),rl=rl,rh=rh,wins_mae=(z.dm<0).sum(),wins_rho=(z.dr>0).sum(),wins_joint=joint.sum(),supported=len(z)>=5 and mh<0 and rl>0))
pd.concat(paired).to_csv(out/'paired.csv',index=False)
summary=pd.DataFrame(summary)
summary.to_csv(out/'summary.csv',index=False)
print(summary.round(5).to_string(index=False))
