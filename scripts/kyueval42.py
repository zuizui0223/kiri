"""Validate the stored maps without selecting dates or cells by prediction."""
import numpy as np, pandas as pd, rasterio as rio
from pathlib import Path
out=Path('eval42')
out.mkdir(exist_ok=True)
d=pd.read_csv('test37/predictions.csv')
d=d[d.period.str.isnumeric()&(d.model=='v12')].copy()
assert d.cell.groupby(d.site).nunique().sum()==293
assert d.period.astype(int).min()>2014 and d.period.astype(int).max()<2026
names=['blend','formation','wind','humidity']
scores=[];coverage=[];audit=[];pred=[]
for site,sub in d.groupby('site'):
    with rio.open('map42/'+site+'.tif') as ds:
        assert list(ds.descriptions)==names+['elevation']
        a=ds.read().astype(float)
        take=a[-1]>=600
        assert np.isfinite(a[:,take]).all() and ((a[:-1,take]>=0)&(a[:-1,take]<=1)).all()
        for lev in np.unique(a[-1,take]//50):
            x=a[:-1,(a[-1]//50)==lev]
            assert np.array_equal(np.sort(x,axis=1),np.tile(np.sort(x[0]),(4,1)))
            audit.append([site,lev*50,x.shape[1],x[0].mean(),np.ptp(x.mean(1))])
    for year,q in sub.groupby('period'):
        k=q.cell.to_numpy(int)
        assert np.array_equal(np.sort(k),np.sort(sub.cell.unique()))
        V=a[:,k//201,k%201]
        assert np.allclose(V[-1],q.dsm)
        y=q.obs.to_numpy()
        h=q.height.to_numpy()
        i,j=np.triu_indices(len(k),1)
        diff=y[i]-y[j]
        same=(h[i]//50==h[j]//50)&(abs(diff)>1e-10)
        strict=same&(abs(h[i]-h[j])<=10)
        dem=(V[-1,i]//50==V[-1,j]//50)&(abs(diff)>1e-10)
        coverage.append([site,year,len(k),same.sum(),strict.sum(),dem.sum()])
        for name,v in zip(names+['v12'],[*V[:4],q.pred.to_numpy()]):
            delta=v[i]-v[j]
            hit=np.where(abs(delta)<1e-8,.5,delta*diff>0)
            scores.append([site,year,name,100*abs(v-y).mean(),100*(v-y).mean(),100*hit[same].mean(),100*hit[strict].mean(),100*hit[dem].mean()])
            for cell,t,z,obs,value in zip(k,h,V[-1],y,v):
                pred.append([site,year,name,cell,t,z,obs,value])
def save(rows,cols,name):
    q=pd.DataFrame(rows,columns=cols.split())
    q.to_csv(out/(name+'.csv'),index=False)
    return q
save(pred,'site year model cell height dsm obs pred','predictions')
save(audit,'site level pixels mean drift','bands')
save(coverage,'site year cells pairs strict dem','coverage')
s=save(scores,'site year model mae_pp bias_pp rank_pct strict_pct dem_pct','scores')
assert len(s)==60
m=s.groupby(['site','model']).mean(numeric_only=True)
m.to_csv(out/'mountains.csv')
summary=m.groupby('model').mean()
summary.to_csv(out/'summary.csv')
print(summary.to_string())
print(m.to_string())
for model in names[1:]:
    z=s.set_index(['site','year','model'])
    delta=z.xs(model,level='model')-z.xs('blend',level='model')
    print('DATA',model,'improved MAE, rank, both',int((delta.mae_pp<0).sum()),int((delta.rank_pct>0).sum()),int(((delta.mae_pp<0)&(delta.rank_pct>0)).sum()))
