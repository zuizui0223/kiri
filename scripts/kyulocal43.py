"""Local frequency redistribution on the published V1.2 support."""
import numpy as np, pandas as pd, rasterio as rio
from pathlib import Path
from rasterio.windows import Window
out=Path('local43')
out.mkdir(exist_ok=True)
d=pd.read_csv('test37/predictions.csv').query("model=='v12'").copy()
d.period=d.period.astype(str)
audit=[];scores=[];choices=[]
for site,q in d.groupby('site'):
    with rio.open('map42/'+site+'.tif') as ds,rio.open('test37/kyushu37.tif') as src:
        T=ds.transform
        x=ds.read().astype(float)
        assert ds.crs==src.crs and ds.descriptions[1:4]==('formation','wind','humidity')
        col,row=(~src.transform)*(T.c,T.f)
        assert np.allclose([col,row],np.round([col,row]))
        base,z=src.read([2,4],window=Window(round(col),round(row),201,201)).astype(float)
        profile=ds.profile.copy()
    ok=x[-1]>=600
    assert np.array_equal(z[ok],x[-1,ok])
    maps={'v12':np.where(ok,base,-9999)}
    bands=np.unique(z[ok]//50)
    for name,a in zip(['formation','wind','humidity'],x[1:4]):
        y=maps['v12'].copy()
        for lev in bands:
            t=ok&(z//50==lev)
            # Equal scores receive their group's mean instead of an arbitrary spatial order.
            _,ix,n=np.unique(a[t],return_inverse=True,return_counts=True)
            avg=np.add.reduceat(np.sort(base[t]),np.r_[0,np.cumsum(n)[:-1]])/n
            y[t]=avg[ix]
        maps[name+'50']=(maps['v12']+y)/2
        maps[name+'100']=y
    profile.update(count=len(maps),dtype='float32',nodata=-9999)
    with rio.open(out/(site+'.tif'),'w',**profile) as dst:
        for j,(key,v) in enumerate(maps.items(),1):
            dst.write(v.astype('f'),j)
            dst.set_band_description(j,key)
    with rio.open(out/(site+'.tif')) as ds:
        A=ds.read().astype(float)
        assert A[:,ok].min()>=0 and A[:,ok].max()<=1
        for lev in bands:
            v=A[:,ok&(z//50==lev)]
            drift=abs(v.mean(1)-v[0].mean()).max()
            audit.append([site,lev*50,v.shape[1],v[0].mean(),drift])
            assert drift<1e-7
    for year,g in q.groupby('period'):
        k=g.cell.to_numpy(int)
        V=A[:,k//201,k%201]
        assert np.allclose(V[0],g.pred,atol=1e-8)
        h=g.height.to_numpy()
        b=g.dsm.to_numpy()//50
        y=g.obs.to_numpy()
        i,j=np.triu_indices(len(y),1)
        target=y[i]-y[j]
        same=(h[i]//50==h[j]//50)&(abs(target)>1e-10)
        strict=same&(abs(h[i]-h[j])<=10)
        dem=(b[i]==b[j])&(abs(target)>1e-10)
        for key,v in zip(maps,V):
            delta=v[i]-v[j]
            hit=np.where(abs(delta)<1e-8,.5,delta*target>0)
            scores.append([site,year,key,len(y),same.sum(),100*abs(v-y).mean(),100*(v-y).mean(),100*hit[same].mean(),100*hit[strict].mean(),100*hit[dem].mean()])
r=pd.DataFrame(scores,columns='site year model n pairs mae bias rank_pct strict_pct dem_pct'.split())
pd.DataFrame(audit,columns='site elevation n mean drift'.split()).to_csv(out/'bands.csv',index=False)
r.to_csv(out/'scores.csv',index=False)
metrics=['mae','bias','rank_pct','strict_pct','dem_pct']
hist=r[r.year.str.isnumeric()]
assert len(hist)==12*7
# First year only: require lower MAE and higher rank. No later retuning.
def choose(t):
    a=t.groupby('model')[metrics].mean()
    b=a.loc['v12']
    legal=a[(a.mae<b.mae)&(a.rank_pct>b.rank_pct)]
    return 'v12' if legal.empty else legal.sort_values(['mae','rank_pct'],ascending=[True,False]).index[0]
tests=[]
for site,g in r.groupby('site'):
    years=sorted(g.loc[g.year.str.isnumeric(),'year'].unique())
    chosen=choose(g[g.year==years[0]])
    choices.append([site,years[0],chosen])
    for tag,subset in [('all_years',g[g.year.isin(years)]),('forward',g[g.year.isin(years[1:])]),('complete2026',g[g.year=='stage36']),('partial2026',g[g.year=='new_days'])]:
        if subset.empty:continue
        table=subset.groupby('model')[metrics].mean()
        if tag!='all_years':table.loc['first_year_choice']=table.loc[chosen]
        for name,row in table.iterrows():tests.append([tag,site,name,*row])
t=pd.DataFrame(tests,columns=['test','site','model']+metrics)
t.to_csv(out/'mountains.csv',index=False)
m=t.groupby(['test','model'])[metrics].mean()
m.to_csv(out/'summary.csv')
pd.DataFrame(choices,columns=['site','training_year','model']).to_csv(out/'choices.csv',index=False)
print('DATA choices',choices)
print(m.to_string())
