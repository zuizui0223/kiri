from pathlib import Path
import pandas as pd,numpy as np,rasterio as rio
def score(g,v):
    y=g.obs.to_numpy()
    h=g.elevation.to_numpy()
    i,j=np.triu_indices(len(y),1)
    d=y[i]-y[j]
    ok=(h[i]//50==h[j]//50)&(abs(d)>1e-10)
    strict=ok&(abs(h[i]-h[j])<=10)
    a=v[i]-v[j]
    hit=np.where(abs(a)<1e-8,.5,(a*d>0).astype(float))
    return [len(y),ok.sum(),strict.sum(),100*y.mean(),100*v.mean(),100*np.mean(abs(v-y)),100*np.mean(v-y),100*hit[ok].mean() if ok.any() else np.nan,100*hit[strict].mean() if strict.any() else np.nan]
def evaluate(data,out):
    rows=[]
    windows=pd.read_csv('candidate/windows.csv').set_index('site')
    with rio.open('map49/kyushu49.tif') as ds:
        for (site,year),g in data.groupby(['site','year']):
            w=windows.loc[site]
            v=ds.read(window=rio.windows.Window(int(w.col),int(w.row),201,201)).reshape(ds.count,-1)[:,g.cell.to_numpy(int)]
            assert np.all((v>=0)&(v<=1)) and np.isfinite(g.obs).all()
            if 'v12' in g:assert np.allclose(v[0],g.v12) and np.allclose(v[1],g.candidate)
            for model,p in zip(ds.descriptions,v):rows.append([site,year,model,*score(g,p.astype(float))])
    r=pd.DataFrame(rows,columns='site year model cells pairs strict_pairs obs pred mae bias concord strict'.split())
    r.to_csv(out/'years.csv',index=False)
    cols=['mae','bias','concord','strict']
    a=r.groupby(['site','model'])[cols].mean()
    a.to_csv(out/'mountains.csv')
    b=a.groupby('model').mean()
    b.to_csv(out/'summary.csv')
    print('DATA',b.to_string())
