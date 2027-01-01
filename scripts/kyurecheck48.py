"""Read locked candidate from disk and test both bands on identical independent dates."""
from pathlib import Path
import numpy as np,pandas as pd,rasterio as rio
import sys
group=sys.argv[1]
out=Path('extra48')/group
out.mkdir(parents=True,exist_ok=True)
old=pd.read_csv('test37/predictions.csv').query("model=='v12'")
windows=pd.read_csv('candidate/windows.csv').set_index('site')
rng=np.random.default_rng(47)
registrations=[];rows=[];support=[];boots={};log=[];cellrows=[]
with rio.open(next(Path('candidate').glob('*.tif'))) as src:
    for cam,site in [(58,'Aso'),(59,'Kirishima'),(101,'Kuju'),(60,'Yakushima')]:
        folders=sorted(Path('frames').glob('kyuframes48'+group+'-'+('*' if cam==101 and group=='d' else str(cam))))
        if group=='pool' and cam in [58,59]:
            folders=[Path('frames')/('kyuframes48'+suffix+'-'+str(cam)) for suffix in ['','e']]
        if not folders:continue
        if group=='d' and cam!=101:continue
        def read(name,**kwargs):
            return pd.concat([pd.read_csv(r/name,**kwargs) for r in folders],ignore_index=True)
        d=read('fresh.csv',parse_dates=['t'])
        meta=read('source.csv',parse_dates=['t'])
        reg=read('registration.csv')
        if group=='pool':reg=reg.query('year==2022').groupby('year',as_index=False).sum()
        reg['site']=site
        registrations.append(reg)
        if not len(meta):continue
        assert meta.t.is_unique and meta.t.dt.day.isin(dict(pool=[2,5,9,12,15,19,22,25,29],b=[2,12,22],c=[2,7,12,17,22,27],d=[2,12,22],e=[5,9,15,19,25,29])[group]).all()
        if group=='e':
            primary=pd.read_csv('eval48/images.csv',parse_dates=['t'])
            assert not set(meta.sha256)&set(primary.sha256)
            assert not set(meta.t.dt.normalize())&set(primary.t.dt.normalize())
        assert not set(meta.t.dt.year)&set(map(int,old.loc[old.site==site,'period'].astype(str).loc[lambda a:a.str.isnumeric()]))
        meta['site']=site
        meta['duplicate']=meta.duplicated('sha256')
        log.append(meta)
        ref=old[old.site==site].drop_duplicates('cell').set_index('cell')
        ids=ref.index.to_numpy()
        w=windows.loc[site]
        V=src.read(window=rio.windows.Window(int(w.col),int(w.row),201,201))[:,ids//201,ids%201].astype(float)
        assert (V[2]==w.id).all() and np.allclose(V[1],ref.pred) and np.allclose(V[3],ref.dsm)
        h=ref.height.values
        i,j=np.triu_indices(len(ids),1)
        same=h[i]//50==h[j]//50
        i,j=i[same],j[same]
        def score(Y,v):
            target=Y[:,i]-Y[:,j]
            delta=v[i]-v[j]
            hit=np.where(abs(delta)<1e-8,.5,(target*delta>0).astype(float))
            valid=abs(target)>1e-10
            exact=valid&(abs(h[i]-h[j])<=10)
            avg=lambda q:(q*hit).sum(1)/np.where(q.sum(1)>0,q.sum(1),np.nan)
            return 100*np.stack([abs(Y-v).mean(1),(v-Y).mean(1),avg(valid),avg(exact)],1)
        x=d[d.t.isin(meta.loc[~meta.duplicate,'t'])].pivot(index='t',columns='cell',values='obs').reindex(columns=ids)
        assert x.notna().all().all()
        for year in reg.year.unique():
            a=x[x.index.year==year]
            for mode in ['primary','complete']:
                b=a
                if mode=='complete':
                    counts=pd.Series(a.index.normalize()).value_counts()
                    b=a[a.index.normalize().isin(counts[counts==3].index)]
                day,index=np.unique(b.index.normalize(),return_inverse=True)
                hours=[b.index.hour==hr for hr in [9,12,15]]
                n=[k.sum() for k in hours]
                support.append([site,year,mode,len(ids),len(b),len(day),*n,min(n)>=4])
                if min(n)<4:continue
                y=np.mean([b.values[k].mean(0) for k in hours],axis=0)
                if mode=='primary':
                    cellrows.extend([[site,year,cell,z,obs,v12,v13] for cell,z,obs,v12,v13 in zip(ids,h,y,V[1],V[0])])
                keep=abs(y[i]-y[j])>1e-10
                for name,v in [('v12',V[1]),('candidate',V[0])]:
                    rows.append([mode,site,year,name,keep.sum(),sum(keep&(abs(h[i]-h[j])<=10)),100*y.mean(),100*v.mean(),*score(y[None],v)[0]])
                if mode=='primary':
                    weights=rng.multinomial(len(day),np.ones(len(day))/len(day),size=3000)[:,index]
                    def draw(k):
                        w=weights[:,k]
                        return (w@b.values[k])/np.where(w.sum(1)>0,w.sum(1),np.nan)[:,None]
                    Y=sum(draw(k) for k in hours)/3
                    boots.setdefault(site,[]).append(score(Y,V[0])-score(Y,V[1]))
def save(rows,cols,name):
    t=pd.DataFrame(rows,columns=cols.split())
    t.to_csv(out/(name+'.csv'),index=False)
    return t
pd.concat(registrations).to_csv(out/'registration.csv',index=False)
if not log:sys.exit(0)
pd.concat(log).to_csv(out/'images.csv',index=False)
save(support,'site year mode cells images days n9 n12 n15 eligible','coverage')
save(cellrows,'site year cell elevation obs v12 candidate','cells')
r=save(rows,'mode site year model pairs strict_pairs obs pred mae bias rank_pct strict_pct','scores')
if r.empty:sys.exit(0)
metrics=['mae','bias','rank_pct','strict_pct']
a=r.groupby(['mode','site','model'])[metrics].mean()
a.to_csv(out/'mountains.csv')
summary=a.groupby(['mode','model']).mean()
summary.to_csv(out/'summary.csv')
print('DATA eligible',[(k,len(x)) for k,x in boots.items()])
print(summary)
if boots:
    q={site:np.mean(x,axis=0) for site,x in boots.items()}
    q['available']=np.mean(list(q.values()),axis=0)
    rec=[]
    for site,v in q.items():
        for k,col in enumerate(metrics):
            rec.append([site,col,*np.nanquantile(v[:,k],[.025,.975]),np.isfinite(v[:,k]).sum()])
    save(rec,'site metric lo hi valid','day_intervals')
    m=a.loc['primary'].xs('candidate',level='model')-a.loc['primary'].xs('v12',level='model')
    pd.DataFrame({s:m.drop(s).mean() for s in m.index}).T.to_csv(out/'leave_out.csv')

