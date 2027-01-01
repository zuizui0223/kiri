"""Read locked candidate from disk and test both bands on identical independent dates."""
from pathlib import Path
import numpy as np,pandas as pd,rasterio as rio
out=Path('eval47');out.mkdir(exist_ok=True)
old=pd.read_csv('test37/predictions.csv').query("model=='v12'")
windows=pd.read_csv('candidate/windows.csv').set_index('site')
rng=np.random.default_rng(47)
rows=[];support=[];boots={};log=[];cellrows=[]
with rio.open(next(Path('candidate').glob('*.tif'))) as src:
    for cam,site in [(58,'Aso'),(59,'Kirishima'),(101,'Kuju'),(60,'Yakushima')]:
        root=Path('frames')/('kyuframes47-'+str(cam))
        d=pd.read_csv(root/'fresh.csv',parse_dates=['t'])
        meta=pd.read_csv(root/'source.csv',parse_dates=['t','shift_reference'])
        assert meta.t.is_unique and meta.t.dt.day.isin([6,18]).all()
        assert not set(meta.t.dt.normalize())&set(meta.shift_reference.dt.normalize())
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
        for yr,q in old[(old.site==site)&(old.period.str.isnumeric())].groupby('period'):
            if int(yr)<=dict(Aso=2023,Kirishima=2023,Yakushima=2024,Kuju=2015)[site]:continue
            y=q.set_index('cell').obs.reindex(ids).values
            assert np.isfinite(y).all()
            k=abs(y[i]-y[j])>1e-10
            for name,v in [('v12',V[1]),('candidate',V[0])]:
                rows.append(['replay',site,int(yr),name,k.sum(),sum(k&(abs(h[i]-h[j])<=10)),100*y.mean(),100*v.mean(),*score(y[None],v)[0]])
        for year in ([2017,2018] if cam==101 else [2024,2025]):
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
pd.concat(log).to_csv(out/'images.csv',index=False)
save(support,'site year mode cells images days n9 n12 n15 eligible','coverage')
save(cellrows,'site year cell elevation obs v12 candidate','cells')
r=save(rows,'mode site year model pairs strict_pairs obs pred mae bias rank_pct strict_pct','scores')
metrics=['mae','bias','rank_pct','strict_pct']
a=r.groupby(['mode','site','model'])[metrics].mean()
a.to_csv(out/'mountains.csv')
summary=a.groupby(['mode','model']).mean()
summary.to_csv(out/'summary.csv')
print('DATA eligible',[(k,len(x)) for k,x in boots.items()])
print(summary)
if len(boots)==4 and all(len(x)==2 for x in boots.values()):
    q={site:np.mean(x,axis=0) for site,x in boots.items()}
    q['overall']=np.mean(list(q.values()),axis=0)
    rec=[]
    for site,v in q.items():
        for k,col in enumerate(metrics):
            rec.append([site,col,*np.nanquantile(v[:,k],[.025,.975]),np.isfinite(v[:,k]).sum()])
    save(rec,'site metric lo hi valid','day_intervals')
    m=a.loc['primary'].xs('candidate',level='model')-a.loc['primary'].xs('v12',level='model')
    pd.DataFrame({s:m.drop(s).mean() for s in m.index}).T.to_csv(out/'leave_out.csv')

# Small fixed-scale location panels for visual checking.
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
fig,ax=plt.subplots(2,4,figsize=(12,6.9),layout='constrained')
with rio.open(next(Path('candidate').glob('*.tif'))) as src:
    for j,(site,w) in enumerate(windows.iterrows()):
        c,b,_,z=src.read(window=rio.windows.Window(int(w.col),int(w.row),201,201))
        mask=c<0
        for i,value in enumerate([100*c,100*(c-b)]):
            u=ax[i,j]
            u.set_facecolor('#edf1f5')
            kw=dict(cmap='viridis',vmin=0,vmax=35) if i==0 else dict(cmap='RdBu_r',norm=TwoSlopeNorm(0,-10,10))
            im=u.imshow(np.ma.array(value,mask=mask),extent=[0,20.1,0,20.1],**kw)
            u.set_xticks([]);u.set_yticks([])
            for spine in u.spines.values():spine.set_visible(False)
            if i==0:u.set_title(site,weight='bold')
            if j==3:fig.colorbar(im,ax=ax[i,:],shrink=.8,extend='max' if i==0 else 'both')
            if j==0:u.set_ylabel('Fog frequency (%)' if i==0 else 'Change vs V1.2 (pp)')
fig.suptitle('RealFog Kyushu V1.3 candidate   |   May–October, daytime   |   20.1 km per panel',fontsize=15)
fig.savefig(out/'overview.png',dpi=150)
