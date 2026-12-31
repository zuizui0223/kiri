"""Validate the stored GeoTIFF on common support. No outcome-dependent masking."""
import pandas as pd,numpy as np,rasterio as rio
from pathlib import Path
out=Path('test37')
out.mkdir(exist_ok=True)
from pyproj import Transformer
inv=Transformer.from_crs(32652,4326,always_xy=True)
ref=pd.read_csv('ref36/predictions.csv').query("model=='M0_v12'")
cross=[]
names=['Aso','Kirishima','Yakushima','Kuju']
with rio.open('map37/kyushu37.tif') as ds:
    data=ds.read()
    T=ds.transform
    profile=ds.profile.copy()
    descriptions=ds.descriptions
    r,c=np.where(data[0]!=ds.nodata)
    f=data[0,r,c]
    print('DATA before bound',f.min(),f.max(),np.count_nonzero((f<0)|(f>1)))
    assert f.min()>=-1e-10 and f.max()<=1+1e-10
    data[0,r,c]=np.clip(f,0,1)
    with rio.open(out/'kyushu37.tif','w',**profile) as final:
        final.write(data)
        final.descriptions=descriptions
    with rio.open(out/'kyushu37.tif') as saved:
        assert np.array_equal(data[0],saved.read(1))
    a,b,raw,z,reg,distance=data[:,r,c].astype(float)
    assert (z>=600).all() and np.isfinite(a).all() and a.min()>=0 and a.max()<=1
    table=pd.DataFrame(dict(region=reg.astype(int),level=z//50*50,base=b,new=a))
    for keys in [['region'],['region','level']]:
        drift=table.groupby(keys)[['base','new']].mean()
        print('DATA stored drift',keys,(drift.base-drift.new).abs().max())
        assert (drift.base-drift.new).abs().max()<1e-7
    assert len(a)==pd.read_csv('map37/domain.csv').pixels.iloc[0]
    print('DATA domain',len(a))
A=pd.read_pickle('r14/ten.pkl')
A=A[A.cam.isin([58,59,60,101])&A.t.dt.month.between(5,10)]
ratio=A[A.hid==1][['d','seen']].drop_duplicates().sort_values('d')
scores=[];coverage=[];pred=[]
for k,site in enumerate(names,1):
    p=np.load('crop32/scan.npz' if k==4 else 'crop35/'+site+'.npz')
    with rio.open('gr/'+site+'.tif') as g:
        top,left=round((T.f-g.transform.f)/100),round((g.transform.c-T.c)/100)
    u=p['u']
    maps=data[:,top+u//201,left+u%201].astype(float)
    take=(maps[0]!=-9999)&(maps[4]==k)
    cells=u[take]
    h=p['h'].ravel()[cells]
    with rio.open(next(Path('v12').rglob('*_fog_by_hour_may-oct.tif'))) as src:
        lon,lat=inv.transform(*rio.transform.xy(T,top+cells//201,left+cells%201))
        direct=np.array([x.mean()*.0001 for x in src.sample(zip(lon,lat),indexes=[4,5,6])])
    err=max(abs(direct-maps[1,take]))
    assert err<1e-7
    prev=ref[ref.site==site].set_index('cell').pred.reindex(cells).to_numpy()
    cross.append([site,len(cells),err,np.isfinite(prev).sum(),sum(abs(direct-prev)>1e-7)])
    band=h//50
    dates=pd.DatetimeIndex(p['t']).floor('h')
    assert dates.is_unique
    rho=p['rho'][:,:len(u)][:,take]
    amp=p['ratio'][:,:len(u)][:,take]
    ok=np.isfinite(rho+amp).all(1)
    y=(-1.51-9.98*rho-1.99*np.log(np.clip(amp,.02,3))>0)*np.interp(p['dist'][take]/1000,ratio.d,ratio.seen)
    counts=pd.Series(dates.normalize()[ok]).value_counts()
    complete=dates.normalize().isin(counts[counts==3].index)
    assert np.all(np.isin(dates.hour,[9,12,15]))
    periods={'new_days':(dates.year==2026)&~complete,'stage36':(dates.year==2026)&complete}
    periods.update({str(year):dates.year==year for year in dates.year.unique() if year<2026})
    assert not (periods['new_days']&periods['stage36']).any()
    for period,mask in periods.items():
        slots=[mask&ok&(dates.hour==hr) for hr in [9,12,15]]
        n=[j.sum() for j in slots]
        if not sum(n):continue
        coverage.append([site,period,len(u),len(cells),sum(n),len(dates[mask&ok].normalize().unique()),*n])
        if min(n)==0:continue
        obs=np.mean([y[j].mean(0) for j in slots],0)
        i,j=np.triu_indices(len(cells),1)
        same=band[i]==band[j]
        truth=obs[i]-obs[j]
        for model,v in zip(['map37','v12','raw'],maps[:3,take]):
            for ix,cell in enumerate(cells):
                pred.append([site,period,model,cell,h[ix],maps[3,take][ix],obs[ix],v[ix]])
            d=v[i]-v[j]
            hits=np.where(abs(d)<1e-8,.5,(d*truth>0).astype(float))
            for scope,q in [('all',same),('strict',same&(abs(h[i]-h[j])<=10))]:
                keep=q&(abs(truth)>1e-10)
                ids=np.arange(len(cells)) if scope=='all' else np.union1d(i[keep],j[keep])
                scores.append([site,period,scope,model,len(ids),keep.sum(),100*abs(v[ids]-obs[ids]).mean(),100*hits[keep].mean(),100*abs(d[keep]-truth[keep]).mean(),100*(v[ids]-obs[ids]).mean()])
def save(a,columns,name):
    t=pd.DataFrame(a,columns=columns.split())
    t.to_csv(out/(name+'.csv'),index=False)
    return t
save(cross,'site cells max_direct_error stage36_overlap stage36_changed','crosscheck')
save(pred,'site period model cell height dsm obs pred','predictions')
save(coverage,'site period candidate used frames days n9 n12 n15','coverage')
s=save(scores,'site period scope model cells pairs mae_pp rank_pct gap_pp bias_pp','scores')
s['test']=np.where(s.period.str.isnumeric(),np.where(s.site=='Kuju','kuju','earlier'),s.period)
m=s.groupby(['test','site','scope','model'])[['mae_pp','rank_pct','gap_pp','bias_pp']].mean().reset_index()
m.to_csv(out/'sites.csv',index=False)
v=m.groupby(['test','scope','model'])[['mae_pp','rank_pct','gap_pp']].mean()
v.to_csv(out/'summary.csv')
print('RESULT',v.xs('all',level='scope').round(4).to_string())

# Geographic overview and four fixed 20.1 km windows on the same colour scale.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
fig=plt.figure(figsize=(13,8.8),facecolor='white')
gs=fig.add_gridspec(2,4,left=.04,right=.97,top=.87,bottom=.16,width_ratios=[1,1,1,1],wspace=.14,hspace=.23)
overview=fig.add_subplot(gs[:,:2])
palette=plt.get_cmap('viridis')
norm=Normalize(0,.65)
overview.set_facecolor('#eef1f2')
overview.scatter(c,-r,c=a,s=.1,linewidths=0,cmap=palette,norm=norm,rasterized=True)
overview.set_aspect('equal')
overview.set_xticks([]);overview.set_yticks([])
for k,site in enumerate(names,1):
    with rio.open('gr/'+site+'.tif') as g:
        top,left=round((T.f-g.transform.f)/100),round((g.transform.c-T.c)/100)
    ax=fig.add_subplot(gs[(k-1)//2,2+(k-1)%2])
    ax.set_facecolor('#eef1f2')
    q=data[0,top:top+201,left:left+201]
    im=ax.imshow(np.ma.masked_equal(q,-9999),cmap=palette,norm=norm,interpolation='nearest')
    ax.set_xticks([]);ax.set_yticks([])
    ax.set_title(str(k)+'   '+site,loc='left',fontweight='bold')
    overview.add_patch(Rectangle((left,-top-201),201,201,fill=False,edgecolor='#243b55',lw=1.2))
    overview.text(left+222,-top-100,str(k),color='#182c45',fontsize=12,weight='bold')
fig.text(.05,.945,'Kyushu   /   Mountain fog frequency at 100 m',fontsize=21,weight='bold',color='#182c45')
fig.text(.05,.904,'Experimental   •   May–October 2026 weather   •   09, 12 and 15 JST   •   V1.2 elevation-band means   •   North up',fontsize=12)
bar=fig.colorbar(im,cax=fig.add_axes([.26,.095,.48,.023]),orientation='horizontal',extend='max',ticks=np.arange(0,.61,.1))
bar.ax.set_xticklabels([str(10*j)+'%' for j in range(7)])
fig.text(.5,.025,'Grey = outside model support. Insets span 20.1 km. Cells below 600 m are excluded.',ha='center',fontsize=10)
fig.savefig(out/'overview.png',dpi=155)
