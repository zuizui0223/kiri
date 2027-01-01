from kyu49metrics import *
out=Path('held49');out.mkdir(exist_ok=True)
rng=np.random.default_rng(49)
report=[];images=[];intervals=[]
train=pd.read_csv('eval47/cells.csv')
windows=pd.read_csv('candidate/windows.csv').set_index('site')
def statistic(Y,v,h):
    i,j=np.triu_indices(len(v),1)
    same=h[i]//50==h[j]//50
    i,j=i[same],j[same]
    dy=Y[:,i]-Y[:,j]
    dx=v[i]-v[j]
    valid=np.abs(dy)>1e-10
    hit=np.where(np.abs(dx)<1e-8,.5,dy*dx>0)
    def acc(mask):
        return np.divide((mask*hit).sum(1),mask.sum(1),out=np.full(len(Y),np.nan),where=mask.sum(1)>0)
    return 100*np.stack([np.abs(Y-v).mean(1),acc(valid),acc(valid&(abs(h[i]-h[j])<=10))],1)
for panel in ['primary','additional','limited']:
    dest=out/panel;dest.mkdir(exist_ok=True)
    rows=[];allboot=[]
    with rio.open('map49/kyushu49.tif') as ds:
        for cam,site in [(58,'Aso'),(59,'Kirishima'),(60,'Yakushima'),(101,'Kuju')]:
            periods={};seen=set();boot=[]
            if panel!='primary' and cam not in [58,59]:continue
            for year in ([2017,2018] if panel=='additional' or (panel=='limited' and cam==58) else ([2010,2011] if cam==101 else [2019,2020])):
                root=Path('frames')/f'kyuframes49-{cam}-{year}'
                if panel=='limited':
                    label='kyuaso49' if cam==58 else 'kyupartial49'
                    root=Path('frames')/f'{label}-{cam}-{year}'
                if (root/'geometry.csv').exists():
                    (out/(root.name+'.csv')).write_bytes((root/'geometry.csv').read_bytes())
                r=pd.read_csv(root/'registration.csv').iloc[0]
                d=pd.read_csv(root/'source.csv',parse_dates=['t'])
                assert year not in set(train.loc[train.site==site,'year'])
                if len(d):
                    assert (d.t.dt.year==year).all() and d.t.dt.day.isin([2,12,22]).all()
                    d=d.sort_values('t').drop_duplicates('sha256')
                    d=d[~d.sha256.isin(seen)].drop_duplicates('t')
                    d=d[~d.t.dt.floor('h').duplicated()]
                    d['site']=site
                    images.append(d)
                    seen.update(d.sha256)
                    counts=[int((d.t.dt.hour==hr).sum()) for hr in (9,12,15)]
                else:counts=[0]*3
                cells=0
                if r.registered>=4 and min(counts)>=4:
                    raw=pd.read_csv(root/'fresh.csv',parse_dates=['t'])
                    a=raw.pivot(index='t',columns='cell',values='obs').reindex(d.t)
                    assert a.notna().all().all()
                    cells=len(a.columns)
                    if cells:periods[year]=a
                report.append([panel,site,year,r.available,r.registered,r.retained,*counts,cells])
            if not periods:continue
            ref=train[train.site==site].drop_duplicates('cell').set_index('cell')
            ids=np.array(sorted(set(ref.index).intersection(*(set(a.columns) for a in periods.values()))),int)
            if len(ids)<2:continue
            h=ref.loc[ids,'elevation'].values
            w=windows.loc[site]
            v=ds.read(window=rio.windows.Window(w.col,w.row,201,201)).reshape(5,-1)[:,ids].astype(float)
            assert np.allclose(v[0],ref.loc[ids,'v12']) and np.allclose(v[1],ref.loc[ids,'candidate'])
            for year,a in periods.items():
                a=a.loc[:,ids]
                assert np.isfinite(a.values).all()
                days,inv=np.unique(a.index.normalize(),return_inverse=True)
                hours=[a.index.hour==hr for hr in (9,12,15)]
                y=np.mean([a.values[k].mean(0) for k in hours],axis=0)
                rows.extend([[site,year,i,z,t,len(a),len(days)] for i,z,t in zip(ids,h,y)])
                weights=rng.multinomial(len(days),np.full(len(days),1/len(days)),size=3000)[:,inv]
                def draw(k):
                    W=weights[:,k];den=W.sum(1)
                    return (W@a.values[k])/np.where(den>0,den,np.nan)[:,None]
                Y=sum(draw(k) for k in hours)/3
                t=statistic(Y,v[4],h)
                boot.append(np.stack([t-statistic(Y,u,h) for u in v[:2]]))
            allboot.append((site,np.mean(boot,axis=0)))
    if not rows:continue
    data=pd.DataFrame(rows,columns='site year cell elevation obs images days'.split())
    data.to_csv(dest/'cells.csv',index=False)
    evaluate(data,dest)
    for name,b in allboot+[('available',np.mean([x[1] for x in allboot],axis=0))]:
        for u,values in zip(['v12','v13'],b):
            for k,metric in enumerate(['mae','concord','strict']):
                intervals.append([panel,name,u,metric,*np.nanquantile(values[:,k],[.025,.975]),np.isfinite(values[:,k]).sum()])
pd.DataFrame(report,columns='panel site year available registered retained n9 n12 n15 cells'.split()).to_csv(out/'audit.csv',index=False)
pd.DataFrame(intervals,columns='panel site reference metric low high draws'.split()).to_csv(out/'intervals.csv',index=False)
if images:pd.concat(images).to_csv(out/'sources.csv',index=False)
