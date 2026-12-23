"""Japan mountain presence-background comparison; output aggregates only."""
import requests,os,sys,time,zipfile,tempfile,shutil,json,math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd,numpy as np
import rasterio as rio
from pyproj import Transformer
from scipy.ndimage import maximum_filter,minimum_filter
from scipy.spatial import cKDTree
from scripts import japan_forest as jf
from scripts import s2_cloud as sc
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from scipy.special import expit

out=Path('eco')
out.mkdir(exist_ok=True)
def api(path,**params):
    return jf.get('https://api.gbif.org/v1/'+path,params=params).json()

def occurrences():
    trees=pd.read_csv('data/points.csv')
    trees=trees[['key','species','lat','lon','unc']].rename(columns={'species':'taxon'})
    sources=[('fern',2372,60),('lichen',2605982,10),('lichen',2605788,10),('lichen',2606529,10),
        ('bryo',4663,10),('bryo',6118,10),('fern_bg',2651126,45),('lichen_bg',8305,20)]
    for t,name in [('tree_bg','Fagus crenata'),('tree_bg','Clethra barbinervis'),('tree_bg','Quercus crispula'),
                   ('bryo','Bryophyta'),('bryo','Marchantiophyta'),('bryo','Anthocerotophyta')]:
        m=api('species/match',name=name,kingdom='Plantae')
        print(name,m.get('matchType'),m.get('rank'),m.get('scientificName'),flush=True)
        if m.get('matchType')=='EXACT' and m.get('rank')==('PHYLUM' if t=='bryo' else 'SPECIES'):
            sources.append((t,m.get('acceptedUsageKey') or m['usageKey'],50 if t=='bryo' else 15))
    audit=[]
    rows=[]
    def page(task):
        taxon,key,year,off=task
        for i in range(2):
            try:
                r=requests.get('https://api.gbif.org/v1/occurrence/search',params=dict(taxonKey=key,country='JP',year=year,hasCoordinate='true',hasGeospatialIssue='false',occurrenceStatus='PRESENT',limit=300,offset=off),timeout=(5,12))
                r.raise_for_status()
                return r.json()
            except Exception: time.sleep(i+1)
        return None
    def consume(task,d):
        taxon,key,year,off=task
        start=len(rows)
        for a in d['results'] if d else []:
            if a.get('basisOfRecord') not in ('PRESERVED_SPECIMEN','HUMAN_OBSERVATION','OBSERVATION'):continue
            if (a.get('establishmentMeans') or '').upper() in ('MANAGED','INTRODUCED','INVASIVE','NATURALISED','CULTIVATED'):continue
            if taxon=='lichen_bg' and a.get('genus') in ['Usnea','Alectoria','Bryoria']:continue
            rows.append([a['key'],taxon,a['decimalLatitude'],a['decimalLongitude'],a.get('coordinateUncertaintyInMeters'),key])
        audit.append([taxon,key,year,off,d['count'] if d else -1,len(rows)-start,int(d is not None)])
    # Stratify large groups by year. Avoid deep pagination for control taxa and broad phyla.
    tasks=[]
    for taxon,key,cap in sources:
        if taxon in ['fern_bg','fern'] or (taxon=='bryo' and key not in [4663,6118]):
            years=[str(y) for y in range(1970,2026)]
        else:years=['1970,2025']
        for year in years:tasks.append((taxon,key,year,0))
    with ThreadPoolExecutor(4) as pool:
        rest=[]
        for task,d in zip(tasks,pool.map(page,tasks)):
            consume(task,d)
            if not d:continue
            taxon,key,year,_=task
            cap=1 if taxon=='fern_bg' or (taxon=='bryo' and year!='1970,2025') else 15 if taxon=='tree_bg' else 40
            rest.extend((taxon,key,year,off) for off in range(300,min(cap*300,d['count']),300))
        print('Year queries',len(tasks),'follow-up',len(rest),flush=True)
        for task,d in zip(rest,pool.map(page,rest)):consume(task,d)
        retry=[tuple(a[:4]) for a in audit if not a[-1]]
        for task,d in zip(retry,pool.map(page,retry)):consume(task,d)
    aa=pd.DataFrame(audit,columns=['taxon','key','period','offset','available','retained','ok']).drop_duplicates(['taxon','key','period','offset'],keep='last')
    aa.to_csv(out/'sources.csv',index=False)
    print(aa.groupby('taxon').agg({'ok':['sum','size'],'retained':'sum'}))
    p=pd.concat([trees,pd.DataFrame(rows,columns=['key','taxon','lat','lon','unc','source'])],ignore_index=True).drop_duplicates('key')
    p=p[(p.unc.isna()|(p.unc<=1000))&p.lon.between(122,147)&p.lat.between(23,47)].copy()
    p=p.sort_values('unc').drop_duplicates(['taxon','lon','lat']).reset_index(drop=True)
    print(p.taxon.value_counts(),flush=True)
    return p

def cog(item):
    name,url=item
    with tempfile.TemporaryDirectory() as tmp:
        fn=Path(tmp)/'s.zip'
        for attempt in range(4):
            try:
                with jf.get(url,headers=jf.AUTH,stream=True) as res,fn.open('wb') as fp:
                    shutil.copyfileobj(res.raw,fp)
                with zipfile.ZipFile(fn) as zf: f=zf.extract(name+'_s2cloud_20m.tif',tmp)
                break
            except Exception:
                if attempt==3:raise
                time.sleep(5)
        with rio.open(f) as src:
            t=src.transform
            u=Transformer.from_crs(4326,src.crs,always_xy=True)
            X,Y=u.transform(P.lon.values,P.lat.values)
            c,r=(~t)*(X,Y)
            edge=np.minimum.reduce([c,r,src.width-c,src.height-r])
            ix=np.flatnonzero(edge>=26)
            if not len(ix):return None
            x,y=X[ix],Y[ix]
            a=src.read(1)
            n=src.read(src.count)
            a=np.where((a<65535)&(n>=100)&(n<65535),a/np.float32(10000),np.nan)
            val=dict(idx=ix,edge=edge[ix],k20=a[r[ix].astype(int),c[ix].astype(int)])
            val['snow']=src.read(src.descriptions.index('snow_annual')+1)[r[ix].astype(int),c[ix].astype(int)]/10000
            for m in [100,250,500]:
                c0=(np.floor(x/m)*m-t.c)/20
                r0=(t.f-(np.floor(y/m)+1)*m)/20
                l=int(np.ceil(m/20))
                def weight(v):
                    j=np.floor(v).astype(int)[:,None]+np.arange(l)
                    return j,np.clip(np.minimum(j+1,v[:,None]+m/20)-np.maximum(j,v[:,None]),0,1)
                col,wx=weight(c0);row,wy=weight(r0)
                z=a[row[:,:,None],col[:,None,:]]
                w=wy[:,:,None]*wx[:,None,:]*np.isfinite(z)
                den=w.sum((1,2))
                val['k'+str(m)]=np.nansum(w*z,(1,2))/np.where(den>=.90*(m/20)**2,den,np.nan)
            return pd.DataFrame(val).dropna()

def sample(src,p):
    x,y=(~src.transform)*(p.lon.values,p.lat.values)
    x=x.astype(int);y=y.astype(int)
    z=src.read(1,masked=True).astype('f').filled(np.nan)
    return z[y,x]

def elevation(p):
    def get(group):
        (x,y),a=group
        try:
            for attempt in range(3):
                try:
                    res=requests.get(sc.glo90(int(x),int(y)),timeout=(8,30))
                    if res.status_code==404:return None
                    res.raise_for_status()
                    break
                except Exception:
                    if attempt==2:raise
            with rio.io.MemoryFile(res.content) as mem,mem.open() as src:
                z=src.read(1).astype('f')
                c,r=(~src.transform)*(a.lon.values,a.lat.values)
                i=np.clip(r.astype(int),0,z.shape[0]-1);j=np.clip(c.astype(int),0,z.shape[1]-1)
                return pd.DataFrame(dict(z=z[i,j],relief=maximum_filter(z,61)[i,j]-minimum_filter(z,61)[i,j]),index=a.index)
        except Exception as e:print('DEM missing',x,y,str(e)[:120],flush=True)
    with ThreadPoolExecutor(5) as pool:return pd.concat(pool.map(get,p.groupby([np.floor(p.lon),np.floor(p.lat)])))

def extract():
    global P
    P=pd.read_pickle("records.pkl")
    rng=np.random.default_rng(20261223)
    # Uniform-area background on equal-area grid near the national land footprint
    tr=Transformer.from_crs(4326,6933,always_xy=True)
    X,Y=tr.transform(P.lon.values,P.lat.values)
    a=np.unique(np.floor(np.c_[X,Y]/20000),axis=0)
    xy=(np.repeat(a,80,axis=0)+rng.random((len(a)*80,2)))*20000
    lon,lat=Transformer.from_crs(6933,4326,always_xy=True).transform(*xy.T)
    bg=pd.DataFrame(dict(lon=lon,lat=lat,taxon='random'))
    P=pd.concat([P,bg],ignore_index=True)
    P=P.join(elevation(P),how='inner')
    P=P[(P.z>=200)&(P.z<4000)&(P.relief>=200)].reset_index(drop=True)
    print(P.taxon.value_counts())
    P.to_pickle("mountain.pkl")

def gettiles(start,end):
    global P
    P=pd.read_pickle("mountain.pkl")
    items=[]
    for page in range(1,10):
        a=jf.get(jf.API+f'runs/{jf.RUN}/artifacts?per_page=100&page={page}',headers=jf.AUTH).json()['artifacts']
        items.extend((x['name'][7:],x['archive_download_url']) for x in a if x['name'].startswith('jp-cog-') and not x['expired'])
        if len(a)<100:break
    assert len(items)==149,len(items)
    frames=[]
    with ThreadPoolExecutor(5) as pool:
        for i,v in enumerate(pool.map(cog,sorted(items)[start:end])):
            if v is not None:frames.append(v)
            if i%10==0:print('S2',i,flush=True)
    pd.concat(frames).to_pickle(f"tiles{start}.pkl")

def combine():
    P=pd.read_pickle("mountain.pkl")
    frames=[pd.read_pickle(f"tiles{i}.pkl") for i in range(0,149,30)]
    f=pd.concat(frames).sort_values('edge').drop_duplicates('idx',keep='last').set_index('idx')
    p=P.join(f,how='inner')
    print('S2 matched',p.taxon.value_counts(),flush=True)

    p=p[(p.z>=200)&(p.z<4000)&(p.relief>=200)&(p.snow<=1)].copy()
    with zipfile.ZipFile('bio.zip') as z:
        for i in [1,6,12,19]:
            fn=next(n for n in z.namelist() if n.endswith(f'bio_{i}.tif'))
            with rio.open(z.extract(fn)) as src:p['bio'+str(i)]=sample(src,p)
    ee=[]
    for file in sorted(Path('ee').glob('MCD09*.tif')):
        with rio.open(file) as src:ee.append(sample(src,p))
    assert len(ee)==12
    p['ee']=np.mean(ee,axis=0)
    p=p.dropna(subset=BASE+MODELS)
    print('Complete',p.taxon.value_counts(),flush=True)
    return p

BASE=['bio1','bio6','bio12','bio19','z','relief']
MODELS=['ee','k500','k250','k100','k20']
TARGETS=dict(pseudocamellia='tree_bg',monadelpha='tree_bg',serrata='tree_bg',fern='fern_bg',lichen='lichen_bg',bryo='fern_bg')
# Predeclared nearest-centre mountain regions. Multiple anchors per held-out region.
regions={
 'Daisetsu':[(142.85,43.66),(143.1,43.35)],'Hidaka':[(142.68,42.72),(143.04,42.4)],
 'Akan':[(144,43.4),(145.1,44.1)],'Ishikari':[(141.2,42.9),(141.8,43.7),(142.2,44.5)],
 'Oshima':[(140.4,42.6),(140.4,41.95)],'Hakkoda':[(140.9,40.65),(140.15,40.5)],
 'Ou':[(140.85,39.85),(140.8,39.0),(140.55,38.45)],'Kitakami':[(141.52,39.55),(141.5,40.1)],
 'Dewa':[(140.05,39.12),(140.0,38.55)],'Iide_Asahi':[(139.9,38.25),(139.7,37.85)],
 'Bandai_Nasu':[(140.1,37.6),(139.95,37.13)],'Abukuma':[(140.7,37.4),(140.55,36.7)],
 'Echigo_Nikko':[(139.25,37.1),(139.38,36.8),(138.93,36.84)],
 'Sado':[(138.35,38.1)],'Kanto':[(138.72,35.9),(139.15,35.85),(138.82,36.32)],
 'Tanzawa_Izu':[(139.15,35.47),(139.0,34.85),(138.75,35.35)],'Boso':[(140.08,35.19)],
 'Japan_Alps':[(137.65,36.55),(137.68,36.0),(137.83,35.77),(138.15,35.56),(138.33,36.0),(138.25,36.77)],
 'Hakusan':[(136.77,36.16),(136.65,35.85)],'Mikawa':[(137.59,35.12),(137.3,35.48)],
 'Ibuki_Suzuka':[(136.4,35.42),(136.42,35.0)],'Kii':[(135.9,34.18),(135.68,33.87),(136.2,34.38)],
 'Tamba':[(135.65,35.25),(135.12,35.18),(135.3,34.84)],'Hyono':[(134.5,35.36),(134.58,34.98)],
 'Daisen':[(133.55,35.37),(133.65,35.0)],'Chugoku_W':[(132.98,35.06),(132.25,34.6),(131.5,34.38)],
 'Tsurugi':[(134.1,33.85),(134.15,34.15)],'Ishizuchi':[(133.12,33.77),(132.75,33.3)],
 'Hiko':[(130.93,33.47),(130.3,33.45)],'Kuju_Aso':[(131.25,33.08),(131.1,32.88)],
 'Kyushu_C':[(131.1,32.45),(131.2,32.2)],'Unzen':[(130.25,32.75),(129.8,33.0)],
 'Kirishima':[(130.87,31.92),(130.65,31.43)],'Yakushima':[(130.5,30.34)],
 'Amami':[(129.4,28.3)],'Okinawa':[(128.25,26.73)],'Yaeyama':[(123.85,24.34)]}

def assign(p):
    p=p.copy()
    # nationwide distance approximation, spherical chords
    def xyz(x,y):
        x,y=np.radians(x),np.radians(y)
        return np.c_[np.cos(x)*np.cos(y),np.sin(x)*np.cos(y),np.sin(y)]*6371
    anchors=[(k,*a) for k,v in regions.items() for a in v]
    k,x,y=zip(*anchors)
    pos=xyz(p.lon,p.lat)
    distance,j=cKDTree(xyz(x,y)).query(pos)
    p['region']=np.array(k)[j]
    p[['X','Y','Z']]=pos
    # Thin in approx 100 m bins, same before all fits
    p['site']=(np.floor(p.lat*1111).astype('int64')*1000000+np.floor(p.lon*900).astype('int64'))
    p=p[distance<=70].sort_values('unc').drop_duplicates(['taxon','site'])
    return p

def pair(p,taxon,bg,precision):
    a=p[p.taxon==taxon]
    if precision:a=a[a.unc.between(1,precision)]
    b=p[(p.taxon==bg)&~p.site.isin(a.site)]
    if precision and bg!='random':b=b[b.unc.between(1,precision)]
    d=pd.concat([a.assign(label=1),b.assign(label=0)],ignore_index=True)
    if not len(a) or not len(b):return []
    features=d[BASE+MODELS].to_numpy()
    y=d.label.values
    pos=d[['X','Y','Z']].values
    results=[]
    for region,h in d.groupby('region'):
        n=int(h.label.sum()); m=len(h)-n
        if n<3 or m<5:continue
        test=h.index.values
        train=(d.region.values!=region)&(cKDTree(pos[test]).query(pos)[0]>=30)
        counts=np.bincount(y[train],minlength=2)
        if counts.min()<15:continue
        same=pd.crosstab(d.region[train],y[train])
        eligible=same.index[(same>0).all(axis=1)]
        train&=d.region.isin(eligible).values
        if y[train].sum()<15 or len(eligible)<2:continue
        # Equal weight to classes inside each training region
        sub=d[train]
        w=(1/sub.groupby(['region','label']).label.transform('size')).to_numpy()
        w=w*len(w)/w.sum()
        base=StandardScaler().fit(features[train],sample_weight=w)
        F=np.clip(base.transform(features),-5,5)
        y0=y[train]
        for i,model in enumerate(['base']+MODELS):
            ids=list(range(len(BASE)))+([len(BASE)+i-1] if i else [])
            x=F[:,ids]
            x=np.c_[x,x*x]
            reg=LogisticRegression(C=.1,max_iter=500,tol=1e-7).fit(x[train],y0,sample_weight=w)
            score=reg.decision_function(x[test])
            loss=np.logaddexp(0,(1-2*y[test])*score)
            loss=.5*(loss[y[test]==1].mean()+loss[y[test]==0].mean())
            results.append([taxon,bg,precision,region,model,n,m,int(y0.sum()),int(len(y0)-y0.sum()),roc_auc_score(y[test],score),loss])
    return results

def summarize(r):
    rng=np.random.default_rng(20261223)
    rows=[]
    for (t,b,prec),d in r.groupby(['taxon','background','precision']):
        scores=d.pivot(index='region',columns='model',values='auc')
        losses=d.pivot(index='region',columns='model',values='loss')
        assert not scores.isna().any().any() and len(scores.columns)==6
        n=len(scores)
        w=rng.multinomial(n,np.ones(n)/n,size=5000)/n
        for model in scores.columns:
            a=scores[model]-scores.base
            u=scores[model]-scores.ee
            ci=lambda v:np.quantile(w@v,[.025,.975]) if n>=4 else [np.nan,np.nan]
            rows.append([t,b,prec,model,n,d[d.model==model].cases.sum(),d[d.model==model].controls.sum(),
                scores[model].mean(),a.mean(),*ci(a),u.mean(),*ci(u),int((a>0).sum()),losses[model].mean(),100*(1-losses[model].mean()/losses.base.mean())])
    return pd.DataFrame(rows,columns='taxon background precision model regions cases controls auc delta lo hi vsEE vsEElo vsEEhi wins loss loss_gain_pct'.split())

def main():
    p=assign(combine())
    p['known']=p.unc.between(1,1000)
    p['fine']=p.unc.between(1,100)
    p['precise']=p.unc.between(1,20)
    q=p.groupby('taxon').agg(records=('site','size'),km=('known','sum'),m100=('fine','sum'),m20=('precise','sum'),regions=('region','nunique'))
    q.to_csv(out/'coverage.csv')
    print(q,flush=True)
    res=[]
    for t,b in TARGETS.items():
        for bg in ['random',b]:
            for prec in [0,1000,100,20]:
                res.extend(pair(p,t,bg,prec))
    r=pd.DataFrame(res,columns='taxon background precision region model cases controls train_cases train_controls auc loss'.split())
    r.to_csv(out/'folds.csv',index=False)
    s=summarize(r)
    s.to_csv(out/'summary.csv',index=False)
    h=s[(s.precision==0)&(s.background=='random')]
    print(h.to_string(),flush=True)
    (out/'README.md').write_text(Path('docs/mountains.md').read_text()+'\n\n'+q.to_markdown()+'\n\n'+h.round(5).to_markdown(index=False)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='occ':occurrences().to_pickle('records.pkl')
    elif sys.argv[1]=='dem':extract()
    elif sys.argv[1]=='tiles':gettiles(int(sys.argv[2]),int(sys.argv[2])+30)
    else:main()
