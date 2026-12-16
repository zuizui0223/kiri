from pathlib import Path
import subprocess,concurrent.futures
def fetch(y):
    f=Path(f'p{y}.nc')
    if f.exists():return
    url=f'https://psl.noaa.gov/thredds/ncss/grid/Datasets/cpc_global_precip/precip.{y}.nc?var=precip&north=45&south=29&west=128&east=146&time=all&accept=netcdf'
    subprocess.run(['curl','-fsSL','--max-time','100','--retry','3',url,'-o',str(f)+'.tmp'],check=True)
    Path(str(f)+'.tmp').rename(f)
with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(fetch,range(1991,2021)))
import numpy as np,pickle
from collections import defaultdict,Counter
from sklearn.linear_model import LogisticRegression
from pyproj import Transformer
proj=Transformer.from_crs(4326,6933,always_xy=True)
env,obs=pickle.load(open('private_jp.pkl','rb'))
names=[5528315,5528333,5528305]
import calendar,netCDF4,json,zipfile,csv
# CDD: annual maxima of runs with precipitation under 1 mm, no bridging of years.
years=[]
for year in range(1991,2021):
    with netCDF4.Dataset(f'p{year}.nc') as d:
        p=d['precip'][:].filled(np.nan)
        assert len(p)==365+calendar.isleap(year)
        dates=netCDF4.num2date(d['time'][:],d['time'].units)
        assert dates[0].year==year and np.all(np.diff(d['time'][:])==24)
        lat,lon=d['lat'][:].data,d['lon'][:].data
        if years:assert np.array_equal(lat,cy) and np.array_equal(lon,cx)
        cy,cx=lat,lon
        cur=np.zeros_like(p[0]);mx=cur.copy()
        for day in p:
            cur=(cur+1)*(day<1)
            mx=np.maximum(mx,cur)
        mx[~np.isfinite(p).all(0)]=np.nan
        years.append(mx)
complete=np.array([i for i,p in enumerate(years) if np.isfinite(p).any()])
print('CDD years',complete+1991)
assert len(complete)>=25
cdd=np.mean(np.array(years)[complete],axis=0)
from stewartia_tc import vy,vx,swe,vpd
rain={}
for f in Path('.').glob('G02-22*zip'):
    with zipfile.ZipFile(f) as z:
        with z.open(next(n for n in z.namelist() if n.endswith('geojson'))) as g:
            for line in g:
                if b'"G02_001"' not in line:continue
                a=json.loads(line.rstrip().rstrip(b','))['properties']
                k=str(a['G02_001'])
                if k not in env:continue
                months=np.array([a[f'G02_{i:03}'] for i in range(2,14)])/10
                assert abs(months.sum()-env[k][4])<2,(months.sum(),env[k][4])
                rain[k]=months
assert env.keys()==rain.keys()
for k,v in env.items():
    x,y=v[:2]
    vpd_s=vpd[abs(vy-y).argmin(),abs(vx-x).argmin()]
    v[6]=swe[abs(vy-y).argmin(),abs(vx-x).argmin()]
    longest=cdd[abs(cy-y).argmin(),abs(cx-x).argmin()]
    env[k]=[*v,*rain[k],vpd_s,longest]
with open('private_jp_corrected.pkl','wb') as handle:
    pickle.dump(({k:v[:10] for k,v in env.items()},obs),handle)
def aggregate(width):
    t=defaultdict(list)
    for k,v in env.items():t[k[:width]].append(v)
    E={}
    for k,l in t.items():
        if width==6 and len(l)<10:continue
        a=np.array(l)
        b=np.nansum(a,axis=0)/np.maximum(1,np.isfinite(a).sum(0))
        if np.isfinite(a[:,5]).mean()<.8:b[5]=np.nan
        if np.isfinite(a[:,6]).mean()<.8:b[6]=np.nan
        for col in [22,23]:
            if np.isfinite(a[:,col]).mean()<.8:b[col]=np.nan
        E[k]=b
    return E
import csv
E=aggregate(6)
def design(pair,src):
    def use(r):
        if src=='known':return bool(r.get('coordinateUncertaintyInMeters'))
        if src=='specimens':return r['basisOfRecord']=='PRESERVED_SPECIMEN'
        if src=='period':return 1991<=(r.get('year') or 0)<=2020
        if src=='noVeg23':return not r['datasetKey'].startswith('d1d4931c')
        return True
    rows=sorted({(k[:6],pair.index(names.index(r['speciesKey']))) for k,o in obs.items()
          for r in o if names.index(r['speciesKey']) in pair and use(r) and k[:6] in E and np.isfinite(E[k[:6]][6])})
    return np.array([E[k] for k,i in rows]),np.array([i for k,i in rows])
for k,v in E.items():
    rain=v[10:22]
    E[k]=np.r_[v[:10],min(np.convolve(np.r_[rain,rain[:2]],np.ones(3),'valid')),sum(rain[5:8]),v[-2:]]
V,Y=design([0,1],'all')
print(len(Y),np.isfinite(V).sum(0),np.nanmedian(V,axis=0))
assert np.isfinite(V[:,10:]).sum(0).min()>200
from scipy.special import expit
def fit(x,y):
    X=np.c_[np.ones(len(y)),x]
    b=np.zeros(X.shape[1])
    P=np.eye(len(b));P[0,0]=0
    for _ in range(80):
        p=expit(X@b)
        step=np.linalg.solve(X.T@((p*(1-p))[:,None]*X)+P,X.T@(y-p)-P@b)
        b+=step
        if abs(step).max()<1e-8:return b
    raise ValueError('no convergence')
def score(tag,x,y,split):
    xy=np.array(proj.transform(x[:,0],x[:,1])).T
    g=np.unique(np.floor(xy/split) if split else np.floor(x[:,0:1]/2),axis=0,return_inverse=True)[1].ravel()
    B=np.unique(g)
    if len(B)<4 or min(len(set(y[g!=b])) for b in B)<2:return
    loss=np.zeros((len(y),4));effects=[]
    for b in B:
        h=g==b
        Z=(x[:,2:]-x[~h,2:].mean(0))/x[~h,2:].std(0).clip(1e-7)
        for i,A in enumerate([Z[:,:-2],Z[:,:-1],Z,np.c_[Z,Z[:,-1]*Z[:,-2]]]):
            coef=fit(A[~h],y[~h])
            loss[h,i]=np.logaddexp(0,(1-2*y[h])*(coef[0]+A[h]@coef[1:]))
        effects.append([coef[-1],coef[-2]-coef[-1],coef[-2]+coef[-1]])
    S=np.array([loss[g==b].sum(0) for b in B])
    R=S[np.random.default_rng(823).integers(len(B),size=(2999,len(B)))].sum(1)
    for i,j in [(0,1),(1,2),(2,3),(1,3)]:
        vals=100*(1-R[:,j]/R[:,i])
        yield [*tag,split,int(sum(y==0)),int(sum(y==1)),len(B),i,j,*np.round([100*(1-S[:,j].sum()/S[:,i].sum()),*np.percentile(vals,[2.5,97.5]),*np.median(effects,axis=0)],5)]
fields={'annual':4,'driest3':10,'JJA':11,'vpd':12,'cdd':13}
with open('moisture.csv','w') as f,open('moisture_means.csv','w') as m:
    w=csv.writer(f);u=csv.writer(m)
    w.writerow('pair source control variable split n0 n1 blocks base model gain lo hi interaction low_slope high_slope'.split())
    u.writerow('pair source variable n0 n1 mean0 mean1'.split())
    for pair in ['01','02','12']:
        for source in (['all','known','period','noVeg23','specimens','lowrain','common'] if pair=='01' else ['all']):
            V,Y=design(list(map(int,pair)),source)
            for var,idx in fields.items():
                if source=='lowrain' and var!='annual':continue
                sel=np.isfinite(V[:,idx])
                if source=='lowrain':sel&=V[:,4]<=2000
                if source=='common':sel&=np.isfinite(V[:,10:]).all(1)
                v,y=V[sel],Y[sel]
                if min(sum(y==0),sum(y==1))<8:continue
                u.writerow([pair,source,var,sum(y==0),sum(y==1),*[round(v[y==i,idx].mean(),4) for i in [0,1]]])
                for control in ['base','geo','curved']:
                    if control=='curved' and (source!='all' or pair!='01'):continue
                    cov=np.c_[v[:,2:4],np.log1p(v[:,6])]
                    if idx!=4:cov=np.c_[cov,v[:,4]]
                    if control=='geo':cov=np.c_[cov,v[:,:2]]
                    if control=='curved':cov=np.c_[cov,v[:,idx]**2,v[:,8]**2]
                    X=np.c_[v[:,:2],cov,v[:,idx],v[:,8]]
                    for split in ([50000,100000,0] if pair=='01' and source in ['all','common','lowrain'] else [50000]):
                        w.writerows(score([pair,source,control,var],X,y,split))
