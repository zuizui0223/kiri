"""Kyushu fixed airport transfer with upwind LCL and descent diagnostics."""
import numpy as np,pandas as pd,os
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
out=Path("out");out.mkdir(exist_ok=True)
train=pd.read_csv('train/sample.csv.gz',parse_dates=['utc'])
assert len(train)==11867 and train.fog.sum()==55

sites={47818:('Unzen',32.737,130.262),47821:('Aso',32.880,131.073),47814:('Hita',33.32167,130.92833),47824:('Hitoyoshi',32.21667,130.755),47829:('Miyakonojo',31.73,131.08167)}
frames=[]
for year in [2008,2013]:
 for station,(name,lat,lon) in sites.items():
  a=pd.read_csv(f'in/{station}-{year}.csv',low_memory=False)
  a=a[(a.REPORT_TYPE=='FM-12')&a.DATE.str[11:16].isin(['00:00','06:00'])].copy()
  vis=a.VIS.str.split(',')
  aw=a.AW1.str.split(',')
  metres=pd.to_numeric(vis.str[0],errors='coerce')
  valid=metres.lt(999999)&~vis.str[1].isin(['2','3','6','7'])
  ww=pd.to_numeric(aw.str[0],errors='coerce')
  fog=ww.between(30,35)&~aw.str[1].isin(['2','3','6','7'])
  print(name,year,len(a),ww[valid&(metres<1000)].value_counts(dropna=False).to_dict())
  b=pd.DataFrame(dict(station=name,utc=pd.to_datetime(a.DATE),lat=lat,lon=lon,
        fog=np.where(valid&(metres<1000)&fog,1.,np.where(valid&(metres>=1000)&~fog,0.,np.nan)),
        low=np.where(valid,(metres<1000).astype(float),np.nan),ww=ww,metres=metres))
  assert not b.utc.duplicated().any()
  frames.append(b)
cols=['station','utc','lat','lon','fog']
d=pd.concat([train[cols],*frames],ignore_index=True)
d['hour']=(d.utc.dt.hour+9)%24
d['early']=d.hour.isin([3,6]).astype(float)
scales=[1,5,10,30]
def build():
 from global_land_mask import globe
 import rasterio as rio
 tiles={}
 def terrain(x,y):
  z=np.zeros(x.shape)
  for i,j in set(zip(np.floor(x).astype(int),np.floor(y).astype(int))):
   take=(np.floor(x)==i)&(np.floor(y)==j)
   if (i,j) not in tiles:
    name=f'Copernicus_DSM_COG_30_N{j:02}_00_E{i:03}_00_DEM'
    import requests
    url=f'https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif'
    for k in range(4):
     r=requests.get(url,timeout=45)
     if r.ok or r.status_code==404:break
    if r.status_code==404:tiles[i,j]=None
    else:
     r.raise_for_status()
     with rio.MemoryFile(r.content) as m,m.open() as ds:tiles[i,j]=(ds.read(1),ds.transform)
   if tiles[i,j] is not None:
    a,tr=tiles[i,j];z[take]=a[tuple(np.clip(ix,0,n-1) for ix,n in zip(rio.transform.rowcol(tr,x[take],y[take]),a.shape))]
  return z

 for station,g in d.groupby('station'):
  b=g.iloc[0];x,y=b.lon,b.lat
  zz=terrain(np.array([x]),np.array([y]))[0]
  d.loc[g.index,'z']=zz
 for path,num in [('air',10),('in',8),('repeat',8)]:
  for part in range(num):
   with np.load(f'{path}/profile{part}.npz') as f,np.load(f'{path}/surface{part}.npz') as s:
    times=f['t'];assert np.array_equal(times,s['t'])
    p=f['data']
    g=d[d.utc.isin(pd.DatetimeIndex(times))]
    t=times.searchsorted(g.utc.to_numpy('datetime64[h]'))
    assert np.array_equal(times[t],g.utc.to_numpy('datetime64[h]'))
    y=(g.lat.values-f['lat'][0])*4;x=(g.lon.values-f['lon'][0])*4
    j=y.astype(int);i=x.astype(int)
    mci=below=0
    fields=np.stack([s['v'+str(k)] for k in range(7)])
    met=0
    for dy in [0,1]:
     for dx in [0,1]:
      w=(1-abs(y-j-dy))*(1-abs(x-i-dx))
      met=met+fields[:,t,j+dy,i+dx]*w
      H=p[t,0,j+dy,i+dx,::-1];C=p[t,1,j+dy,i+dx,::-1]
      mci=mci+w*np.array([np.interp(z,h,c,right=np.nan) for z,h,c in zip(g.z,H,C)])
      below=below+w*(g.z.values<H[:,0])
    d.loc[g.index,['T','Td','u','v','blh','lcc','rain']]=met.T
    d.loc[g.index,'mci']=mci
    d.loc[g.index,'below']=below
    from scipy.ndimage import map_coordinates
    speed=np.hypot(met[2],met[3]).clip(.01)
    ux,uy=met[2]/speed,met[3]/speed
    flux=[]
    for km in scales:
     yy=y-4*km*uy/111
     xx=x-4*km*ux/(111*np.cos(np.radians(g.lat.values)))
     assert (yy>=0).all() and (xx>=0).all() and (yy<fields.shape[2]-1).all() and (xx<fields.shape[3]-1).all()
     temp,dew,u,v=[map_coordinates(a,[t,yy,xx],order=1) for a in fields[:4]]
     d.loc[g.index,'lcl'+str(km)]=125*np.maximum(temp-dew,0)
     dew=dew-273.15
     rho=216.7*6.112*np.exp(17.67*dew/(dew+243.5))/temp
     if km>=10:flux.append(rho*np.maximum(ux*u+uy*v,0))
    d.loc[g.index,'flux']=np.mean(flux,axis=0)
 for station,g in d.groupby('station'):
  b=g.iloc[0];x,y=b.lon,b.lat
  speed=np.hypot(g.u,g.v).values
  theta=np.arange(16)*np.pi/8
  along=np.arange(1,81)
  dx=1/(111*np.cos(np.radians(y)));dy=1/111
  X=x-np.outer(g.u.values/np.maximum(speed,.01),along)*dx
  Y=y-np.outer(g.v.values/np.maximum(speed,.01),along)*dy
  d.loc[g.index,'sea']=globe.is_ocean(Y,X).mean(axis=1)
  zz=terrain(np.array([x]),np.array([y]))[0]
  ring=terrain(x+np.cos(theta)*3*dx,y+np.sin(theta)*3*dy)
  upstream=terrain(X[:,:5].ravel(),Y[:,:5].ravel()).reshape(len(g),5)
  d.loc[g.index,'z']=zz
  d.loc[g.index,'bowl']=np.median(ring)-zz
  d.loc[g.index,'rise']=zz-upstream.mean(axis=1)
  # Trace a 4.95 km transect at 90 m spacing from the upwind side.
  dist=np.arange(55,-1,-1)*.09
  for sign,col in [(1,'climb'),(-1,'reverse')]:
   xx=x-sign*np.outer(g.u.values/np.maximum(speed,.01),dist)*dx
   yy=y-sign*np.outer(g.v.values/np.maximum(speed,.01),dist)*dy
   heights=terrain(xx.ravel(),yy.ravel()).reshape(xx.shape)
   d.loc[g.index,col]=np.maximum(np.diff(heights,axis=1),0).sum(axis=1)
  # Use the same 90 m path at all distances, inserting exact endpoints.
  dist=np.unique(np.r_[np.arange(0,30,.09),scales])
  for sign in (1,-1):
   xx=x-sign*np.outer(g.u.values/np.maximum(speed,.01),dist)*dx
   yy=y-sign*np.outer(g.v.values/np.maximum(speed,.01),dist)*dy
   profile=terrain(xx.ravel(),yy.ravel()).reshape(xx.shape)
   for km in scales:
    tag=str(km)
    h=profile[:,dist<=km][:,::-1]
    up=np.maximum(np.diff(h,axis=1),0).sum(axis=1)
    down=np.maximum(-np.diff(h,axis=1),0).sum(axis=1)
    ridge=h.max(axis=1)
    fall=ridge-h[:,-1]
    # Reversible height margin and optional extra loss after a saturated crest.
    need=g['lcl'+tag].values
    net=up-down-need
    assert np.allclose(net,h[:,-1]-h[:,0]-need,atol=.001)
    wetdrop=np.minimum(fall,np.maximum(ridge-h[:,0]-need,0))
    if sign==1:
     for k,v in dict(up=up,down=down,fall=fall,wetdrop=wetdrop,margin=up-need,net=net,lee=net-.5*wetdrop,deep=net-wetdrop).items():
      d.loc[g.index,k+tag]=v
    else:
     d.loc[g.index,'rev'+tag]=net-.5*wetdrop

build()
d['rain']=np.maximum(d.rain*1000,0)
d['dep']=np.maximum(d['T']-d.Td,0)
d['speed']=np.hypot(d.u,d.v)
d['lograin']=np.log1p(d.rain)
d['logblh']=np.log1p(d.blh.clip(lower=0))
d['sat']=np.exp(-d.dep/2)
d['valley']=d.sat*d.early*np.exp(-d.speed/3)*d.bowl.clip(0,200)/200
d['marine']=d.sat*d.sea*np.minimum(d.speed/4,1)
d['lift']=d.sat*d.rise.clip(0,200)/200*np.minimum(d.speed/4,1)
d['wetcloud']=d.lcc*d.sat

d['slope']=d.sat*np.minimum(d.speed/4,1)*d.climb.clip(0,200)/200
d['back']=d.sat*np.minimum(d.speed/4,1)*d.reverse.clip(0,200)/200
d['moisture']=np.log1p(d.flux)
d['transport']=d.slope*d.flux.clip(0,100)/100
d['backflow']=d.back*d.flux.clip(0,100)/100
base=['mci','early']
met=base+['lcc','dep','speed','logblh','lograin','sat','wetcloud']
d['logSlope']=d.sat*np.minimum(d.speed/4,1)*np.log1p(d.climb/100)
models={'MCI':base,'weather':met,'old':met+['lift'],'logOnly':met+['logSlope']}
pairs=[]
def add(key,cols,*refs):
 models[key]=met+cols
 pairs.extend((ref,key) for ref in refs)
weight=d.sat*np.minimum(d.speed/4,1)
for km in scales:
 s=str(km)
 a='A'+s
 d[a]=weight*np.log1p(d['up'+s]/100)
 for col in ['margin','net','lee','deep','rev']:
  d['f'+col+s]=weight*np.arcsinh(d[col+s]/100)
 add('asc'+s,[a],'logOnly')
 add('gap'+s,[a,'fmargin'+s],'asc'+s)
 add('netGap'+s,[a,'fnet'+s],'asc'+s,'gap'+s)
 add('wrong'+s,[a,'frev'+s])
 add('dryGap'+s,[a,'flee'+s],'asc'+s,'netGap'+s,'logOnly','MCI','wrong'+s)
 add('strong'+s,[a,'fdeep'+s],'dryGap'+s)
A=['A'+str(k) for k in scales]
add('ascAll',A,'logOnly')
add('gapAll',A+['fmargin'+str(k) for k in scales],'ascAll')
add('netAll',A+['fnet'+str(k) for k in scales],'ascAll')
add('wrongAll',A+['frev'+str(k) for k in scales])
add('dryAll',A+['flee'+str(k) for k in scales],'ascAll','gapAll','netAll','wrongAll','logOnly','MCI')
# Post-hoc controls: net height alone, condensation requirement alone,
# same signed margin with a local instead of an upstream dewpoint depression.
for k in scales:
 s=str(k)
 height=d['up'+s]-d['down'+s]
 d['relief'+s]=weight*np.arcsinh(height/100)
 d['need'+s]=weight*np.arcsinh(d['lcl'+s]/100)
 d['local'+s]=weight*np.arcsinh((height-125*d.dep)/100)
for tag in ['relief','need','local']:
 add(tag+'All',A+[tag+str(k) for k in scales],'ascAll')
 pairs.append((tag+'All','netAll'))
pairs.extend([('logOnly','netAll'),('MCI','netAll')])
n=len(train)

assert np.allclose(d.mci.iloc[:n],train.mci,atol=.0001)
assert np.allclose(d.lift.iloc[:n],train.lift,atol=.0001)
for name,cols in models.items():
 X=d[cols].values
 assert np.isfinite(X).all()
 scale=StandardScaler().fit(X[:n])
 model=LogisticRegression(max_iter=1000).fit(scale.transform(X[:n]),train.fog)
 d[name]=model.predict_proba(scale.transform(X))[:,1]
 print(name,model.coef_)
d=d.iloc[n:].copy()
d.to_csv(out/'holdout.csv.gz',index=False)
def export(name,tab):
 tab.to_csv(out/(name+'.csv'),index=False)
 print('BEGIN'+name)
 print(tab.to_csv(index=False,float_format='%.7g'))
 print('END'+name)
diagnostics=[]
for site,b in d.groupby('station'):
 for km in scales:
  v=b[[k+str(km) for k in ['up','down','fall','lcl','margin','net','wetdrop','lee']]]
  diagnostics.append([site,km,*v.mean(),(v.iloc[:,6]>0).mean()])
export('terrain',pd.DataFrame(diagnostics,columns='station km up down fall lcl margin net wetdrop lee share'.split()))
d['observed']=d.fog
rows=[];results=[];diffs=[]
for panel,stations in [('mountain',['Unzen','Aso']),('extended',[v[0] for v in sites.values()])]:
 for target in ['fog','low']:
  q=d[d.station.isin(stations)].dropna(subset=[target]).copy()
  q=q[q.groupby('utc').station.transform('size')==len(stations)]
  q['observed']=q[target]
  q['year']=q.utc.dt.year
  for year,b in q.groupby('year'):
   assert len(b)>100
   tab=b.groupby('station')[['observed','mci',*models]].mean()*100
   if panel=='mountain' and target=='fog':
    assert len(b)=={2008:1262,2013:1222}[year]
    assert abs((tab.logOnly-tab.observed).abs().mean()-{2008:.8957055,2013:.4275646}[year])<.0001
   for station,v in tab.iterrows():rows.append([panel,target,year,station,len(b)//len(stations),*v])
   for key in models:
    err=(tab[key]-tab.observed).abs()
    gap=tab[key]['Aso']-tab[key]['Unzen']
    true=tab.observed['Aso']-tab.observed['Unzen']
    rho=spearmanr(tab.observed,tab[key]).statistic if len(stations)>2 else np.nan
    results.append([panel,target,year,key,err.mean(),rho,true,gap,int(true*gap>0),roc_auc_score(b.observed,b[key]) if b.observed.nunique()>1 else np.nan])
   if panel=='mountain' and target=='fog':
    # Draw whole paired calendar months. Uncertainty conditional on these two mountains.
    a=b.groupby([b.utc.dt.month,'station'])[['observed',*models]].sum().unstack('station')
    count=b[b.station=='Aso'].groupby(b.utc.dt.month).size()
    assert len(count)==12
    wt=np.random.default_rng(2126).multinomial(12,[1/12]*12,5000)
    def estimates(k):return 100*(wt@a[k].values)/(wt@count.values)[:,None]
    truth=estimates('observed')
    def mae(k):return np.abs(estimates(k)-truth).mean(axis=1)
    for key,model in pairs:
     delta=mae(key)-mae(model)
     diffs.append([year,key,model,*np.percentile(delta,[2.5,97.5]),np.mean(delta>0)])
export('sites',pd.DataFrame(rows,columns=['panel','target','year','station','slots','observed','raw',*models]))
export('scores',pd.DataFrame(results,columns='panel target year model mae_pp rho actual_gap predicted_gap correct auc'.split()))
export('paired',pd.DataFrame(diffs,columns='year reference model lower upper win_share'.split()))
