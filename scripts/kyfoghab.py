"""Kyushu. Reuse frozen scalescore environmental extraction and paired ridge estimator."""
import json,rasterio,shapely
from shapely.geometry import shape
from scipy.spatial.distance import cdist
"""Distance-dependent predictive contributions on matched elevation pairs."""
import math, itertools
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from sunpath22 import minutes,summer,dec,eq,runs
from pyproj import Transformer
out=Path('out');out.mkdir(exist_ok=True)
def sunshine(d):
 x=122+(d.j.iloc[0]+.5)/200;y=np.deg2rad(46-(d.i.iloc[0]+.5)/200)
 H=d[['h'+str(i) for i in range(32)]].values
 ha=np.deg2rad((minutes+eq[summer]-720)/4+x-135)
 up=np.sin(y)*np.sin(dec[summer])+np.cos(y)*np.cos(dec[summer])*np.cos(ha)
 assert (up[:,[0,-1]]<0).all()
 east=-np.cos(dec[summer])*np.sin(ha)
 north=np.cos(y)*np.sin(dec[summer])-np.sin(y)*np.cos(dec[summer])*np.cos(ha)
 az=np.arctan2(east,north)*16/np.pi%32
 k=np.floor(az).astype(int)
 w=(az-k)[:,:,None]
 horizon=(1-w)*H.T[k%32]+w*H.T[(k+1)%32]
 seen=np.arcsin(np.clip(up,-1,1))[:,:,None]>horizon
 # Correct slope orientation for meridian convergence of the local UTM grid.
 tr=Transformer.from_crs(4326,32600+int((x+180)//6)+1,always_xy=True)
 xx,yy=tr.transform(x,np.rad2deg(y));xn,yn=tr.transform(x,np.rad2deg(y)+.001)
 a=np.arctan2(xn-xx,yn-yy)
 ex=east*np.cos(a)+north*np.sin(a);ny=north*np.cos(a)-east*np.sin(a)
 light=seen&(up[:,:,None]>ex[:,:,None]*d.gx.values+ny[:,:,None]*d.gy.values)

 d['potential']=runs(light).mean(0)
 d['sunhours']=light.sum(1).mean(0)/12
 path=Path('light')/f'{int(d.la.iloc[0])}_{int(d.lo.iloc[0])}.npz'
 if path.exists():
  direct=np.load(path)['X'][0].reshape(92,24)[:,(minutes//60).astype(int)+1,None]
  actual=light&(direct>=50)
  d['run']=runs(actual).mean(0)
  d['dose']=(actual*direct).sum(1).mean(0)/12000
 else:d['run']=d['dose']=np.nan
 return d
D=pd.concat([pd.read_csv(x) for x in Path('env').glob('*.csv')]).drop_duplicates('fine')

jp=json.load(open('jp.json'))
pref={int(f['properties']['id']):shape(f['geometry']) for f in jp['features']}
land=shapely.union_all([shapely.make_valid(pref[i]) for i in range(40,47)])
D=D[shapely.contains_xy(land,D.lon.values,D.lat.values)].copy()
for s,label in [('warm','may-oct'),('cold','nov-apr')]:
 with rasterio.open(next(Path('fog').rglob('*_'+label+'_500m.tif'))) as src:
  assert src.descriptions[1:]==('03 JST','09 JST','12 JST','15 JST','21 JST')
  v=np.stack(list(src.sample(zip(D.lon,D.lat))))
  D[s+'Day']=v[:,2:5].mean(1)
  D[s+'Night']=v[:,[1,5]].mean(1)
  D[s+'Mean']=v[:,0]
D=pd.concat([sunshine(h.copy()) for _,h in D.groupby('parent')]).set_index('fine')
print('environmental support',D[['run','dose','S','W','slope','cover','patch']].count())
D[['run','dose','S','W','slope','tpi','cover','patch','potential','sunhours']].describe().T.to_csv(out/'features.csv')
P=[]
for folder in ['match','both','summer']:
 p=pd.read_csv(folder+'/pairs.csv')
 if folder=='match':p=p[p.taxon=='fern']
 p['season']='summer' if folder=='summer' else 'both'
 P.append(p)
P=pd.concat(P,ignore_index=True)
assert (P.dz<=10).all()
env=['cloud','sun','terrain','forest']
C=['z','tas_jja','tas_djf','pr_jja','pr_djf']
groups=[['S','W'],['run','dose'],['slope','tpi'],['cover','patch']]
R=[];N=[];F=[];T=[];B=[]
rng=np.random.default_rng(884)
def predict(x,tr,te):
 scale=np.sqrt(np.mean(x[tr]**2,axis=0))
 u=x/np.where(scale>1e-8,scale,1.)
 v=u[tr];b=np.zeros(u.shape[1])
 # L2-penalised paired logistic regression, equivalent to adding reverse pairs, C=.1
 for _ in range(25):
  p=expit(-v@b)
  step=np.linalg.solve((v.T*(p*(1-p)))@v+5*np.eye(len(b)),v.T@p-5*b)
  b+=step
  if abs(step).max()<1e-8:break
 return u[te]@b

results=[];counts=[];deltas=[]
def score(p,info,a,b,fog,cloud):
    block=p.block.to_numpy()
    ub=np.unique(block)
    ax=a[['x','y']].values;bx=b[['x','y']].values
    dist=np.minimum.reduce([cdist(j,k) for j in [ax,bx] for k in [ax,bx]])
    base=C+groups[1]+groups[2]+groups[3]
    means=[k.replace('Day','Mean') for k in fog if k.endswith('Day')]
    features={'V22':cloud,'Mean':means,'DN':fog,'Sun':fog,'Forest':fog,'Full':fog,'Joint':cloud+fog,'CloudInt':cloud}
    pred=np.zeros((len(a),len(features)))
    minimum=len(p)
    for q in ub:
        te=block==q
        tr=(~te)&(dist[:,te].min(1)>=5000)
        minimum=min(minimum,tr.sum())
        if tr.sum()<3:return
        for j,(model,extra) in enumerate(features.items()):
            cols=base+extra
            x=a[cols].values-b[cols].values
            for g,models in [(groups[1],['Sun','Full','Joint','CloudInt']),(groups[3],['Forest','Full','Joint','CloudInt'])]:
                if model not in models:continue
                for u in (cloud if model=='CloudInt' else fog):
                    for v in g:
                        mu,mv=np.vstack([d[[u,v]].values[tr] for d in (a,b)]).mean(0)
                        def interaction(d):return (d[u].values-mu)*(d[v].values-mv)
                        x=np.column_stack([x,interaction(a)-interaction(b)])
            pred[te,j]=predict(x,tr,te)
    def avg(x):return np.stack([x[block==q].mean(0) for q in ub])
    loss=avg(np.logaddexp(0,-pred))
    acc=avg((pred>0)*1.+.5*(pred==0))
    names=list(features)
    boot=rng.integers(len(ub),size=(10000,len(ub)))
    for j,m in enumerate(names):
        results.append(dict(**info,mintrain=minimum,model=m,loss=loss[:,j].mean(),accuracy=acc[:,j].mean()))
    for m,ref in [('Full','V22'),('Full','DN'),('Full','CloudInt'),('DN','Mean'),('DN','V22'),('Joint','V22'),('Sun','DN'),('Forest','DN')]:
        i,j=names.index(m),names.index(ref)
        diff=loss[:,j]-loss[:,i]
        low,high=np.quantile(diff[boot].mean(1),[.025,.975])
        deltas.append(dict(**info,model=m,ref=ref,gain=diff.mean(),lo=low,hi=high,da=(acc[:,i]-acc[:,j]).mean(),wins=sum(diff>0)))
for (tax,season,setting),p in P.groupby(['taxon','season','setting']):
 if setting not in ('observed','forest'):continue
 cloud=['S','W'] if season=='both' else ['S']
 fog=['warmDay','warmNight']+(['coldDay','coldNight'] if season=='both' else [])
 v=D.dropna(subset=C+cloud+fog+sum(groups[1:],[]))
 p=p[p.case.isin(v.index)&p.control.isin(v.index)]
 for variant in ['all','different','common','tight5']:
  pp=p
  if variant=='common':pp=p[p.groupby('case').band.transform('nunique')==4]
  if variant=='different':pp=p[D.loc[p.case,'parent'].values!=D.loc[p.control,'parent'].values]
  if variant=='tight5':pp=p[p.dz<=5]
  for band in range(4):
   h=pp[pp.band==band]
   a,b=D.loc[h.case],D.loc[h.control]
   info=dict(taxon=tax,season=season,setting=setting,variant=variant,band=band,n=len(h),blocks=h.block.nunique(),
             same=sum(a.parent.values==b.parent.values),dz=h.dz.median())
   counts.append(info)
   if len(h)>=6 and h.block.nunique()>=3:score(h,info,a,b,fog,cloud)
# Post hoc sensitivity at 500 m to 2 km.
p=P.query("taxon=='fern' and setting=='forest' and band==1")
v=D.dropna(subset=C+['warmDay','coldDay','warmNight','coldNight']+sum(groups,[]))
p=p[p.case.isin(v.index)&p.control.isin(v.index)]
for k,q in enumerate(sorted(p.block.unique())):
 h=p[p.block!=q]
 score(h,dict(taxon='fern',season='both',setting='forest',variant='omit'+str(k),band=1,n=len(h),blocks=h.block.nunique(),same=0,dz=h.dz.median()),D.loc[h.case],D.loc[h.control],['warmDay','warmNight','coldDay','coldNight'],['S','W'])
for key,rows in [('coverage',counts),('models',results),('delta',deltas)]:
 t=pd.DataFrame(rows)
 t.to_csv(out/(key+'.csv'),index=False,float_format='%.8g')
 if rows and key!='models':
  print(t.query("variant=='all'"+(" and model=='Full' and ref=='V22'" if key=='delta' else '')).round(4).to_string(index=False))

# Recheck public Usnea records, retaining only aggregate counts.
import requests,time
def query(url,**params):
 for delay in [1,3,10]:
  time.sleep(delay)
  try:
   r=requests.get(url,params=params,timeout=35)
   r.raise_for_status()
   return r.json()
  except requests.RequestException:pass
 raise RuntimeError(url)
rows=[]
for source in ['GBIF','iNat']:
 n=0
 for page in range(1,51):
  if source=='GBIF':
   j=query('https://api.gbif.org/v1/occurrence/search',country='JP',taxonKey=2605982,hasCoordinate='true',hasGeospatialIssue='false',decimalLatitude='30.1,34.4',decimalLongitude='128.9,132.4',limit=300,offset=n)
  else:
   j=query('https://api.inaturalist.org/v1/observations',taxon_id=67747,swlat=30.1,swlng=128.9,nelat=34.4,nelng=132.4,geo='true',quality_grade='research,needs_id',captive='false',per_page=200,page=page)
  for item in j['results']:
   if source=='GBIF':
    if item.get('genus')!='Usnea' or item.get('informationWithheld') or item.get('dataGeneralizations'):continue
    lat,lon,u=item['decimalLatitude'],item['decimalLongitude'],item.get('coordinateUncertaintyInMeters')
   else:
    if item.get('obscured') or item.get('geoprivacy') in ['private','obscured'] or not item.get('location'):continue
    lat,lon=map(float,item['location'].split(','))
    u=item.get('positional_accuracy')
   if shapely.contains_xy(land,lon,lat):rows.append((source,lat,lon,u or 0))
  n+=len(j['results'])
  if n>=j.get('count',j.get('total_results',0)) or not j['results']:break
 print('QUERY',source,n)
u=pd.DataFrame(rows,columns=['source','lat','lon','unc'])
u['fine']=np.floor((46-u.lat)*1000)*30000+np.floor((u.lon-122)*1000)
u['block']=np.floor(u.lat*2)*1000+np.floor(u.lon*2)
summ=[]
for name,h in [('GBIF',u[u.source=='GBIF']),('iNat',u[u.source=='iNat']),('pooled',u)]:
 v=h[h.unc.gt(0)&h.unc.le(100)]
 summ.append(dict(source=name,public_rows=len(h),precise_rows=len(v),unique_fine=v.fine.nunique(),half_degree=v.block.nunique()))
print('AUDIT',summ)
pd.DataFrame(summ).to_csv(out/'audit.csv',index=False)
