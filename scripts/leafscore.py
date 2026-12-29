"""Transfer from Kyushu. Reuse frozen scalescore environmental extraction and paired ridge estimator."""
import json,rasterio,shapely
from shapely.geometry import shape
from scipy.spatial.distance import cdist
"""Distance-dependent predictive contributions on matched elevation pairs."""
import math, itertools
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from sunpath6 import minutes,summer,dec,eq,runs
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
D['ky']=shapely.contains_xy(land,D.lon.values,D.lat.values)
D=D.merge(pd.read_pickle('sites.pkl'),on='fine',validate='one_to_one')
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


from scipy.spatial.distance import cdist
hours=[3,9,12,15,18,21]
base=C+sum(groups[1:],[])
av=[];dev=[];eve=[];dn=[]
for w in [0,1]:
 cols=[f'f{w}_{h}' for h in hours]
 m='mean'+str(w);av.append(m)
 D[m]=D[cols].mean(axis=1)
 for h in hours:
  name=f'd{w}_{h}'
  D[name]=D[f'f{w}_{h}']-D[m]
  dev.append(name)
 name='eve'+str(w);eve.append(name)
 D[name]=D[f'f{w}_18']-D[[k for k in cols if not k.endswith('_18')]].mean(axis=1)
 for label,hh in [('day',[9,12,15]),('night',[3,21])]:
  name=label+str(w);dn.append(name)
  D[name]=D[[f'f{w}_{h}' for h in hh]].mean(1)
e=av+eve
def pair(name):return [name+str(j) for j in (0,1)]
dur=pair('lwd')
models={'V22':(groups[0],[]),'EveningSun':(e,e),'LWD':(e+dur,e),'LWDSun':(e+dur,e+dur),'Rate':(e+pair('rate'),e),'RateLWD':(e+pair('rate')+dur,e),'Warm':(e+['lwd1'],e),'Cold':(e+['lwd0'],e)}
for key in ['noFog','noDew','noSun','small','large','short','startWet','dryFog']:models[key]=(e+pair(key),e)
curves=[];summary=[];scores=[];comparisons=[];counts=[]
v=D.dropna(subset=base+groups[0]+dev)
for (tax,season,setting,band),p in P.groupby(['taxon','season','setting','band']):
 if setting not in ('forest','observed') or season!='both':continue
 p=p[p.case.isin(v.index)&p.control.isin(v.index)]
 a,b=D.loc[p.case],D.loc[p.control]
 ky=a.ky.values&b.ky.values
 te=~(a.ky.values|b.ky.values)
 if ky.any() and te.any():
  dist=np.minimum.reduce([cdist(j[['x','y']].values[ky],k[['x','y']].values[te]) for j in [a,b] for k in [a,b]])
  te[te]=dist.min(0)>=5000
 block=p.block.values[te]
 ub=np.unique(block)
 meta=dict(taxon=tax,setting=setting,band=band,train=ky.sum(),test=te.sum(),blocks=len(ub))
 counts.append(meta)
 if ky.sum()<6 or len(ub)<3 or te.sum()<6:continue
 for key in ['lwd0','lwd1','trunc0','trunc1','rate0','rate1','noFog0','noFog1','noDew0','noDew1','noSun0','noSun1']:
  x=a[key].values[te];y=b[key].values[te]
  summary.append(dict(**meta,key=key,case=x.mean(),control=y.mean(),block_difference=np.mean([np.mean((x-y)[block==q]) for q in ub])))
 if tax=='fern' and setting=='forest':
  for w in range(2):
   for h in range(1,25):
    key=f'survive{h}_{w}'
    curves.append(dict(**meta,season=['Nov-Apr','May-Oct'][w],hours_at_least=h,case=a[key].values[te].mean(),control=b[key].values[te].mean()))
 losses={};acc={}
 for model,(main,inter) in models.items():
  keys=base+main
  x=a[keys].values-b[keys].values
  if not np.isfinite(x).all():
   assert model not in ('LWD','EveningSun')
   med=np.nanmedian(np.vstack([g[keys].values[ky] for g in (a,b)]),axis=0)
   x=a[keys].fillna(dict(zip(keys,med))).values-b[keys].fillna(dict(zip(keys,med))).values
  for f in inter:
   for light in groups[1]:
    u,w=np.vstack([g[[f,light]].values[ky] for g in [a,b]]).mean(0)
    def product(g):return (g[f].values-u)*(g[light].values-w)
    x=np.column_stack([x,product(a)-product(b)])
  logits=predict(x,ky,te)
  def macro(y):return np.array([y[block==q].mean() for q in ub])
  losses[model]=macro(np.logaddexp(0,-logits))
  acc[model]=macro((logits>0)+.5*(logits==0))
  scores.append(dict(**meta,model=model,loss=losses[model].mean(),accuracy=acc[model].mean()))
 boot=rng.integers(len(ub),size=(10000,len(ub)))
 for m,r in [(q,'EveningSun') for q in models if q not in ['V22','EveningSun']]+[('LWD','noFog'),('LWD','noDew'),('LWD','noSun'),('RateLWD','Rate'),('LWD','V22')]:
  change=losses[r]-losses[m]
  low,high=np.quantile(change[boot].mean(1),[.025,.975])
  comparisons.append(dict(**meta,model=m,ref=r,gain=change.mean(),lo=low,hi=high,accuracy_gain=(acc[m]-acc[r]).mean(),wins=int((change>0).sum()),drop_min=(change.sum()-change.max())/(len(change)-1),drop_max=(change.sum()-change.min())/(len(change)-1)))
pd.DataFrame(curves).to_csv(out/'curves.csv',index=False)
pd.DataFrame(summary).to_csv(out/'estimates.csv',index=False)
for key,rows in [('models',scores),('delta',comparisons),('support',counts)]:
 t=pd.DataFrame(rows)
 t.to_csv(out/(key+'.csv'),index=False)
 print(t.query("taxon=='fern' and setting=='forest' and band==1").round(4).to_string(index=False))
assert any(s['taxon']=='fern' and s['setting']=='forest' and s['band']==1 for s in scores)
