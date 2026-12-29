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
def interval(v,boot):
 return np.quantile(v[boot].mean(1),[.025,.975])
def evaluate(p,meta,G):
 a=D.loc[p.case];b=D.loc[p.control]
 keys=C+sum(G,[])
 raw=a[keys].to_numpy()-b[keys].to_numpy()
 blocks=p.block.values
 other=(np.floor(b.x.values/50000)*10000+np.floor(b.y.values/50000)).astype(int)
 # Use the actual endpoints of each held-out pair to purge nearby training pairs.
 ax=a[['x','y']].values;bx=b[['x','y']].values
 from scipy.spatial.distance import cdist
 dist=np.minimum.reduce([cdist(j,k) for j in [ax,bx] for k in [ax,bx]])
 ub=np.unique(blocks)
 preds=np.zeros((len(p),16))
 minimum=len(p)
 for q in ub:
  te=blocks==q
  tr=(~te)&(dist[:,te].min(1)>=5000)
  minimum=min(minimum,tr.sum())
  if tr.sum()<3:return
  for mask in range(16):
   select=C+sum([G[j] for j in range(4) if mask&(1<<j)],[])
   preds[te,mask]=predict(raw[:,[keys.index(k) for k in select]],tr,te)
 loss=np.logaddexp(0,-preds)
 acc=(preds>0).astype(float)+.5*(preds==0)
 def avg(x):return np.stack([x[blocks==q].mean(0) for q in ub])
 L=avg(loss);A=avg(acc)
 boot=rng.integers(len(ub),size=(5000,len(ub)))
 attrs=dict(**meta,pairs=len(p),blocks=len(ub),mintrain=minimum)
 F.append(dict(**attrs,base_loss=L[:,0].mean(),full_loss=L[:,15].mean(),base_acc=A[:,0].mean(),full_acc=A[:,15].mean(),gain=(L[:,0]-L[:,15]).mean()))
 vals=[]
 for j,name in enumerate(env):
  bit=1<<j
  phi=sum((L[:,mask]-L[:,mask+bit])/(4*math.comb(3,mask.bit_count())) for mask in range(16) if not mask&bit)
  vals.append(phi)
  lo,hi=interval(phi,boot)
  drop=L[:,15-bit]-L[:,15]
  solo=L[:,0]-L[:,bit]
  R.append(dict(**attrs,group=name,shap=phi.mean(),lo=lo,hi=hi,drop=drop.mean(),solo=solo.mean(),acc_drop=(A[:,15]-A[:,15-bit]).mean(),acc_solo=(A[:,bit]-A[:,0]).mean()))
  for key in G[j]:
   diff=raw[:,keys.index(key)]
   T.append(dict(**attrs,group=name,variable=key,median_abs=np.median(abs(diff)),mean_abs=abs(diff).mean(),mean_signed=avg(diff).mean(),higher=avg((diff>0)+.5*(diff==0)).mean()))
 assert np.allclose(sum(vals),L[:,0]-L[:,15])
 for q,v in zip(ub,np.asarray(vals).T):B.append(dict(**meta,block=q,**dict(zip(env,v))))
for (tax,season,setting),p in P.groupby(['taxon','season','setting']):
 variants=['main']
 if setting in ['observed','forest']:variants+=['common','tight5','potential','balanced']
 for variant in variants:
  G=[g.copy() for g in groups]
  if season=='summer':G[0]=['S']
  if variant=='potential':G[1]=['potential','sunhours']
  v=D.dropna(subset=C+sum(G,[]))
  pp=p[p.case.isin(v.index)&p.control.isin(v.index)]
  if variant=='tight5':pp=pp[pp.dz<=5]
  if variant=='common':pp=pp[pp.groupby('case').band.transform('nunique')==4]
  # Force a common caliper distribution across distance bands using 2 m height bins.
  if variant=='balanced':
   pp=pp.copy();pp['bin']=np.minimum(4,(pp.dz/2).astype(int))
   n=pp.groupby(['bin','band']).size().unstack().reindex(columns=range(4)).fillna(0).min(axis=1)
   pp=pp.sample(frac=1,random_state=22)
   pp=pp[pp.groupby(['bin','band']).cumcount()<pp.bin.map(n)]
  for band in range(4):
   h=pp[pp.band==band]
   meta=dict(taxon=tax,season=season,setting=setting,variant=variant,band=band)
   N.append(dict(**meta,available=(p.band==band).sum(),pairs=len(h),blocks=h.block.nunique(),distance=h.dist.median(),height=h.dz.median(),maxdz=h.dz.max()))
   if h.block.nunique()>=3 and len(h)>=6:evaluate(h,meta,G)
pd.DataFrame(N).to_csv(out/'coverage.csv',index=False)
pd.DataFrame(R).to_csv(out/'importance.csv',index=False,float_format='%.8g')
pd.DataFrame(F).to_csv(out/'performance.csv',index=False,float_format='%.8g')
pd.DataFrame(T).to_csv(out/'contrasts.csv',index=False,float_format='%.8g')
print(pd.DataFrame(F).query("variant=='main'").to_string(index=False))

# Pair block contributions across bands; test rank changes rather than comparing winners alone.
Z=pd.DataFrame(B)
changes=[]
for key,p in Z.groupby(['taxon','season','setting','variant']):
 if key[3] not in ['main','common','balanced']:continue
 for l,r in [(0,1),(1,2),(2,3),(0,3)]:
  a=p[p.band==l].set_index('block')[env]
  b=p[p.band==r].set_index('block')[env]
  ids=a.index.intersection(b.index)
  if len(ids)<5:continue
  x=a.loc[ids].values;y=b.loc[ids].values
  boot=rng.integers(len(ids),size=(5000,len(ids)))
  for j,k in itertools.combinations(range(4),2):
   first=x[:,j]-x[:,k];last=y[:,j]-y[:,k]
   lo,hi=interval(last-first,boot)
   pval=min(1,2*min((((last-first)[boot].mean(1)<=0).sum()+1)/5001,(((last-first)[boot].mean(1)>=0).sum()+1)/5001))
   changes.append(dict(taxon=key[0],season=key[1],setting=key[2],variant=key[3],near=l,far=r,blocks=len(ids),g=env[j],h=env[k],first=first.mean(),last=last.mean(),change=(last-first).mean(),lo=lo,hi=hi,p=pval))
A=pd.DataFrame(changes)
def holm(p):
 order=np.argsort(p);v=np.empty(len(p));v[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)));return v
A['holm']=A.groupby(['taxon','season','setting','variant']).p.transform(lambda x:holm(x.values))
A.to_csv(out/'switch.csv',index=False,float_format='%.8g')
