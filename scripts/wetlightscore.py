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
from wetlightbudget import keys as stress,audit
models={'EveningSun':(e,e),'OldLWD':(e+pair('ref'),e),'MeanLWD':(e+pair('lwd'),e)}
mean=e+pair('Full')
models.update({'Full':(mean,e),'Replace':(e+stress,e),'Add':(mean+stress,e)})
for key in stress:
 models['plus_'+key]=(mean+[key],e)
 models['omit_'+key]=(mean+[k for k in stress if k!=key],e)
for name,features in dict(Hot=stress+['hotDry'],Light=['lightHours','lightMol'],Year=['yrHours','yrMol'],Rewet=['rewet24'],Low=['hours5','mol5'],High=['hours20','mol20'],Reach=['reachLight']).items():
 models[name]=(mean+features,e)
summary=[];scores=[];comparisons=[];counts=[]
v=D.dropna(subset=base+groups[0]+dev)
for (tax,season,setting,band),p in P.groupby(['taxon','season','setting','band']):
 if setting not in ('forest','observed') or season!='both' or band!=0 or tax!='fern':continue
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
 for key in pair('Full')+stress+audit:
  x=a[key].values[te];y=b[key].values[te]
  dif=np.array([np.mean((x-y)[block==q]) for q in ub])
  interval=np.quantile(dif[np.random.default_rng(8917).integers(len(ub),size=(10000,len(ub)))].mean(1),[.025,.975])
  summary.append(dict(**meta,key=key,case=x.mean(),control=y.mean(),block_difference=dif.mean(),lo=interval[0],hi=interval[1]))
 losses={};acc={}
 for model,(main,inter) in models.items():
  keys=base+main
  x=a[keys].values-b[keys].values
  assert np.isfinite(x).all()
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
 for m,r in [(k,'Full') for k in models if k!='Full']+[(k,v) for k in ['Add','Replace'] for v in ['OldLWD','MeanLWD','Light','Rewet']]+[('Add','omit_'+k) for k in stress]:
  change=losses[r]-losses[m]
  low,high=np.quantile(change[boot].mean(1),[.025,.975])
  al,ah=np.quantile((acc[m]-acc[r])[boot].mean(1),[.025,.975])
  comparisons.append(dict(**meta,acc_lo=al,acc_hi=ah,model=m,ref=r,gain=change.mean(),lo=low,hi=high,accuracy_gain=(acc[m]-acc[r]).mean(),wins=int((change>0).sum()),drop_min=(change.sum()-change.max())/(len(change)-1),drop_max=(change.sum()-change.min())/(len(change)-1)))
pd.DataFrame(summary).to_csv(out/'estimates.csv',index=False)
for key,rows in [('models',scores),('delta',comparisons),('support',counts)]:
 t=pd.DataFrame(rows)
 t.to_csv(out/(key+'.csv'),index=False)
 print(t.query("taxon=='fern' and setting=='forest' and band==0").round(4).to_string(index=False))
assert any(s['taxon']=='fern' and s['setting']=='forest' and s['band']==0 for s in scores)

z=pd.DataFrame(scores).query("taxon=='fern' and setting=='forest' and band==0").set_index('model')
assert z.loc['Full',['train','test','blocks']].tolist()==[48,92,30]
assert np.isclose(z.loc['OldLWD','loss'],.76641967,atol=.00001)
assert np.isclose(z.loc['EveningSun','loss'],.75766016,atol=.00001)

assert np.isclose(z.loc['MeanLWD','loss'],.737181,atol=.0001)

assert np.isclose(z.loc['Full','loss'],.731883232)
assert np.isclose(z.loc['Full','accuracy'],.60245614)

assert np.isclose(z.loc['Rewet','loss'],.716465,atol=.00002)
