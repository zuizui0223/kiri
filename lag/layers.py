from pathlib import Path
import numpy as np,pandas as pd,base64,zlib,io
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
out=Path('layers_out');out.mkdir(exist_ok=True)
def load(key):
 parts=[Path('lag/layer_'+key+str(i)+'.txt').read_text().strip() for i in range(2)]
 return zlib.decompress(base64.b64decode(''.join(a+b for a,b in zip(*parts))))
d=pd.read_csv(io.BytesIO(load('data')))
assert len(d)==1144 and not d.duplicated(['id','utc']).any()
v=np.frombuffer(load('profiles'),'u1').reshape(len(d),3,86)
grid=np.arange(-2000,6501,100)
def layers(i,r,rh,cc,sat):
 ok=v[i,2]>=25
 good=ok&(v[i,0]>=rh)&(v[i,1]>=2*cc)
 edges=np.diff(np.r_[0,good,0])
 raw=[];mismatch=0
 cap=r.cth-r.z if sat and r.cth>=0 else np.inf
 for a,b in zip(np.where(edges==1)[0],np.where(edges==-1)[0]):
  if b-a<2:continue
  base=max(-r.z,grid[a]-50)
  top=grid[b-1]+50
  if cap<=base:
   mismatch=1
   continue
  thick=min(top,cap)-base
  raw.append((base,base+thick,int(a==0 or not ok[a-1]),int(top<cap and (b==len(ok) or not ok[b])),int(cap<=top)))
 # lowest layer with some part at or above the site, without bridging dry gaps
 valid=[x for x in raw if x[1]>=0]
 if not valid:return [np.nan]*3+[0,0,0,0,0,0,0,mismatch]
 lo,hi,left,right,hit=valid[0]
 return [r.z+lo,r.z+hi,hi-lo,1,len(valid),int(lo<=0),left,right,hit,max(0,lo),mismatch]
base='z hour era0 era250 era500 era1000 below RH LCL RH500 lapse lapse1 wide wnear whigh top local near high gap'.split()
models={'reference':base}
for key,h,c,sat in [('profile',85,10,False),('fusion',85,10,True),('loose',80,5,True),('tight',90,20,True)]:
 col=[key+'_'+x for x in 'base_m top_m depth_m present count contact bottomBound topBound capped clearance conflict'.split()]
 u=pd.DataFrame([layers(i,r,h,c,sat) for i,r in enumerate(d.itertuples())],columns=col)
 d=pd.concat([d,u],axis=1)
 d[key+'_km']=u[col[2]].fillna(0)/1000
 d[key+'_offset']=((u[col[0]]-d.z)/1000).fillna(0)
 models[key]=base+[col[3],col[4],col[5],key+'_km',key+'_offset']
for key in ['present','contact','km','offset','count']:
 d['avg_'+key]=d[['loose_'+key,'fusion_'+key,'tight_'+key]].mean(axis=1)
models['average']=base+['avg_'+key for key in ['present','contact','km','offset','count']]
models['rainRef']=base+['rainwater']
models['rainFusion']=models['fusion']+['rainwater']
d['above3']=(d.cth>3000).astype(int)
d['retrieved']=(d.cth>=0).astype(int)
# Equal top availability control and a direct top-only addition
models['topOnly']=base+['retrieved','above3']
models['topFusion']=models['fusion']+['retrieved','above3']
d['year']=d.date.str[:4].astype(int)
assert not ((d.fusion_top_m>d.cth+1e-6)&d.retrieved.eq(1)).any()
assert (d.fusion_depth_m.dropna()>0).all()
d.to_csv(out/'layers.csv',index=False)
train=d.year==2025
test=(d.year==2026)&d.id.isin([466910,467530,467650])
assert train.sum()==595 and test.sum()==501
low=d.vis<1;dry=d.rain==0;wet=d.rain>0
rng=np.random.default_rng(1826);rows=[];bounds=[];pred=[]
def evaluate(panel,g):
 y=g.y.values
 if len(np.unique(y))<2:return
 dates,j=np.unique(g.date,return_inverse=True);n=len(dates)
 W=rng.multinomial(n,np.ones(n)/n,3000).astype(float)
 scores={};values={}
 for name in models:
  x=g[name].values
  a=roc_auc_score(y,x);b=np.mean((y-x)**2)
  rows.append([panel,name,len(g),sum(y),n,a,average_precision_score(y,x),b,y.mean(),x.mean()])
  values[name]=[a,b]
  # Per-date pair counts, including half credit for ties
  positive=x[y==1,None];negative=x[y==0][None,:]
  wins=(positive>negative)+.5*(positive==negative)
  z=np.zeros((n,n));np.add.at(z,(j[y==1,None],j[y==0][None,:]),wins)
  with np.errstate(divide='ignore',invalid='ignore'):
   auc=((W@z)*W).sum(1)/((W@np.bincount(j,y))*(W@np.bincount(j,1-y)))
  br=W@np.bincount(j,(x-y)**2)/(W@np.bincount(j))
  scores[name]=np.array([auc,br])
 for k,r in [('fusion','reference'),('fusion','profile'),('profile','reference'),('average','reference'),('tight','reference'),('loose','reference'),('rainFusion','rainRef'),('topFusion','topOnly')]:
  delta=scores[k]-scores[r]
  bounds.append([panel,k,r,values[k][0]-values[r][0],*np.nanquantile(delta[0],[.025,.975]),values[k][1]-values[r][1],*np.quantile(delta[1],[.025,.975]),np.isfinite(delta[0]).sum()])
for mode in ['all','split','dryTrain','commonTrain']:
 mask={'all':d.year>0,'split':low&(dry|wet),'dryTrain':dry,'commonTrain':d.id.isin([466910,467530,467650])}[mode]
 tr=d[train&mask];ev=d[test&mask].copy()
 y=(dry if mode=='split' else low).astype(int)
 ev['y']=y.loc[ev.index]
 for k,C in models.items():
  fit=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500)).fit(tr[C],y.loc[tr.index])
  ev[k]=fit.predict_proba(ev[C])[:,1]
 pred.append(ev[['id','utc','date','y',*models]].assign(mode=mode))
 evaluate(mode,ev)
 if mode=='all':
  for panel,m in [('dry',dry),('strict',dry&(~low|d.rh.between(95,100))),('wet',wet),('high',d.cth>3000),('dryHigh',dry&(d.cth>3000)),('topKnown',d.cth>=0),('supported',d.below==0),('drySupported',dry&(d.below==0)),('day',d.hour.between(8,17)),('core',d.hour.isin([8,11,14,17]))]:
   evaluate(panel,ev[m.loc[ev.index]])
  for site,g in ev.groupby('id'):
   evaluate(str(site),g);evaluate('dry'+str(site),g[g.rain==0])
 if mode=='commonTrain':evaluate('commonDry',ev[ev.rain==0])
pd.concat(pred).to_csv(out/'predictions.csv',index=False)
r=pd.DataFrame(rows,columns='panel model n positive days auc ap brier observed predicted'.split());r.to_csv(out/'metrics.csv',index=False)
b=pd.DataFrame(bounds,columns='panel model ref delta_auc lo hi delta_brier blo bhi valid'.split());b.to_csv(out/'bounds.csv',index=False)
print(r[r.model.isin(['reference','fusion','profile'])].pivot(index=['panel','n','positive'],columns='model',values='auc').round(4))
print(b[(b.model=='fusion')&(b.ref=='reference')].head(6))
counts=[]
for k,m in [('all',test),('dry',test&dry),('wet',test&wet),('high',test&(d.cth>3000)),('dryHigh',test&dry&(d.cth>3000))]:
 for key in ['loose','fusion','tight']:
  g=d[m];p=g[key+'_contact']==1;y=g.vis<1
  counts.append([k,key,len(g),y.sum(),g[key+'_present'].sum(),g[key+'_capped'].sum(),p.sum(),(p&y).sum(),(p&~y).sum(),(~p&y).sum(),(~p&~y).sum()])
pd.DataFrame(counts,columns='panel model n lowvis layers capped contact tp fp fn tn'.split()).to_csv(out/'contact.csv',index=False)
