from pathlib import Path
import numpy as np,pandas as pd,base64,zlib,io
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
out=Path('sat_out');out.mkdir(exist_ok=True)
def load(key):
 parts=[Path('lag/layer_'+key+str(i)+'.txt').read_text().strip() for i in range(2)]
 return zlib.decompress(base64.b64decode(''.join(a+b for a,b in zip(*parts))))
d=pd.read_csv(io.BytesIO(load('data')))
assert len(d)==1144 and not d.duplicated(['id','utc']).any()
aux=pd.read_csv(io.BytesIO(zlib.decompress(base64.b64decode(Path('lag/sat_inputs.txt').read_text()))))
d=d.merge(aux,on=['id','utc'],validate='1:1')
assert len(d)==1144
for folder,cols in [('surface','skin air dew sw beam evap'),('antecedent','oldskin oldair olddew lw soil')]:
 met={}
 for path in sorted(Path(folder).glob('*.npz')):
  p=np.load(path);met.update(zip(p['times'],p['v']))
 assert len(met)==347
 for t,g in d.groupby('utc'):
  x=g.lon.values*4-480;y=(90-g.lat.values)*4-258
  i=x.astype(int);j=y.astype(int);a=x-i;b=y-j
  assert i.min()>=0 and j.min()>=0 and i.max()<9 and j.max()<12
  v=met[t]
  V=np.stack([v[:,j,i],v[:,j,i+1],v[:,j+1,i],v[:,j+1,i+1]])
  w=np.stack([(1-a)*(1-b),a*(1-b),(1-a)*b,a*b])[:,None,:]
  d.loc[g.index,cols.split()]=(np.nansum(V*w,axis=0)/(w*np.isfinite(V)).sum(0)).T
d['year']=d.date.str[:4].astype(int)
d['deficit']=d.air-d.dew
d['approach']=d.oldair-d.olddew-d.deficit
d['cool']=d.oldair-d.air
d['skinCool']=d.oldskin-d.skin
d['skinGap']=d.skin-d.dew
d['evap']*=-3600
d['netLoss']=(-d.lw-d.sw.clip(lower=0)).clip(lower=0)
d['pool']=d.valley*d.netLoss*np.exp(-d.speed250/3)
d['inflow']=d.speed250*np.exp(-d.upLCL5/250)
d['rise']=5000*d.true250x5.clip(lower=0)/d.speed250
d['liftMargin']=d.gateM5*d.rise-d.upLCL5
d['liftContact']=np.maximum(0,d.liftMargin)*d.speed250/5000
base='z hour era0 era250 era500 era1000 below RH LCL RH500 lapse lapse1 wide wnear whigh top local near high gap'.split()
S=['deficit','skinGap','approach']
R=['cool','skinCool','netLoss','pool']
M=['soil','evap','inflow']
U=['speed250','liftMargin','liftContact']
models=dict(reference=base,saturation=base+S,cooling=base+R,water=base+M,wind=base+U,full=base+S+R+M+U,withoutS=base+R+M+U,withoutR=base+S+M+U,withoutM=base+S+R+U,withoutU=base+S+R+M)
models['tempChange']=base+S+M+U+['cool','skinCool']
models['withLoss']=models['tempChange']+['netLoss']
models['moistWind']=base+M+U
assert np.isfinite(d[models['full']].values).all()
d.to_csv(out/'features.csv',index=False)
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
 for k,r in [(c,'reference') for c in ['saturation','cooling','water','wind','full','withoutR','tempChange','withLoss','moistWind']]+[('withoutR',k) for k in ['wind','water','moistWind']]+[('full','without'+s) for s in 'SRMU']:
  delta=scores[k]-scores[r]
  bounds.append([panel,k,r,values[k][0]-values[r][0],*np.nanquantile(delta[0],[.025,.975]),values[k][1]-values[r][1],*np.quantile(delta[1],[.025,.975]),np.isfinite(delta[0]).sum()])
for mode in ['all','split','dryTrain','commonTrain','transfer']:
 mask={'all':d.year>0,'split':low&(dry|wet),'dryTrain':dry,'commonTrain':d.id.isin([466910,467530,467650]),'transfer':d.year>0}[mode]
 ev=d[test&mask].copy()
 y=(dry if mode=='split' else low).astype(int)
 ev['y']=y.loc[ev.index]
 for site,g in (ev.groupby('id') if mode=='transfer' else [(None,ev)]):
  tr=d[train&mask&(d.id!=site)] if site is not None else d[train&mask]
  for k,C in models.items():
   fit=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500)).fit(tr[C],y.loc[tr.index])
   ev.loc[g.index,k]=fit.predict_proba(g[C])[:,1]
 pred.append(ev[['id','utc','date','y',*models]].assign(mode=mode))
 evaluate(mode,ev)
 if mode in ['all','transfer']:
  prefix='' if mode=='all' else 'transfer_'
  for panel,m in [('dry',dry),('strict',dry&(~low|d.rh.between(95,100))),('wet',wet),('dryDay',dry&d.hour.between(6,17)),('dryNight',dry&~d.hour.between(6,17)),('dryCommon',dry&d.hour.isin([8,11,14,17]))]:
   evaluate(prefix+panel,ev[m.loc[ev.index]])
  for site,g in ev.groupby('id'):
   evaluate(prefix+str(site),g);evaluate(prefix+'dry'+str(site),g[g.rain==0])
 if mode=='commonTrain':evaluate('commonDry',ev[ev.rain==0])
pd.concat(pred).to_csv(out/'predictions.csv',index=False)
r=pd.DataFrame(rows,columns='panel model n positive days auc ap brier observed predicted'.split());r.to_csv(out/'metrics.csv',index=False)
b=pd.DataFrame(bounds,columns='panel model ref delta_auc lo hi delta_brier blo bhi valid'.split());b.to_csv(out/'bounds.csv',index=False)
print(r[r.panel.isin(['all','dry','transfer_dry'])].pivot(index='panel',columns='model',values='auc').round(4).to_string())
support=[]
for c in S+R+M+U:
 a=d.loc[train,c];b=d.loc[test,c]
 support.append([c,a.min(),a.max(),b.min(),b.max(),(a!=0).sum(),(~b.between(a.min(),a.max())).sum()])
pd.DataFrame(support,columns='variable train_min train_max test_min test_max train_nonzero test_outside'.split()).to_csv(out/'support.csv',index=False)
