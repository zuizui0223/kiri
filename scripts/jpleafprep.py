from realjp import shift,OFFSET
import rasterio
assert OFFSET==.755
from fog6map import *
def event(G,M,part):
 if part<18:X,T=data(part,'box')
 else:
  X=dict(np.load(f'year/box_{part-18:02d}.npz' if part<37 else f'multi/box_{part-37:02d}.npz'))
  T=pd.DatetimeIndex(X['t'])+pd.Timedelta(hours=9)
  assert len(T) in (10,20) and (T.hour==18).all()
 totals=np.zeros((len(T),3,len(G)))
 n=np.zeros((2,6),int)
 for t in T:n[season(t),hours.index(t.hour)]+=1
 for start in range(0,len(G),45000):
  d=G.iloc[start:start+45000]
  y,x=(X['la'][0]-d.la.values)*4,(d.lo.values-X['lo'][0])*4
  i,j=np.floor(y).astype(int),np.floor(x).astype(int)
  assert i.min()>=0 and j.min()>=0 and i.max()+1<len(X['la']) and j.max()+1<len(X['lo'])
  a,b=y-i,x-j
  I=np.concatenate([i,i,i+1,i+1]);J=np.concatenate([j,j+1,j,j+1])
  weights=np.stack([(1-a)*(1-b),(1-a)*b,a*(1-b),a*b])
  z=np.tile(d.z.values,4)
  terrain=np.tile(d[TER].values,(4,1))
  Q=np.tile(d[['k'+str(h) for h in range(18)]].values,(4,1))
  for k,t in enumerate(T):
   met={v:(u[k][:,I,J].T if u.ndim==4 else u[k][I,J]) for v,u in X.items() if v.startswith('e_')}
   f=pd.DataFrame(era(met,z))
   f[TER]=terrain
   f['lift'],f['rise']=wind(f.u.values,f.v.values,Q[:,:16],Q[:,16],Q[:,17],z)
   corners=ens(M,f).reshape(4,-1)
   p=(weights*corners).sum(0)
   totals[k,1,start:start+len(d)]=(weights*shift(corners)).sum(0)
   assert np.isfinite(p).all()
   totals[k,0,start:start+len(d)]=p
 return totals,T


M=load()
g=pd.read_pickle('land/jp.pkl')
v=pd.concat([pd.read_csv(p,usecols=['i','j']) for p in Path('env').glob('*.csv')]).drop_duplicates()
g=g.merge(v,on=['i','j'])
d=g[['i','j']].copy()
chunks=[event(g,M,k) for k in range(18)]
T=pd.DatetimeIndex(np.concatenate([t.values for x,t in chunks]))
X=np.concatenate([x for x,t in chunks])
assert T.is_unique
for w,label in enumerate(['nov-apr','may-oct']):
 for j,variant in enumerate(['uncorrected','corrected']):
  with rasterio.open(f'realfog-japan-v1.0/RealFog_Japan_{label}_{variant}_500m.tif') as src:
   for band,h in enumerate(hours,1):
    idx=(T.hour==h)&(T.month.isin(range(5,11))==w)
    assert idx.sum()==90
    vals=X[idx,j].mean(0)
    arr=src.read(band)[g.i.values,g.j.values]/10000
    assert abs(arr-vals).max()<.000051
    d[f'{"cf" if j else "f"}{w}_{h}']=vals
print('release check',len(g),'cells x 24 bands')
def interp(q,lat,lon):
 y,x=(q['la'][0]-lat)*4,(lon-q['lo'][0])*4
 i,j=np.floor(y).astype(int),np.floor(x).astype(int)
 assert i.min()>=0 and j.min()>=0 and i.max()+1<len(q['la']) and j.max()+1<len(q['lo'])
 a,b=y-i,x-j
 v=q['x']
 return sum(v[:,:,r,c]*w for r,c,w in [(i,j,(1-a)*(1-b)),(i,j+1,(1-a)*b),(i+1,j,a*(1-b)),(i+1,j+1,a*b)])

D=pd.concat([pd.read_csv(x) for x in Path('env').glob('*.csv')]).drop_duplicates('fine')
D=D.merge(d,on=['i','j'],validate='many_to_one')
D=D.merge(pd.read_pickle('hydro.pkl'),on='fine',validate='one_to_one',how='left')
assert D[['stream','seep']].notna().all().all()
lookup=pd.MultiIndex.from_frame(g[['i','j']]).get_indexer(pd.MultiIndex.from_frame(D[['i','j']]))
assert (lookup>=0).all()
from wetlightbudget import multi
yp=[];times=[]
weather=np.empty((26640,7,len(D)),np.float32)
pos=0
for folder,k,part in [('multi',k,k+37) for k in range(37)]+[('year',k,k+18) for k in range(19)]:
 pp,tt=event(g,M,part)
 with np.load(f'{folder}/n{k}.npz') as q:
  qtime=pd.DatetimeIndex(q['t'])+pd.Timedelta(hours=9)
  assert (qtime[18::24]==tt).all()
  times.extend(qtime)
  x=interp(q,D.lat.values,D.lon.values)
  weather[pos:pos+len(x),:x.shape[1]]=x
  pos+=len(x)
  yp.append(pp[:,:2,:][:,:,lookup])
 print('joined',folder,k,pos)
nt=pd.DatetimeIndex(times)
assert pos==len(weather) and nt.equals(pd.date_range('2021-10-25',periods=26640,freq='h').as_unit(nt.unit))
pos=730*24
for k in range(35):
 with np.load(f'multi/w{k}.npz') as q:
  t=pd.DatetimeIndex(q['t'])+pd.Timedelta(hours=9)
  assert (nt[pos:pos+len(t)]==t).all()
  weather[pos:pos+len(t),5:]=interp(q,D.lat.values,D.lon.values)
  pos+=len(t)
assert pos==len(weather) and np.isfinite(weather).all() and weather[:,0].min()>180
weather=weather.reshape(1110,24,7,-1)
prob=np.concatenate(yp,axis=0)
assert prob.shape==(1110,2,len(D)) and np.isfinite(prob).all()
assert (prob[:,1]+1e-6>=prob[:,0]).all()
r=[]
for i in range(0,len(D),48):
 sl=slice(i,i+48)
 variants=[]
 for j,prefix in enumerate(['','jp']):
  E=multi(D.iloc[sl],weather[:,:,:,sl],nt,prob[:,j,sl])
  E['p18']=prob[7:-7,j,sl].mean(0)
  variants.append(E.add_prefix(prefix))
 r.append(pd.concat(variants,axis=1))
 print('paired budgets',i)
E=pd.concat(r)
assert np.isfinite(E.values).all()
E.describe().T.to_csv(out/'exposure.csv')
pd.concat([D[['fine']+list(d.columns[2:])],E],axis=1).to_pickle('sites.pkl')
