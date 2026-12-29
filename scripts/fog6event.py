from fog6map import *
def event(G,M,part):
 X,T=data(part,'box')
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
   p=(weights*ens(M,f).reshape(4,-1)).sum(0)
   assert np.isfinite(p).all()
   def mean(v):return (weights*v.reshape(4,-1)).sum(0)
   def es(v):return .6108*np.exp(17.27*v/(237.3+v))
   u=mean(met['e_t2m'])-273.15
   td=mean(met['e_d2m'])-273.15
   totals[k,:,start:start+len(d)]=np.stack([p,u,np.maximum(es(u)-es(td),0)])
  print('computed',part,start+len(d),'of',len(G),flush=True)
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
for w in [0,1]:
 for h in hours:
  d[f'f{w}_{h}']=X[(T.hour==h)&(T.month.isin(range(5,11))==w),0].mean(0)
idx=(T.hour==18)&T.month.isin(range(5,11))
ts=T[idx]
assert len(ts)==90
fog=X[idx,0]
def at(h):
 ix=T.get_indexer(ts+pd.Timedelta(hours=h-18))
 assert (ix>=0).all()
 return X[ix]
mid=(at(12)+at(15))/2
temp,vpd=mid[:,1],mid[:,2]
assert temp.shape==vpd.shape==fog.shape==(90,len(g))
high=np.zeros_like(temp,dtype=bool)
for m in range(5,11):
 k=ts.month==m
 high[k]=(temp[k]>=np.quantile(temp[k],.75,axis=0))&(vpd[k]>=np.quantile(vpd[k],.75,axis=0))
assert high.sum(0).min()>0
# Actual coincidence minus expected under all within-month date permutations.
def center(x):
 r=x.astype(float).copy()
 for m in range(5,11):
  k=ts.month==m
  r[k]-=r[k].mean(0)
 return r
d['hotShare']=high.mean(0)
d['warmT']=temp.mean(0)
d['warmV']=vpd.mean(0)
d['stressNight']=(high*at(21)[:,2]).mean(0)
d['sameDay']=(center(high)*center(fog)).mean(0)
d['relief']=(center(high)*center(fog)*np.maximum(vpd-at(21)[:,2],0)).mean(0)
d['joint']=(high*fog).mean(0)
d['seasonOnly']=d.joint-d.sameDay
assert np.isfinite(d.values).all()
d.to_pickle('sites.pkl')
d[['hotShare','joint','seasonOnly','sameDay','relief']].describe().to_csv(out/'event_summary.csv')
