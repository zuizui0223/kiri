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
   totals[k,0,start:start+len(d)]=p
   if t.hour==18:
    dry=(weights*ens(M4,f).reshape(4,-1)).sum(0)
    totals[k,1,start:start+len(d)]=dry
 return totals,T

M4=joblib.load('f4/dry.joblib')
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

def longest(mask):
 run=np.zeros_like(mask[:,0],int);best=run.copy()
 for k in range(mask.shape[1]):
  run=np.where(mask[:,k],run+1,0)
  best=np.maximum(best,run)
 return best
def rh(temp,dew):
 def es(t):return np.exp(17.27*t/(237.3+t))
 return 100*es(dew)/es(temp)
def interp(q,lat,lon):
 y,x=(q['la'][0]-lat)*4,(lon-q['lo'][0])*4
 i,j=np.floor(y).astype(int),np.floor(x).astype(int)
 assert i.min()>=0 and j.min()>=0 and i.max()+1<len(q['la']) and j.max()+1<len(q['lo'])
 a,b=y-i,x-j
 v=q['x']
 return sum(v[:,:,r,c]*w for r,c,w in [(i,j,(1-a)*(1-b)),(i,j+1,(1-a)*b),(i+1,j,a*(1-b)),(i+1,j+1,a*b)])
sta=pd.read_pickle(one('p2','st.pkl'))
sta=sta[sta.CTRY=='JA'].copy()
A=[];B=[];times=[]
for k in range(9):
 q=np.load(one('night',f'n{k}.npz'))
 times.extend(q['t'])
 A.append(interp(q,g.la.values,g.lo.values))
 B.append(interp(q,sta.lat.values,sta.lon.values))
nt=pd.DatetimeIndex(times)+pd.Timedelta(hours=9)
ts=T[T.hour==18].sort_values()
ix=nt.get_indexer(pd.DatetimeIndex([t+pd.Timedelta(hours=h) for t in ts for h in range(12)]))
assert nt.is_unique and len(nt)==2160 and ix.min()>=0
def weather(parts):
 u=np.concatenate(parts)[ix].reshape(180,12,3,-1)
 return rh(u[:,1:,0]-273.15,u[:,1:,1]-273.15),u[:,:,2]*1000
R,rain=weather(A)
assert np.isfinite(R).all()
dry=X[T.get_indexer(ts),1]
fog=X[T.get_indexer(ts),0]
assert np.isfinite(dry).all()
nights={'dry':dry,'masked':fog*(rain[:,0]<.1),'rainfree':dry*(rain[:,0]<.1),'humid':longest(R>=90),'h85':longest(R>=85),'h95':longest(R>=95),'noRainHours':longest((R>=90)&(rain[:,1:]<.1)),'total':(R>=90).sum(1),'capped':np.minimum(dry,fog)}
for w in (0,1):
 k=ts.month.isin(range(5,11))==w
 assert k.sum()==90
 for name,x in nights.items():d[name+str(w)]=x[k].mean(0)
print('sites',len(d),'dry model > all model',float((dry>fog).mean()))
d.to_pickle('sites.pkl')
d[[s+str(w) for s in nights for w in [0,1]]].describe().T.to_csv(out/'exposure.csv')
# Check concurrent humidity against full hourly records; no imputation.
u=pd.read_pickle(one('jp','obs.pkl'))
u=u[u.tt.between(-40,50)&u.td.between(-60,45)&(u.td<=u.tt+.3)].copy()
u['s']=u.s.astype(str)
u['rh']=rh(u.tt,u.td)
u['t']=u.t+pd.Timedelta(hours=9)
u=u.drop_duplicates(['s','t']).pivot(index='t',columns='s',values='rh')
H=u.reindex(index=nt[ix],columns=sta.s.astype(str)).values.reshape(180,12,-1)[:,1:]
a=longest(H>=90);b=longest(weather(B)[0]>=90)
v=np.isfinite(H).all(1)
rows=[]
for j,s in enumerate(sta.s):
 k=v[:,j]
 if k.sum()<5:continue
 x,y=a[k,j],b[k,j]
 rows.append(dict(s=s,n=len(x),observed=x.mean(),predicted=y.mean(),mae=abs(x-y).mean(),correlation=pd.Series(x).corr(pd.Series(y))))
print(pd.DataFrame(rows).round(3).to_string(index=False))
pd.DataFrame(rows).to_csv(out/'night_check.csv',index=False)
