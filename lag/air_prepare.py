from pathlib import Path
import numpy as np,pandas as pd,base64,zlib,re
root=Path('thermo')
a,b=pd.read_csv(root/'ab.csv').iloc[90:138,1:3].astype(float).values.T
obs=pd.read_csv('metar/all.csv',parse_dates=['valid']).dropna()
stations=pd.read_csv('asia/catalog.csv').set_index('ICAO')
times=pd.to_datetime(pd.read_csv(root/'joined.csv').utc.unique()).sort_values()
rows=[]
for site,q in obs.groupby('station'):
 s=stations.loc[site]
 q=q.copy();q['utc']=q.valid.dt.round('h');q['offset']=(q.valid-q.utc).dt.total_seconds()/60
 q=q[q.utc.isin(times)&q.offset.abs().le(10)].sort_values('offset',key=lambda x:x.abs()).drop_duplicates('utc')
 for r in q.itertuples():
  report=re.split(r'\s(?:RMK|TEMPO|BECMG|NOSIG|PROB\d+|FM\d+)\b',r.metar)[0]
  sky=re.findall(r'\b(FEW|SCT|BKN|OVC)(\d{3})(?:CB|TCU|///)?\b',report)
  if re.search(r'\bVV|(?:FEW|SCT|BKN|OVC)///',report):continue
  clear=bool(re.search(r'\b(?:CAVOK|NSC|SKC|NCD|CLR)\b',report))
  if not (sky or clear):continue
  base=min([int(x)*30.48 for k,x in sky],default=np.nan)
  ceiling=min([int(x)*30.48 for k,x in sky if k in ('BKN','OVC')],default=np.nan)
  rows.append([site,r.utc,r.offset,s.LAT,s.LON,s['ELEV(M)'],base,ceiling,clear,report])
d=pd.DataFrame(rows,columns='site utc offset lat lon z observed ceiling clear report'.split())
d.to_csv('metar/matched.csv',index=False)
d=d.drop(columns='report')
grid=np.arange(-2000,6501,100)
profiles=np.zeros((len(d),3,len(grid)),dtype='u1')
for t,g in d.groupby('utc'):
 p0=np.load(t.strftime('scenes/S%Y%m%d%H.npz'))
 k=pd.Timestamp(t).strftime('E%Y%m%d%H.npz')
 v=np.load(root/'matched'/k);e=np.load(root/'heights'/k)
 assert np.array_equal(v['ids'],e['ids'])
 H,C=e['v'];H=H/9.80665;T,Q,R=v['v']
 half=a[:,None]+b[:,None]*v['ps']
 P=(half[:-1]+half[1:])/200
 for j,r in g.iterrows():
  x,y=4*r.lon,4*(r.lat+90)
  ix=np.searchsorted(v['ids'],[int(y+dy)*1440+int(x+dx) for dy in (0,1) for dx in (0,1)])
  assert np.array_equal(v["ids"][ix],[int(y+dy)*1440+int(x+dx) for dy in (0,1) for dx in (0,1)])
  dist=111.2*np.hypot(p0["Latitude0"]-r.lat,(p0["Longitude0"]-r.lon)*np.cos(np.radians(r.lat)))
  near=np.nanargmin(dist);d.loc[j,"km"]=dist.flat[near];d.loc[j,"cth"]=p0["CldTopHght0"].flat[near]
  w=np.outer([1-y%1,y%1],[1-x%1,x%1]).ravel()
  z=grid+r.z
  def at(var):
   return np.stack([np.interp(z,H[::-1,i],var[::-1,i]) for i in ix])
  valid=(z>=H[-1,ix,None])&(z<=H[0,ix,None])
  support=w@valid
  def avg(var):return ((w[:,None]*valid)*at(var)).sum(0)/np.maximum(1e-9,support)
  temp=avg(T)-273.15;q=avg(Q);p=avg(P)
  rh=100*p*q/(.622+.378*q)/(6.112*np.exp(17.67*temp/(temp+243.5)))
  profiles[j]=np.rint(np.stack([rh.clip(0,120),avg(C).clip(0,1)*200,support*100])).astype('u1')
  k0=np.flatnonzero((grid>=0)&(support>=.25))[0]
  d.loc[j,'first']=grid[k0]
  u=np.log(max(.01,rh[k0])/100)+17.67*temp[k0]/(temp[k0]+243.5)
  d.loc[j,'lcl']=grid[k0]+125*max(0,temp[k0]-243.5*u/(17.67-u))
print(d.groupby('site').agg({'km':'max','first':'median','observed':'count','utc':'size'}))
assert d.km.max()<3
for k,raw in [('obs',d.to_csv(index=False,float_format='%.7f').encode()),('profiles',profiles.tobytes())]:
 text=base64.b64encode(zlib.compress(raw,9)).decode()
 for i in range(3):Path('lag/airport_'+k+str(i)+'.txt').write_text(text[i::3]+'\n')
