from pathlib import Path
import numpy as np,pandas as pd
out=Path('results');out.mkdir(exist_ok=True)
p=pd.read_csv('lag/pairs.csv');w=pd.read_csv('lag/wind.csv',parse_dates=['utc'])
assert len(p)==213 and w.utc.nunique()==347
rec={};keys={}
for path in sorted(Path('out').glob('*.npz')):
 f=np.load(path);t=pd.to_datetime(path.stem,format='%Y%m%d%H%M')
 pixels=f['pixels'];rec[t]=f['h'];keys[t]=str(f['key'])
pd.Series(keys).to_csv(out/'sources.csv')
rows=[]
for r in w.itertuples():
 q=p[p.site==r.id];speed=np.hypot(r.u250,r.v250)
 if speed<2 or r.utc not in rec:continue
 c=(r.u250*q.dx+r.v250*q.dy)/speed;q=q[c.abs()>=.70710678].copy()
 if q.empty:continue
 q['travel']=q.distance/(60*speed*c.loc[q.index].abs());q['utc']=r.utc;q['date']=(r.utc+pd.Timedelta(hours=8)).date();q['block']=r.blockM15;q['dry']=r.rain==0
 for m in range(0,60,10):
  t=r.utc+pd.Timedelta(minutes=m)
  if t not in rec:continue
  h=rec[t];a=h[np.searchsorted(pixels,q.a)];b=h[np.searchsorted(pixels,q.b)]
  q['u'+str(m)]=np.where(c.loc[q.index]>0,a,b);q['d'+str(m)]=np.where(c.loc[q.index]>0,b,a)
 q['forward']=c.loc[q.index]>0
 rows.append(q)
d=pd.concat(rows,ignore_index=True)
d.to_csv(out/'heights.csv.gz',index=False)
print('scenes',len(rec),'pair times',len(d))
rng=np.random.default_rng(57);stats=[]
for ceiling in [3000,2000]:
 low=lambda v:v.between(0,ceiling)
 u=low(d.u0);v=low(d.d0);one=u!=v
 for m in [10,20,30,40,50,0]:
  z=d.travel.between(5,55) if not m else d.travel.gt(0)
  ix=np.full(len(d),m//10) if m else np.clip(np.floor(d.travel/10+.5).astype(int).values,1,5)
  def after(k):return pd.Series(d[[k+str(i) for i in range(0,60,10)]].values[np.arange(len(d)),ix])
  x,y=after('u'),after('d')
  g=d[one&z&x.notna()&y.notna()].copy()
  g['up']=u.loc[g.index].astype(int)
  g['arrival']=np.where(g.up,low(y[g.index]),low(x[g.index])).astype(int)
  g['loss']=1-np.where(g.up,low(x[g.index]),low(y[g.index])).astype(int)
  g['swap']=g.arrival*g.loss
  for site,h in [('total',g),*g.groupby('site')]:
   for group,b in [('all',h),('open',h[h.block==0]),('blocked',h[h.block==1]),('dry',h[h.dry]),('2025',h[h.utc.dt.year==2025]),('2026',h[h.utc.dt.year==2026])]:
    if b.up.nunique()<2:continue
    j,idx=np.unique(b.date,return_inverse=True);n=len(j)
    W=rng.multinomial(n,np.ones(n)/n,2000).astype(float)
    for metric in ['arrival','loss','swap']:
     def boot(up):
      a=b.up.values==up;den=np.bincount(idx[a],minlength=n);num=np.bincount(idx[a],weights=b[metric].values[a],minlength=n)
      with np.errstate(invalid='ignore',divide='ignore'):return a.sum(),num.sum()/a.sum(),(W@num)/(W@den)
     A,f,F=boot(1);B,r,R=boot(0)
     l,h1=np.nanquantile(F-R,[.025,.975])
     stats.append([ceiling,m,site,group,metric,n,A,B,f,r,f-r,l,h1])
s=pd.DataFrame(stats,columns='top minutes site group metric days n_up n_down upstream_first downstream_first difference lo hi'.split())
s.to_csv(out/'summary.csv',index=False)
print(s[(s.top==3000)&(s.site==467530)&(s.group=='all')&(s.metric=='arrival')].round(4).to_string(index=False))
