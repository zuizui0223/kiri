import pandas as pd,numpy as np,os,glob
from scipy.special import expit
from scipy.stats import spearmanr
from pathlib import Path
os.makedirs('out',exist_ok=True)
def solar_elevation(t: pd.Timestamp, lon, lat):
    g = 2 * np.pi / 365 * (t.day_of_year - 1 + (t.hour + t.minute / 60 - 12) / 24)
    eq = 229.18 * (.000075 + .001868 * np.cos(g) - .032077 * np.sin(g) - .014615 * np.cos(2 * g) - .040849 * np.sin(2 * g))
    dec = (.006918 - .399912 * np.cos(g) + .070257 * np.sin(g) - .006758 * np.cos(2 * g) + .000907 * np.sin(2 * g)
           - .002697 * np.cos(3 * g) + .00148 * np.sin(3 * g))
    ha = np.deg2rad((t.hour * 60 + t.minute + eq + 4 * np.asarray(lon)) / 4 - 180)
    p = np.deg2rad(np.asarray(lat))
    return np.rad2deg(np.arcsin(np.clip(np.sin(p) * np.sin(dec) + np.cos(p) * np.cos(dec) * np.cos(ha), -1, 1)))



sites=[47751,47894,47821]
files=sorted(Path('raw').glob('47???_198?.csv'))
frames=[]
for path in files:
 code=int(path.name[:5])
 if code not in sites:continue
 df=pd.read_csv(path,dtype=str)
 print('META',code,path.name,df[['LATITUDE','LONGITUDE','ELEVATION']].iloc[0].tolist(),df.DATE.str[11:13].value_counts().to_dict(),df.MW1.str[:2].value_counts().head().to_dict())
 v=df.VIS.str.split(',',expand=True)
 vis=pd.to_numeric(v[0],errors='coerce')
 d=pd.to_datetime(df.DATE).dt.floor('h')
 mw=df.get('MW1',pd.Series('',index=df.index)).str[:2]
 fg=mw.isin([str(k) for k in range(42,50)])|df.get('REM',pd.Series('',index=df.index)).fillna('').str.contains(r'\b(?:FZ)?FG\b')
 def temp(name):
  p=df[name].str.split(',',expand=True)
  z=pd.to_numeric(p[0],errors='coerce')/10
  return z.where(z.between(-90,60)&p[1].isin(list('01459')))
 dep=temp('TMP')-temp('DEW')
 rem=df.get('REM',pd.Series('',index=df.index)).fillna('')
 rain=rem.str.contains(r'\b[-+]?(?:SH|TS|FZ)?(?:RA|DZ|SN|PL|GR|GS|SG)\b')|pd.to_numeric(mw,errors='coerce').between(50,99)
 for key in ['AA1','AA2','AA3','AA4']:
  if key in df:
   parts=df[key].str.split(',',expand=True)
   if 1 in parts:rain |= (parts[0]=='01')&pd.to_numeric(parts[1],errors='coerce').between(1,9998)

 ok=v[1].isin(list('01459')) & vis.between(0,999998)
 t=pd.DataFrame(dict(code=code,time=d,vis=vis,fg=fg,dep=dep,rain=rain,wx=pd.to_numeric(mw,errors='coerce').between(0,99)))[ok]
 frames.append(t)
if frames:
 a=pd.concat(frames).groupby(['code','time']).agg({'vis':'median','fg':'max','dep':'median','rain':'max','wx':'max'}).reset_index()
 a['hour']=(a.time.dt.hour+9)%24
 a['sun']=[solar_elevation(t,x,y)>0 for t,x,y in zip(a.time,a.code.map({47751:136.4133,47894:134.0967,47821:131.0733}),a.code.map({47751:35.4183,47894:33.8533,47821:32.88}))]
 a=a[a.sun].copy()
 a['year']=(a.time+pd.Timedelta(hours=9)).dt.year
 a['fog']=(a.vis<1000)&a.fg
 a['dry']=~a.rain
 a['low']=a.vis<1000
 a.to_csv('out/day.csv',index=False)
 print('OBS',a.groupby(['code','hour']).agg(n=('fog','size'),wx=('wx','sum'),dep=('dep','count'),rain=('rain','sum'),fog=('fog','sum'),low=('low','sum')).to_string())
 for k in ['annual','hour']:
  z=pd.read_csv('raw/'+k+'.csv',keep_default_na=False)
  if k=='annual':
   print('ANNUAL');print(z.to_csv(index=False));print('ENDANNUAL')
  else:print('JMA',len(z),z.vis.ne('').sum(),z.wx.ne('').sum())
 sets=[]
 def add(name,g):
  if g.code.nunique()!=3:return
  x=g.groupby('code').agg(n=('fog','size'),events=('fog','sum'),low=('low','sum')).reset_index()
  sets.append(x.assign(panel=name))
 def paired(g):return g[g.groupby('time').code.transform('size')==3]
 for tag,g in [('all',a),('dry',a[a.dry]),('wx',a[a.dry&a.wx]),('fixed',a[a.dry&a.dep.notna()])]:
  add(tag,g);add(tag+'_paired',paired(g))
  if tag=='fixed':
   for y,u in g.groupby('year'):add(str(y),u);add(str(y)+'_paired',paired(u))
   for h,u in g.groupby('hour'):add('h'+str(h),u)
   for m,u in g.groupby(g.time.dt.strftime('%Y-%m')):add('month'+m,u)
 counts=pd.concat(sets,ignore_index=True)
 print('COUNTS');print(counts.to_csv(index=False));print('ENDCOUNTS')
else:counts=pd.read_csv('results/peak_counts.csv')
model=Path('results/peak_models.csv')
b=pd.read_csv(model if model.exists() else 'model/models.csv').set_index('code')
print('MODEL');print(b.to_csv());print('ENDMODEL')
rows=[]
for tag,x in counts.groupby('panel'):
 if tag.startswith('month'):continue
 q=b.loc[sites].join(x.set_index('code'))
 for metric in ['events','low']:
  y=(q[metric]/q.n).values*100
  base=q.cif_day.values*100
  pred=base.copy()
  pred[q.sat.values.argsort()]=np.sort(base)
  assert abs(base.mean()-pred.mean())<1e-10
  rows.append([tag,metric,int(q.n.min()),*y,np.std(base-y),np.std(pred-y),spearmanr(base,y).statistic,spearmanr(pred,y).statistic])
out=pd.DataFrame(rows,columns='panel metric min_n ibuki tsurugi aso rmse0 rmse1 rho0 rho1'.split())
print('SCORES');print(out.to_csv(index=False,float_format='%.9g'));print('ENDSCORES')
out.to_csv('out/scores.csv',index=False)
if model.exists():
 pd.testing.assert_frame_equal(out,pd.read_csv('results/peak_scores.csv'),atol=1e-6,rtol=1e-6)
 print('VERIFIED',len(out))

annual_path=Path('results/peak_annual.csv')
annual=pd.read_csv(annual_path if annual_path.exists() else 'raw/annual.csv')
annual=annual[annual.code.isin(sites)&annual.year.between(1983,1985)].copy()
annual['days']=pd.to_numeric(annual.days,errors='raise')
assert len(annual)==9
print('DAYS',annual.groupby('code').days.mean().to_dict())
ok=b[(b.h30-b.z).abs()<=100]
print('STRICT',ok.index.tolist(),ok.cif_day.sort_values().index.tolist(),ok.sat.sort_values().index.tolist())
mm=counts[counts.panel.str.startswith('month')]
if len(mm)==108:
 n=mm.pivot(index='panel',columns='code',values='n')[sites].values
 f=mm.pivot(index='panel',columns='code',values='events')[sites].values
 pick=np.random.default_rng(77).integers(0,36,(10000,36))
 freq=100*f[pick].sum(1)/n[pick].sum(1)
 base=b.loc[sites].cif_day.values*100
 pred=base.copy()
 pred[b.loc[sites].sat.values.argsort()]=np.sort(base)
 change=(freq-pred).std(axis=1)-(freq-base).std(axis=1)
 print('MONTH_ONLY',np.quantile(change,[.025,.975]),np.mean(np.all(np.diff(freq,axis=1)<0,axis=1)))
