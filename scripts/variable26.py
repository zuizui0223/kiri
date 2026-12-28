"""Diagnose saturation potential, not a closed energy budget. No outcome fitting."""
import numpy as np,pandas as pd, rasterio
from pathlib import Path
from sklearn.metrics import average_precision_score,roc_auc_score
out=Path('out');out.mkdir(exist_ok=True)
s=pd.read_csv("ext/sites.csv").merge(pd.read_csv("airport/meta.csv")[["station","lat","lon"]],on="station").set_index("station")
w=pd.read_csv("thermal/data.csv.gz",dtype=str)
w=w[w.station.isin(s.index)].drop_duplicates(["station","valid"],keep="last")
w["time"]=pd.to_datetime(w.valid)+pd.Timedelta(hours=9)
w=w.set_index(['station','time']).reindex(pd.MultiIndex.from_product([s.index,pd.date_range('2026-04-30','2026-10-31 23:00',freq='h')],names=['station','time'])).reset_index()
for c in ['tmpc','dwpc','drct','sknt','alti']:w[c]=pd.to_numeric(w[c],errors='coerce')
w['sknt']=w.sknt.where(w.drct.notna(),0)
w['drct']=w.drct.fillna(0)
w['complete']=w[['tmpc','dwpc','sknt','drct']].notna().all(axis=1)
print('weather coverage',w[w.time.dt.hour.isin([9,15])].complete.mean())
w['temperature_2m']=w.tmpc
w['dew_point_2m']=w.dwpc
w['surface_pressure']=w.alti.fillna(29.92)*33.8639*np.exp(-w.station.map(s.elev)/8434)
w['wind_direction_10m']=w.drct
w['wind_speed_10m']=w.sknt*.514444
phi=np.deg2rad(w.station.map(s.lat))
decl=.409*np.sin(2*np.pi*(w.time.dt.day_of_year-81)/365)
angle=np.deg2rad(15*(w.time.dt.hour-12)+w.station.map(s.lon)-135)
w['shortwave_radiation']=800*np.maximum(0,np.sin(phi)*np.sin(decl)+np.cos(phi)*np.cos(decl)*np.cos(angle))
d=pd.read_csv('dem/terrain.csv')
z=d.pivot_table(index=['station','az'],columns='dist',values='z')
w['az']=(np.round(w.wind_direction_10m/15)*15)%360
w=w.join(z,on=['station','az']).join(s.elev,on='station')
assert w.loc[w.complete,[1,3,6,12,'temperature_2m','dew_point_2m','shortwave_radiation','surface_pressure']].notna().all().all()
T=w.temperature_2m
Td=w.dew_point_2m
U=w.wind_speed_10m
def q(t):
 e=6.112*np.exp(17.67*t/(t+243.5))
 return 622*e/(w.surface_pressure-.378*e)
def lag(a,h=1):return a.groupby(w.station).shift(h)
def decay(a):
 return a.groupby(w.station).transform(lambda v:v.ewm(halflife=2,adjust=False).mean())
# Vertical displacement over up to one hour, with attenuation for barriers.
rise=np.clip(w.elev-w[12],-1500,1500)*np.clip(U*3.6/12,0,1)
barrier=(w[[1,3,6]].max(axis=1)-np.maximum(w.elev,w[12])).clip(lower=0)
lift=rise.clip(lower=0)*np.exp(-barrier/500)+rise.clip(upper=0)
# Water deficit in g/kg. Lift lowers T-Td by ~8 K/km. Partition recent change
# between moistening and thermal cooling at ambient pressure.
deficit=(q(T)-q(Td)).clip(lower=0)
cool=(q(lag(T,3))-q(T)).fillna(0)
wet=(q(Td)-q(lag(Td,3))).fillna(0)
terrain=q(T)-q(T-.008*lift)
sun=w.shortwave_radiation.clip(lower=0)/800
def potential(a,solar):
 return decay(1/(1+np.exp(np.clip((a-2.)/1.5,-40,40)))*np.exp(-.4*solar))
w['sat']=potential(deficit,0)
w['lift']=potential(deficit-terrain,0)
w['energy']=potential(deficit-.25*(cool+wet),sun)
w['physics']=potential(deficit-terrain-.25*(cool+wet),sun)
w['hour']=w.time.dt.hour
w['day']=w.time.dt.date
w=w[w.hour.isin([9,15]) & (w.time.dt.month>=5)].copy()
w['lcl']=125*(w.temperature_2m-w.dew_point_2m).clip(lower=0)
w['contact']=np.exp(-(w.lcl-lift.loc[w.index]).clip(lower=0)/125)
w['fog']=w.contact*w.physics
a=pd.read_csv('airport/data.csv.gz',dtype=str)
a=a[a.station.isin(s.index)].drop_duplicates(['station','valid'],keep='last').copy()
a['time']=pd.to_datetime(a.valid)+pd.Timedelta(hours=9)
a=a.merge(w,on=['station','time'],validate='1:1')
a['month']=a.time.dt.month


for label,cap,codes in [('primary',2000,[1.5,3.5,6,8])]:
 clear=a.metar.str.contains(r'\b(?:CAVOK|SKC|NCD|CLR|NSC)\b',na=False)
 v=np.where(clear,0.,np.nan)
 for i in range(1,5):
  c=a['skyc'+str(i)].map(dict(zip(['FEW','SCT','BKN','OVC'],codes)))
  height=pd.to_numeric(a['skyl'+str(i)],errors='coerce')*.3048
  v=np.fmax(v,np.where(c.notna()&height.notna(),np.where(height<=cap,c/8,0.),np.nan))
 a['y']=v
 pair=a.pivot(index=['station','month','day'],columns='hour',values='y')[[9,15]].dropna()

g=pair.groupby(level=['station','month'])
monthly=g.mean()[g.size()>=15]
y=monthly.groupby(level='station').mean().reindex(s.index).values
assert np.allclose(y,s[['9','15']].values)
raw=a[a.complete].copy()
a=a.set_index(['station','month','day']).loc[pair.index].reset_index()
a=a[a.groupby(['station','day']).complete.transform('all')]
assert a.groupby(['station','month']).size().shape[0]==366
y=a.groupby(['station','month','hour']).y.mean().groupby(['station','hour']).mean().unstack().reindex(s.index).values
print('observed pairs',len(a)//2,'min per month',a.groupby(['station','month']).size().min()/2)
M=s.v17.to_numpy()[:,None]
def anchor(p):
 delta=np.clip((p[:,1]-p[:,0])/2,-np.minimum(M,1-M).ravel(),np.minimum(M,1-M).ravel())
 b=M+np.c_[-delta,delta]
 assert np.allclose(b.mean(1),M[:,0]) and b.min()>=0 and b.max()<=1
 return b
models={'V17':np.repeat(M,2,1),'satellite':anchor(s[['am','pm']].values)}
with rasterio.open('v18/kiri_slope_cloud_500m_total_morning_afternoon.tif') as r:
 v=[]
 for lon,lat in zip(s.lon,s.lat):
  i,j=r.index(lon,lat)
  v.append([r.read(r.descriptions.index('total_'+k)+1,window=((i-1,i+2),(j-1,j+2)),masked=True).mean()*1e-4 for k in ('0900','1500')])
 models['V18']=np.array(v)
 assert np.isfinite(models['V18']).all()
for col in ['sat','lift','energy','physics']:
 p=a.groupby(['station','month','hour'])[col].mean().groupby(['station','hour']).mean().unstack().reindex(s.index).values
 models[col]=anchor(p)

# Exploratory ablation. Use only the scale of the satellite contrast.
sd=np.diff(models['satellite'],axis=1).ravel()
pdiff=np.diff(models['physics'],axis=1).ravel()
scale=np.sqrt(np.mean(sd**2)/np.mean(pdiff**2))
print('scale',scale)
for name,delta in [('scaled',pdiff*scale),('direction',abs(sd)*np.sign(pdiff)),('blend',.5*(sd+pdiff*scale))]:
 models[name]=anchor(np.c_[-delta/2,delta/2])
def rho(x,b):
 return pd.Series(x).rank().corr(pd.Series(b).rank())
rows=[];detail=[]
for k,p in models.items():
 e=100*abs(p-y)
 r=[]
 for area,i in s.groupby('massif').indices.items():
  if area=='outside' or len(i)<3:continue
  rr=[rho(p[i,j],y[i,j]) for j in range(2)]
  r.append(rr)
  detail.append(dict(model=k,area=area,n=len(i),mae=e[i].mean(),rho=np.mean(rr),am=rr[0],pm=rr[1]))
 rows.append(dict(model=k,n=len(s),mae=e.mean(),am=e[:,0].mean(),pm=e[:,1].mean(),rho=np.mean(r),areas=len(r),contrast_mae=100*abs((p[:,1]-p[:,0])-(y[:,1]-y[:,0])).mean(),mean_shift=100*abs(p.mean(1)-M[:,0]).max()))
pd.DataFrame(detail).to_csv(out/'ranges.csv',index=False)
pd.DataFrame(rows).to_csv(out/'cloud.csv',index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
vis=pd.to_numeric(raw.vsby,errors='coerce')*1609.344
fg=raw.metar.str.contains(r'\bFG\b',na=False)
fog=[]
for target,mask,Y in [('FG',vis.notna(),fg&(vis<1000)),('visibility',vis.notna(),vis<1000)]:
 for col in ['sat','contact','physics','fog']:
  x=raw.loc[mask,col];b=Y[mask].astype(int)
  if b.nunique()<2:continue
  fog.append(dict(target=target,model=col,n=len(x),events=b.sum(),sites=raw.loc[mask&Y,'station'].nunique(),auc=roc_auc_score(b,x),ap=average_precision_score(b,x)))
pd.DataFrame(fog).to_csv(out/'fog.csv',index=False)
print(pd.DataFrame(fog))
