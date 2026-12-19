import pandas as pd,numpy as np,os,glob
os.makedirs('out',exist_ok=True)
import sys
year=sys.argv[1]
d=pd.read_csv('in'+year+'/obs.csv.gz',parse_dates=['utc'])
d=d[d.utc.dt.hour.isin([0,6,12,18])&d.fog.notna()].reset_index(drop=True)
paths={os.path.basename(p)[:10]:p for p in glob.glob('env'+year+'/**/*.npz',recursive=True)}
assert len(paths)==(1464 if year=="24" else 1460),len(paths)
d=d[d.utc.dt.strftime('%Y%m%d%H').isin(paths)].copy().reset_index(drop=True)
for t,g in d.groupby('utc'):
 with np.load(paths[t.strftime('%Y%m%d%H')]) as p:
  v=p['data'][:,np.abs(p['y'][:,None]-g.lat.values).argmin(0),np.abs(p['x'][:,None]-g.lon.values).argmin(0)]
  d.loc[g.index,['T','Td','u','v','blh','ps','lcc','T975','gp']]=v.T
d['angle']=np.rint(np.degrees(np.arctan2(d.v,d.u))).astype(int)%360
d=d.merge(pd.read_csv('terrain/terrain.csv.gz'),on=['station','angle'],validate='many_to_one',how='left')
print('missing terrain',d[d.z.isna()].station.unique())
if year=='25':d=d.dropna(subset=['z']).copy()
assert d[['T','Td','lcc','bowl','rise','sea']].notna().all().all()
d['speed']=np.hypot(d.u,d.v)
d['dep']=d['T']-d.Td
d['inv']=np.where((d.ps>97500)&(d.gp/9.80665>d.z),d.T975-d['T'],np.nan)
t=pd.to_datetime(d.utc,utc=True).dt.tz_convert('Asia/Tokyo')
d['hour']=t.dt.hour
d['date']=t.dt.strftime('%Y-%m-%d')
d['month']=t.dt.month
d['period']=np.where(d.hour.between(6,17),'day','night')
# Broad contiguous blocks, not administrative prefectures
x=d.groupby('station').lon.transform('median');y=d.groupby('station').lat.transform('median')
d['region']=np.select([y>=41.35,y>=37.5,y<30,x<132,x<136,x<139],['Hokkaido','North','Islands','KyushuWest','West','Central'],'East')
d['humid']=(d.dep<=2)&(d.lcc>=.5)
d['valley']=(d.speed<=3)&(d.bowl>=10)&((d.inv>0)|(d.blh<=200))&(d.hour<=9)
d['marine']=(d.speed>=2)&(d.sea>=.5)
d['mountain']=(d.speed>=2)&(d.rise>=30)
d['formation']=d.humid&(d.valley|d.marine|d.mountain)
d.to_csv('out/annual'+year+'.csv.gz',index=False)
print(d.groupby(['region','period']).agg({'station':'nunique','fog':['sum','size']}))
