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


from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
def read(root,pat,**kw):
 return pd.concat([pd.read_csv(p,**kw) for p in sorted(Path(root).rglob(pat))],ignore_index=True)
def sets(df,km):
 if len(df)<3:return []
 la,lo=np.radians(df.y.values),np.radians(df.x.values)
 dist=12742*np.arcsin(np.sqrt(np.sin((la[:,None]-la)/2)**2+np.cos(la[:,None])*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2))
 labels=fcluster(linkage(squareform(dist,checks=False),method='complete'),km,criterion='distance')
 return [g for _,g in df.groupby(labels) if len(g)>=3]
def inventory(root):
 d=read(root,'eligible.csv',dtype={'key':str})
 h=read(root,'paths.csv',dtype={'station':str}).groupby('station')[['relief','h30']].mean()
 d=d.join(h,on='key')
 assert d.key.is_unique and d.yr.nunique()==1 and d.sep.min()>10
 print('QC',root,len(d),(d.z>=300).sum(),(d.relief>=300).sum(),d.yr.iloc[0])
 d=d[(abs(d.h30-d.z)<=100)&(d.relief>=300)].copy().sort_values('key')
 print('TERRAIN',root,len(d),(d.z>=300).sum(),d.sep.min())
 print(d[['key','name','x','y','z','n']].to_string(index=False)[:2200])
 for lim in [300,0]:
  for km in [125,250]:
   groups=sets(d[d.z>=lim],km)
   print('AVAILABLE',root,lim,km,len(groups),sum(map(len,groups)))
 return d
for root in ['a','b']:
 inventory(root).to_csv('out/'+root+'.csv',index=False)
