import pandas as pd,numpy as np
d=pd.read_csv('panel/m/data.csv.gz',dtype={'STATION':str})
assert not d.duplicated(['STATION','slot']).any()
assert d.groupby('STATION').mount.nunique().max()==1
d=d[d.mount].copy()
d['humid']=(d.rh>=.9).astype(float)
d['stable']=((d.nd2>0)&(d.speed<4)&(d.night==1)).astype(float)
d['valley']=np.arcsinh(d.v3/50)
d['pool']=d.stable*d.valley
d['moistRise']=np.maximum(d.slope,0)*d.speed*np.exp(-d.lcl/250)
d['windRidge']=-d.valley*(d.speed>=7)*d.rh
d['shelter']=np.arcsinh(d.v1/50)
d['broad']=np.arcsinh(d.v10/50)
d['uplift']=np.maximum(d.slope,0)*d.speed
r=[]
for phase,g in [('both',d),('day',d[d.night==0]),('night',d[d.night==1])]:
 a=g.groupby(['region','STATION','year'])
 h=a['z mci rh lcl speed night humid stable valley shelter broad relief uplift pool moistRise windRidge'.split()].mean()
 h['n']=a.size();h['cases']=a.fog.sum()
 r.append(h.reset_index().assign(phase=phase))
s=pd.concat(r)
s.to_csv('lag/spatial_input.csv',index=False,float_format='%.8g')
print(s.groupby(['phase','year'])[['n','cases']].sum())
