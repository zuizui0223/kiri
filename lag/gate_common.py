import pandas as pd,numpy as np
from pathlib import Path
out=Path('gate_out')
r=pd.read_csv(out/'events.csv.gz',dtype={'STATION':str})
keys=['equal','learned','strong','constant','event']
rows=[]
for (run,region),g in r.groupby(['run','region']):
 a=g[['STATION','slot','fog']+keys]
 b=a.merge(a,on='slot')
 b=b[b.STATION_x<b.STATION_y].copy()
 for k in ['fog']+keys:b[k]=b[k+'_x']-b[k+'_y']
 q=b.groupby(['STATION_x','STATION_y'])
 t=q[['fog']+keys].mean();t['common']=q.size()
 for threshold in [1,3]:
  h=t[(t.fog.abs()*t.common).round()>=threshold]
  for k in keys:
   rows.append([run,region,threshold,k,len(t),len(h),t.common.min(),(.5+.5*np.sign(h[k]*h.fog)).mean(),(t[k]-t.fog).abs().mean()*100])
m=pd.DataFrame(rows,columns='run region min_count_gap model pairs eligible min_shared concord gap_mae'.split())
m.to_csv(out/'common.csv',index=False)
print(m.query('min_count_gap==1').groupby(['run','model'])[['concord','gap_mae']].mean())
print(m.query('model=="equal" and run=="main"').to_string(index=False))
