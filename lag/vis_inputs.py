import pandas as pd,numpy as np
g=pd.read_csv('lag/vis_ground.csv')
a=pd.read_csv('gh_ir/predictions.csv.gz').query('min0==0').merge(g,on=['site','utc'])
obs=pd.read_csv('fr/data.csv').set_index('id').groupby(level=0).first()
a['dist']=111.2*np.hypot(a.lat-a.site.map(obs.lat),(a.lon-a.site.map(obs.lon))*np.cos(np.deg2rad(a.lat)))
a=a.sort_values(['dist','pixel']).drop_duplicates(['site','utc'])
a[['site','utc','dist','z','base','upstream','noEnergy','integrated']].to_csv('lag/vis_ridge.csv',index=False,float_format='%.8g')
p=pd.read_csv('thermo/predictions.csv').rename(columns={'id':'site'})
for k in ['all','split']:
 g=g.merge(p[p.panel==k][['site','utc','combined']].rename(columns={'combined':'ground_'+k}),how='left',validate='1:1')
g.to_csv('lag/vis_labels.csv',index=False,float_format='%.8g')
