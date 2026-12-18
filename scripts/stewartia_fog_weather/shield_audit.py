import numpy as np,pandas as pd
d=pd.read_csv('shield_sites_local.csv',dtype={'STATION':str})
rng=np.random.default_rng(178)
rows=[];influence=[]
for (run,yr),a in d.groupby(['scope','year']):
 a=a.reset_index(drop=True)
 ix=[rng.choice(g.index,(5000,len(g))) for _,g in a.groupby('region')]
 def score(m):
    v=(a[m]-a.fog).values*100
    return np.sqrt(np.concatenate([(v[i]-v[i].mean(1,keepdims=True))**2 for i in ix],axis=1).mean(1))
 def rmse(b,m):
    v=100*(b[m]-b.fog)
    return np.sqrt(((v-v.groupby(b.region).transform('mean'))**2).mean())
 for m,r in [('base_lock','raw'),('base_lock','scaled'),('joint_lock','raw'),('joint_lock','control_lock'),('shield_lock','flags_lock'),('joint_lock','base_lock')]:
    q=score(m)-score(r)
    rows.append([run,yr,m,r,rmse(a,m)-rmse(a,r),*np.quantile(q,[.025,.975])])
 if run=='all':
    peak=a[a.STATION=='72613014755'].iloc[0]
    for m in ['raw','base_lock','joint_lock']:
        rest=a[a.STATION!='72613014755']
        influence.append([yr,m,peak.fog*100,peak[m]*100,rmse(a,m),rmse(rest,m),rmse(d[(d.scope=='main')&(d.year==yr)],m)])
pd.DataFrame(rows,columns='scope year model reference delta lo hi'.split()).to_csv('shield_delta.csv',index=False,float_format='%.6f')
pd.DataFrame(influence,columns='year model peak_obs_pct peak_pred_pct all54 drop_at_score drop_before_training'.split()).to_csv('shield_peak.csv',index=False,float_format='%.6f')
