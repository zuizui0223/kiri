import pandas as pd,numpy as np
from pathlib import Path
o=Path('redis40')
S=pd.read_csv(o/'stations.csv')
P=pd.read_csv(o/'pairs.csv')
rng=np.random.default_rng(40)
rows=[]
for region,sel in [('kyushu',S.ky),('held',S.hold),('outside',~S.ky),('all',S.e.notna())]:
    for band,mask in [('below600',S.e<600),('all',S.e.notna())]:
        d=S[sel&mask]
        p=P[P.i.isin(d.s)&P.j.isin(d.s)]
        blocks=d.b.unique()
        weights=rng.multinomial(len(blocks),np.ones(len(blocks))/len(blocks),size=5000)
        for m in ['anchor','half','mountain','ranked']:
            err=100*(abs(d[m]-d.fog)-abs(d.blend-d.fog))
            rank=100*(p[m]-p.blend)
            def diff(v,b):
                g=v.groupby(b).agg(['size','sum']).reindex(blocks,fill_value=0)
                n=weights@g['size'].values
                return (weights@g['sum'].values)[n>0]/n[n>0],n>0
            e,_=diff(err,d.b)
            a,use=diff(rank,p.b)
            rows.append([region,band,m,err.mean(),*np.quantile(e,[.025,.975]),rank.mean(),*np.quantile(a,[.025,.975]),(rank>0).sum(),(rank<0).sum(),len(a),np.mean((a>0)&(e[use]<0))])
r=pd.DataFrame(rows,columns='region band model mae_change lower upper rank_change rank_lower rank_upper gained lost valid proportion_both'.split())
r.to_csv(o/'uncertainty.csv',index=False,float_format='%.6f')
print(r[(r.band=='below600')&(r.model=='half')].round(4).to_string(index=False))
d=S[S.ky&(S.e<600)]
p=P[P.i.isin(d.s)&P.j.isin(d.s)]
a=[]
for b in d.b.unique():
    s=d[d.b!=b]
    z=p[p.b!=b]
    for m in ['half','ranked']:
        a.append([b,m,100*(abs(s[m]-s.fog)-abs(s.blend-s.fog)).mean(),100*(z[m]-z.blend).mean()])
L=pd.DataFrame(a,columns=['excluded','model','mae_delta','rank_delta'])
L.to_csv(o/'jackknife.csv',index=False)
print(L.groupby('model').apply(lambda d:((d.mae_delta<0)&(d.rank_delta>0)).sum()))
