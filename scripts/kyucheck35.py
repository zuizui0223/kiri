"""Verify photo transfer metrics and macro-average mountains with equal weight."""
import pandas as pd
import numpy as np
from pathlib import Path
root=Path('transfer35')
def read(n):
    return pd.read_csv(root/(n+'.csv'))
p,q,s,a=map(read,['predictions','pairs','scores','audit'])
assert a.max_drift.max()<1e-10
assert p.groupby(['site','year','cell']).obs.nunique().max()==1
assert p.groupby(['site','method','cell']).pred.nunique().max()==1
for r in s.itertuples():
    k=p[(p.site==r.site)&(p.year==r.year)&(p.method==r.method)].set_index('cell')
    g=q[(q.site==r.site)&(q.year==r.year)&(q.method==r.method)]
    if r.scope!='all':
        g=g[g.dz<=10]
        if r.scope=='far':g=g[g.distance>=500]
    for col in ['obs','pred']:
        assert np.allclose(k.loc[g.a,col].values-k.loc[g.b,col].values,g[col])
    g=g[g.obs.abs()>=1e-10]
    assert len(g)==r.pairs
    if len(g):
        hit=np.where(g.pred.abs()<1e-10,.5,(g.obs*g.pred>0).astype(float))
        assert abs(100*hit.mean()-r.rank_pct)<1e-9
    if r.scope!='all': k=k.loc[np.union1d(g.a,g.b)]
    assert len(k)==r.cells
    if len(k):assert abs(100*(k.obs-k.pred).abs().mean()-r.mae_pp)<1e-9
m=s.groupby(['scope','method','site'])[['mae_pp','rank_pct','gap_pp']].mean().dropna()
macro=m.groupby(['scope','method']).mean()
macro['mountains']=m.groupby(['scope','method']).size()
macro.to_csv(root/'macro.csv')
print(read('coverage').to_string(index=False))
print(m.reset_index().query("method in ['v11','fusion']").round(4).to_string(index=False))
print(macro.round(4))
print(a.max_drift.max(),a.query("method=='fusion'").groupby('site').cells.sum())

t=q.pivot(index=['site','year','a','b'],columns='method',values=['hit','pred'])
w=t['hit'][['v11','fusion']].dropna().copy()
w['baseline_tie']=t['pred']['v11'].abs()<1e-10
w['delta']=w.fusion-w.v11
decomp=w.groupby(['site','year','baseline_tie']).agg(n=('delta','size'),base=('v11','mean'),fusion=('fusion','mean'),gain=('delta','sum')).reset_index()
decomp['gain_pp']=100*decomp.gain/decomp.groupby(['site','year']).n.transform('sum')
decomp.to_csv(root/'ties.csv',index=False)
print(decomp.groupby(['site','baseline_tie'])[['base','fusion','gain_pp']].mean())
bias=p.assign(error=100*(p.pred-p.obs)).groupby(['site','year','method']).agg(photo_pct=('obs','mean'),pred_pct=('pred','mean'),bias_pp=('error','mean'),min_error=('error','min')).reset_index()
bias[['photo_pct','pred_pct']]*=100
bias.to_csv(root/'bias.csv',index=False)
print(bias[bias.site=='Yakushima'].min_error.min())
