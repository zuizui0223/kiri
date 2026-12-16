"""Run from the directory containing the two extracted cloudseq artifacts."""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

arms=['physical','base','current','unordered','cloud']
omit={'96207099999','60010099999','98328099999','57776099999'}
sums=[];effects=[];ranks=[];pairs=[];hashes=[]
for phase,artifact in [('night','16983270310'),('day','16982880216')]:
    f=Path(artifact)/'predictions.csv.gz'
    hashes.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f))
    data=pd.read_csv(f,dtype={'STATION':str},parse_dates=['slot'])
    assert not data.duplicated(['STATION','slot']).any()
    assert data[arms].ge(0).all().all() and data[arms].le(1).all().all()
    assert data.groupby('STATION').transfer_block.nunique().max()==1
    for panel,a in data.groupby('panel'):
        year=int(a.slot.dt.year.iloc[0])
        assert a.slot.dt.year.eq(year).all()
        for sample,d in [('full',a),('omit4',a[~a.STATION.isin(omit)])]:
            d=d.reset_index(drop=True)
            c=[phase,year,sample]
            y=d.fog.to_numpy()
            pred=d[arms].to_numpy()
            res=pd.DataFrame(pred-y[:,None])
            mu=res.groupby(d.STATION).transform('mean')
            pieces=np.stack([res**2,mu**2,(res-mu)**2],axis=2)
            b=pieces.mean(0)
            assert np.allclose(b[:,0],b[:,1]+b[:,2],atol=1e-14,rtol=0)
            blocks,inv=np.unique(d.transfer_block,return_inverse=True)
            N=np.bincount(inv)
            W=np.random.default_rng(4567).multinomial(len(N),np.ones(len(N))/len(N),9999)
            for i,arm in enumerate(arms):
                sums.append(c+[arm,len(d),int(sum(y)),len(N),d.STATION.nunique(),*b[i],roc_auc_score(y,pred[:,i])])
                if arm=='cloud':continue
                V=np.zeros((len(N),3))
                np.add.at(V,inv,pieces[:,i]-pieces[:,-1])
                draws=(W@V)/(W@N)[:,None]
                for j,key in enumerate(['total','station_mean','within_station']):
                    v=V[:,j]
                    loo=(sum(v)-v)/(len(y)-N)
                    effects.append(c+[arm,key,v.sum()/len(y),*np.quantile(draws[:,j],[.025,.975]),loo.min(),loo.max()])
            # Each fog report receives equal weight within a site, then sites equal weight.
            for mode,keys in [('site',[d.STATION]),('hour',[d.STATION,d.slot.dt.hour]),
                              ('month_hour',[d.STATION,d.slot.dt.hour,d.slot.dt.month]),('season_hour',[d.STATION,d.slot.dt.hour,d.slot.dt.quarter])]:
                events=[]
                for _,idx in d.groupby(keys).indices.items():
                    cases=idx[y[idx]==1]; neg=idx[y[idx]==0]
                    for k in cases:
                        if not len(neg):continue
                        delta=pred[k]-pred[neg]
                        events.append([d.STATION[k],d.transfer_block[k],*((delta>0)+.5*(delta==0)).mean(0)])
                e=pd.DataFrame(events,columns=['site','block']+arms)
                u=e.groupby(['site','block'])[arms].mean().reset_index()
                p=u[arms].mean()
                scores=u.groupby('block')[arms].sum()
                n=u.groupby('block').size().values
                w=np.random.default_rng(421).multinomial(len(n),np.ones(len(n))/len(n),9999)
                z=(w@scores.values)/(w@n)[:,None]
                for first,last in [(0,1),(0,4),(1,4),(2,4),(3,4)]:
                    pairs.append(c+[mode,arms[first],arms[last],len(u),len(n),p.iloc[last]-p.iloc[first],
                                   *np.quantile(z[:,last]-z[:,first],[.025,.975])])
                ranks.append(c+[mode,len(e),len(u),len(n),*p,p.cloud-p.base,*np.quantile(z[:,-1]-z[:,1],[.025,.975])])
def save(rows,cols,path):
    table=pd.DataFrame(rows,columns=('phase year sample '+cols).split())
    assert table.notna().all().all()
    table.to_csv(path+'.csv',index=False,float_format='%.10f')
    return table
s=save(sums,'model n events blocks sites brier station_mean within_station auc','scores')
v=save(effects,'reference term gain low high loo_low loo_high','effects')
r=save(ranks,'match events sites blocks physical base current unordered cloud gain low high','rank')
assert (len(s),len(v),len(r))==(40,96,32)
assert s.query("sample=='full' and model=='base'").n.sum()==18740
Path('inputs.sha256').write_text('\n'.join(hashes)+'\n')
print((v.query("reference=='base'").pivot(index=['phase','year','sample'],columns='term',values='gain')*100000).round(2))
print(r.query("sample=='full' and match!='hour'").round(4).to_string(index=False))

save(pairs,'match reference model sites blocks gain low high','paired_rank')
for time,yr,ref,ordered in [('night',2024,.011223,.010705),('night',2023,.011805,.011726),('day',2024,.006813,.006514),('day',2023,.008227,.008152)]:
    a=s[(s.phase==time)&(s.year==yr)&(s['sample']=='full')].set_index('model')
    assert np.allclose(a.loc[['base','cloud'],'brier'],[ref,ordered],atol=5.1e-7,rtol=0)
