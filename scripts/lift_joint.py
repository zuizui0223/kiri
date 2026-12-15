"""Two exclusive joint outcomes and comparisons using common support over distances."""
import numpy as np
from scripts.mountain_runs import write

def classify(d):
    a,b=slice(None,None,2),slice(1,None,2)
    common=d['clear'][:,a]&d['clear'][:,b]
    first=d['ridge'][:,a]&d['net'][:,b]
    reverse=d['net'][:,a]&d['ridge'][:,b]
    assert not np.any((first|reverse)&~common) and not np.any(first&reverse)
    return common,first,reverse

def run():
    out=[]
    for m in [2,7]:
        configs=[(5,100),(3,100),(1,100),(5,200)]
        data=[dict(np.load(f'lift/sources_{m:02d}_{k}_{z}.npz')) for k,z in configs]
        for d in data:
            assert np.array_equal(d['pair'],data[0]['pair'])
        common_all=np.logical_and.reduce([classify(d)[0] for d in data])
        for mode in ['available','common_four']:
            for (km,z),d in zip(configs,data):
                mask,x,y=classify(d)
                if mode=='common_four':mask=common_all
                n=mask.sum(0)
                ok=n>0
                def avg(count):
                    return (100*count[ok]/n[ok]).mean()
                summary=dict(month=m,km=km,agl=z,support=mode,pairs=ok.sum(),paired_hours=n.sum(),min_common=n.min(),max_common=n.max())
                for name,event in [('A_ridge_B_net',x),('A_net_B_ridge',y)]:
                    a=mask&event
                    summary.update({name:a.sum(),name+'_pairs':a.any(0).sum(),name+'_hours':a.any(1).sum(),
                                    name+'_days':a.reshape(7,24,-1).any(axis=(1,2)).sum(),name+'_mean_pct':avg(a.sum(0))})
                for metric in ['net','ridge']:
                    for side,i in [('A',0),('B',1)]:
                        summary[metric+'_'+side]=avg((mask & d[metric][:,i::2]).sum(0))
                out.append(summary)
    write('lift/joint.csv',out)
if __name__=='__main__':run()
