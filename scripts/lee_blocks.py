"""Sensitivity to one UTC day, one pair, and equal weighting by pair."""
from scripts.mountain_runs import write
import numpy as np
from pathlib import Path
def main():
    rows=[]
    for m in (2,7):
        d=dict(np.load(f'lee/panel_{m:02d}.npz'))
        pair=d['pair'];day=d['t']//24+1;end=d['end_gkg']>=.01
        for name,elig,positive in [('carry',d['ridge_exact'],end),('return',d['net_exact']&end,d['maxgap_m']>=100.-1.e-7)]:
            def result(keep):
                q=keep&elig;count=positive&q
                return q.sum(),count.sum(),100.*count.sum()/q.sum(),len(np.unique(pair[q])),len(np.unique(pair[count])),len(np.unique(day[count]))
            for unit,array in [('full',np.ones_like(day)),('day',day),('pair',pair)]:
                for k in np.unique(array):
                    n,y,frac,n_pair,y_pair,days=result(array!=k if unit!='full' else array==1)
                    rows.append(dict(month=m,measure=name,omitted=unit,number=k if unit!='full' else '',support=n,
                        hits=y,percent=frac,pairs=n_pair,positive_pairs=y_pair,positive_days=days))
            keys=np.unique(pair[elig])
            perc=np.mean([result(pair==k)[2] for k in keys])
            rows.append(dict(month=m,measure=name,omitted='equal_pair',number='',support=elig.sum(),hits=(elig&positive).sum(),
                percent=perc,pairs=len(keys),positive_pairs=len(np.unique(pair[elig&positive])),positive_days=len(np.unique(day[elig&positive]))))
    write('lee/blocks.csv',rows)
if __name__=='__main__':main()
