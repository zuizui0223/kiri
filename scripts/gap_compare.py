"""Station-level comparisons with worst-case assignments of unknown slots."""
from itertools import combinations
from pathlib import Path
import pandas as pd

ROOT=Path('lee_obs/gaps')


def direction(a,b,metric):
    if a[metric+'_lo']>b[metric+'_hi']:
        return 1
    if b[metric+'_lo']>a[metric+'_hi']:
        return -1
    return 0


def compare(d,paired):
    rows=[]
    for metric in ['max','w24','w72','w168','v5','v10','v15','v5_run','v10_run','v15_run']:
        w=d.pivot(index='station',columns='year',values=metric+'_lo')
        for label,pairs in [('all',list(combinations(w.index,2))),('similar',paired)]:
            same=reverse=0
            tab=d.set_index(['station','year'])
            for a,b in pairs:
                signs=[direction(tab.loc[a,y],tab.loc[b,y],metric) for y in w.columns]
                same+=int(signs[0]*signs[1]==1)
                reverse+=int(signs[0]*signs[1]==-1)
            rows.append(dict(metric=metric,sample=label,pairs=len(pairs),same=same,
                             reversed=reverse,unresolved=len(pairs)-same-reverse,
                             rho_lower_all=w.corr(method='spearman').iloc[0,1] if label=='all' else None))
    return pd.DataFrame(rows)


if __name__=='__main__':
    df=pd.read_csv(ROOT/'common.csv',dtype={'station':str})
    p=pd.read_csv(ROOT.parent/'duration/main_pairs.csv',dtype=str)
    compare(df,list(zip(p['first'],p['second']))).to_csv(ROOT/'comparison.csv',index=False)
