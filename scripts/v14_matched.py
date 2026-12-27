"""Paired comparisons on frozen out-of-fold site frequencies."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

out=Path('paired_results')
out.mkdir(exist_ok=True)
rows=[]
for panel in ['mountain','airport']:
    for year in [2024,2025]:
        a=pd.read_csv(f'fact/{panel}_{year}_sites.csv')
        assert not a.duplicated(['area','station']).any()
        for area,t in a.groupby('area'):
            def score(col):
                assert t[col].between(0,1).all()
                return np.array([100*(t[col]-t.truth).abs().mean(),spearmanr(t[col],t.truth).statistic])
            prefix='half_' if panel=='mountain' else 'raw_'
            tests=[(prefix+k,prefix+'base') for k in ('L','Q','W','I','QWLI','nested')]
            if panel=='mountain':
                tests.extend([('fixed_L','fixed_base'),('half_base','fixed_base'),('half_L','fixed_base'),('half_L','half_QWLI')])
                t=t.copy()
                t['L_same_mean']=t.half_L-t.half_L.mean()+t.half_base.mean()
                assert abs(t.L_same_mean.mean()-t.half_base.mean())<1e-10
                tests.append(('L_same_mean','half_base'))
            for candidate,ref in tests:
                v=score(candidate)
                w=score(ref)
                rows.append([panel,year,area,len(t),candidate,ref,*w,*v,*(v-w)])
d=pd.DataFrame(rows,columns='panel year area sites model ref ref_mae ref_rho mae rho dmae drho'.split())
d.to_csv(out/'areas.csv',index=False)
summary=[]
for (panel,model,ref),t in d.groupby(['panel','model','ref']):
    for y in [2024,2025,'both']:
        a=t if y=='both' else t[t.year==y]
        a=a.dropna(subset=['dmae','drho'])
        if y=='both':
            a=a[a.groupby('area').year.transform('nunique')==2]
        g=a.groupby('area')[['ref_mae','ref_rho','mae','rho','dmae','drho']].mean()
        if not len(g):continue
        v=g[['dmae','drho']].to_numpy()
        b=v[np.random.default_rng(131).integers(len(g),size=(20000,len(g)))].mean(1)
        wins=(v[:,0]<-1e-10)&(v[:,1]>1e-10)
        bothyears=((a.dmae<-1e-10)&(a.drho>1e-10)).groupby(a.area).all().sum()
        summary.append([panel,y,model,ref,len(g),*g.mean(),*np.quantile(b[:,0],[.025,.975]),*np.quantile(b[:,1],[.025,.975]),wins.sum(),bothyears])
s=pd.DataFrame(summary,columns='panel year model ref n ref_mae ref_rho mae rho dmae drho mae_lo mae_hi rho_lo rho_hi wins wins_all_years'.split())
s.to_csv(out/'summary.csv',index=False)
print(s.to_string(index=False))
