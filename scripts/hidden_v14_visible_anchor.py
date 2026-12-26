"""Fixed visible-frequency anchor + model spatial contrasts, no label-fitting.
Use frozen strict out-of-fold station predictions. Real airport low-cloud data
are an additional target-specific check, not validation of mountain ground fog."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from hidden_v13_compare import metric_table,physical
from hidden_v14_hierarchical import redistribute,group_average
OUT=Path('results'); OUT.mkdir(exist_ok=True)
ALPHAS=(.25,.5,1.)
SOURCES=('raw_tree','raw_hybrid','hier_phys')
def redistribute_station(s,source,alpha,anchor='visible'):
    c=pd.factorize(s.area,sort=False)[0]
    target=group_average(s[anchor],c)
    # Clip exact boundaries only for logit calculation; restore constant
    # all-zero/all-one areas exactly. No test labels in the calculation.
    visible=logit(np.clip(s[anchor].to_numpy(),1e-5,1-1e-5))
    model=logit(np.clip(s[source].to_numpy(),1e-5,1-1e-5))
    p=expit((1-alpha)*visible+alpha*model)
    result=redistribute(p,c,np.clip(target,1e-7,1-1e-7))
    result=np.where(target[c]==0,0,np.where(target[c]==1,1,result))
    assert np.max(np.abs(group_average(result,c)-target))<1e-6
    return result
def evaluate(s,label,year,bases,reference,rows,pairs,sources=SOURCES):
    s=s.dropna(subset=['truth','elev','area','visible']+list(sources)).copy()
    models=list(bases)
    for source in sources:
        for alpha in ALPHAS:
            k=f'{source}_anchor_{int(alpha*100)}'
            s[k]=redistribute_station(s,source,alpha)
            models.append(k)
    a,b=metric_table(s,models,label,year,reference)
    rows+=a;pairs+=b
    s.to_csv(OUT/f'{label}_{year}_sites.csv',index=False)
def main():
    rows=[];pairs=[]
    for yr in (2024,2025):
        s=pd.read_csv(f'strict/artificial_{yr}_sites.csv')
        evaluate(s,'artificial',yr,['visible','zero',*SOURCES],'visible',rows,pairs)
    s=pd.read_csv('strict/landsat_sites.csv').dropna(subset=['v13'])
    evaluate(s,'landsat_proxy',0,['v13','visible',*SOURCES],'visible',rows,pairs)
    loc=pd.read_csv('pred/grid.csv').set_index('station')
    a=pd.read_csv('pred/airport.csv.gz')
    print('AIRPORT_COLUMNS',list(a.columns),flush=True)
    a['phy']=physical(a)
    a['visible']=a.baseline.where(a.hidden==0)
    a['raw_tree']=np.where(a.hidden,a.tree,a.baseline)
    a['raw_hybrid']=np.where(a.hidden,.5*(a.phy+a.tree),a.baseline)
    # At airport sites no previously fitted hierarchical prediction exists.
    # Use a physical-constrained group mean as a separate source, raw physical
    # instead of implying it is the strict hierarchical model.
    a['raw_phys']=np.where(a.hidden,a.phy,a.baseline)
    for yr,g in a.groupby('yr'):
        s=g.groupby('station')[['low','baseline','visible','raw_tree','raw_hybrid','raw_phys']].mean().rename(columns={'low':'truth'}).join(loc[['area','elev']])
        s=s.loc[g.groupby('station').size()>=30].reset_index()
        evaluate(s,'airport_real',yr,['visible','baseline','raw_tree','raw_hybrid','raw_phys'],'visible',rows,pairs,sources=('raw_tree','raw_hybrid','raw_phys'))
    r=pd.DataFrame(rows);p=pd.DataFrame(pairs)
    r.to_csv(OUT/'metrics.csv',index=False);p.to_csv(OUT/'paired.csv',index=False)
    print(r.to_string(index=False),flush=True)
    print('PAIRED VS VISIBLE:',p.to_string(index=False),flush=True)
    assert set(r[r.test=='artificial'].year)=={2024,2025}
    assert set(r[r.test=='airport_real'].year)=={2024,2025}
if __name__=='__main__':main()
