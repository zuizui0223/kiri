"""Helmer et al. 2019 S3 doi:10.1371/journal.pone.0213155.s008. Frozen pilot subset, exploratory."""
import numpy as np,pandas as pd,sys,json
from pathlib import Path
from kiri import mci
def score(d,P,Q,out):
    z=np.arange(0,4001,50)
    assert P.shape==Q.shape==(79,81) and np.isfinite(P+Q).all()
    d=d.copy()
    d['H50']=z[(P>=P.max(axis=1)[:,None]/2).argmax(axis=1)]
    d['Hpeak']=z[P.argmax(axis=1)]
    d['substitution']=Q[np.arange(len(d)),d.H50//50]
    d['valid_now']=((d.H50>0)&(d.Hpeak<4000)&(d.substitution<.1)).astype(int)
    rows=[]
    for label,s in [('all',d),('fixed36',d[d.fixed36==1]),('remaining43',d[d.fixed36==0])]:
        y=s.CFmin.to_numpy()
        base=np.column_stack([np.ones(len(s)),s.max_km,s.RH150,pd.get_dummies(s.region,drop_first=True,dtype=float)])
        for km in [50,100,200]:
            g=s[f'group{km}'].values
            for name,X in [('base',base),('H50',np.c_[base,s.H50]),('Hpeak',np.c_[base,s.Hpeak])]:
                pred=np.zeros(len(s))
                for group in np.unique(g):
                    test=g==group
                    pred[test]=X[test]@np.linalg.lstsq(X[~test],y[~test],rcond=None)[0]
                err=abs(pred-y)
                if km==100:d.loc[s.index,label+'_'+name]=pred
                rho=s.CFmin.rank().corr(s[name].rank()) if name!='base' else np.nan
                rows.append([label,len(s),km,len(np.unique(g)),name,rho,err.mean(),pd.Series(err).groupby(g).mean().mean(),np.sqrt(np.mean(err**2))])
    cv=pd.DataFrame(rows,columns='subset n km groups added rho MAE groupMAE RMSE'.split())
    cv.to_csv(out/'cv.csv',index=False);d.to_csv(out/'results.csv',index=False)
    print(cv.query('km==100').to_string(index=False))
if __name__=='__main__':
    src,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=True)
    acc={}
    for i in range(1,13):
        a=mci.Accumulator.load(src/f'month_{i:02}.npz')
        assert a.meta['complete'] and a.meta['month']==i and list(a.meta['years'])==[1991,2020]
        assert (a.n_all.sum(0)==960).all() and not a.n_missing.any()
        led=json.loads((src/f'ledger_{i:02}.json').read_text())
        assert sorted(pd.Timestamp(x['slot']) for x in led if x['status']=='ok')==sorted(mci.slots(range(1991,2021),[i]))
        acc[i]=a
    c=mci.Climatology.from_months(acc)
    d=pd.read_csv(Path(__file__).with_name('sites.csv'))
    x,y,z=np.repeat(d.lon.values,81),np.repeat(d.lat.values,81),np.tile(np.arange(0,4001,50),79)
    assert (c.cols.lookup(mci.bilinear_corners(x,y)[0])>=0).all()
    P,Q=[c.query(x,y,z,k).reshape(12,79,81) for k in ('all','below')]
    np.savez_compressed(out/'profiles.npz',monthly=P,below=Q)
    score(d,mci.annual(P),mci.annual(Q),out)
