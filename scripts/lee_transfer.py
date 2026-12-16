"""Can a profile predict simulated reformation on the other mountain a year later?"""
from pathlib import Path
import argparse
import csv
import numpy as np
from scripts.lee_transfer_data import TEMP,BASIC,SUMMARY,ORDER,NAMES,TILES,ROOT

MODELS = {'local':len(BASIC), 'summary':len(BASIC+SUMMARY), 'ordered':len(BASIC+SUMMARY+ORDER)}
SEED=2718
TRAIN_N=120000


def load(year,tile):
    with (ROOT/'year_totals.csv').open() as f:
        ref={int(r['day']):r for r in csv.DictReader(f) if int(r['year'])==year and r['tile']==tile}
    data=[]
    for day in range(1,8):
        v=np.load(TEMP/f'{year}070{day}_{tile}.npy',mmap_mode='r')
        assert v.shape==(int(ref[day]['end']),len(NAMES)) and (v[:,-5]==day).all()
        assert int(v[:,-1].sum())==int(ref[day]['ref']) and (v[:,-1]<=v[:,-2]).all()
        data.append(v)
    return np.concatenate(data)


def measures(y,p):
    from sklearn.metrics import roc_auc_score
    if not len(y):raise ValueError('empty evaluation group')
    return dict(n=len(y),positive=int(y.sum()),rate=y.mean(),pred_mean=p.mean(),
                auc=roc_auc_score(y,p) if y.min()!=y.max() else '',
                brier=np.mean((y-p)**2))


def evaluate(route):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits
    origin,dest=TILES[route],TILES[1-route]
    train=load(2020,origin)
    rng=np.random.default_rng(SEED)
    train=train[rng.choice(len(train),TRAIN_N,replace=False)]
    test=load(2021,dest)
    y=test[:,-1].astype(int)
    repeat=test[:,-2].astype(bool)
    days=test[:,-5].astype(int)
    hours=(days-1)*24+test[:,-4].astype(int)
    report=[]
    hourly=[]
    for model,k in MODELS.items():
        # The first k columns contain dry predictors only. No time, location,
        # wet-path output or count of saturation crossings enters the fit.
        fit=HistGradientBoostingClassifier(max_iter=60,learning_rate=.1,max_leaf_nodes=15,
                min_samples_leaf=50,l2_regularization=1.,early_stopping=False,random_state=SEED)
        with threadpool_limits(limits=2):
            fit.fit(train[:,:k],train[:,-1].astype(int))
            p=fit.predict_proba(test[:,:k])[:,1]
        base=dict(train=origin,test=dest,model=model,n_features=k,train_n=len(train),
                  train_pos=int(train[:,-1].sum()))
        for subset,mask in [('end',np.ones(len(y),bool)),('repeat',repeat)]:
            for day in range(8):
                select=mask if day==0 else mask & (days==day)
                row=dict(**base,subset=subset,day=day,**measures(y[select],p[select]))
                report.append(row)
                if not day: print(row,flush=True)
        # Compare rankings within the very same hour, preserving single-class groups.
        starts=np.searchsorted(hours,np.arange(169))
        assert np.all(np.diff(hours)>=0) and starts[-1]==len(y)
        for h,(i,j) in enumerate(zip(starts[:-1],starts[1:])):
            met=measures(y[i:j],p[i:j]) if j>i else dict(n=0,positive=0,rate='',pred_mean='',auc='',brier='')
            hourly.append(dict(**base,day=h//24+1,utc_hour=h%24,**met))
    for label,rows in [('scores',report),('hours',hourly)]:
        with (ROOT/f'transfer_{label}_{dest}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            for r in rows:
                w.writerow({key:round(float(v),8) if isinstance(v,(np.floating,float)) else v for key,v in r.items()})


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--route',type=int,choices=[0,1])
    route=ap.parse_args().route
    for j in ([0,1] if route is None else [route]):
        evaluate(j)
