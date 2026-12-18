# Rerun after evaluate_flow.py, from the same directory
from pathlib import Path
exec(Path('evaluate_flow.py').read_text().split('for (year,box),te')[0])
names='baseline humidity p_nogate p_dry p_down h_pair humidity_flow'.split()
records=[]
for split in ['box','year','both']:
    for C in ([.005,.05,.5] if split=='both' else [.05]):
        for key,te in d.groupby(['year','box'] if split=='both' else split):
            tr=d[(d.year!=key[0])&(d.box!=key[1])] if split=='both' else d[d[split]!=key]
            for m in names:
                cols=models[m]
                sc=StandardScaler().fit(tr[cols])
                clf=LogisticRegression(C=C,max_iter=500).fit(sc.transform(tr[cols]),tr.y)
                d.loc[te.index,m]=clf.predict_proba(sc.transform(te[cols]))[:,1]
        for m in names:
            records.append([split,C,m,roc_auc_score(d.y,d[m]),average_precision_score(d.y,d[m]),np.mean((d.y-d[m])**2)])
        if split=='both' and C==.05:
            rng=np.random.default_rng(42)
            # Paired site bootstrap, fixed predictions
            n=d.STATION.nunique()
            weights=rng.multinomial(n,np.ones(n)/n,5000)
            u=pd.get_dummies(d.STATION,dtype=float).values
            a,b=u[d.y==1],u[d.y==0]
            samples={}
            for m in names:
                mat=d.loc[d.y==1,m].values[:,None]-d.loc[d.y==0,m].values
                cross=a.T@(.5+.5*np.sign(mat))@b
                samples[m]=np.einsum('ij,ij->i',weights@cross,weights)/((weights@a.sum(0))*(weights@b.sum(0)))
            pd.DataFrame([[m,*np.quantile(samples['h_pair']-samples[m],[.025,.975])] for m in names if m!='h_pair'],columns=['h_pair_minus','lo','hi']).to_csv('site.csv',index=False)
pd.DataFrame(records,columns=['holdout','C','model','auc','ap','brier']).to_csv('checks.csv',index=False)
