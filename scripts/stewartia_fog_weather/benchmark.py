from learn import *
A=load('y2012')
with open('benchmark.csv','w') as f:
 w=csv.writer(f)
 w.writerow('year reference loss selected_loss selected_gain lo hi'.split())
 for year in [2016,2019]:
    t=np.load(f'oof{year}.npz')
    n,k,P,ids,g=[t[a] for a in ['n','k','P','ids','blocks']]
    out=np.empty((*n.shape,4))
    for b in range(5):
        tr=[s for s in A if fold(s)!=b]
        a,c,_=np.stack([A[s] for s in tr]).transpose(2,0,1)
        u=np.vstack([F[s] for s in tr])
        for j,cols in enumerate([[0,1,2,12],[0,1,2,3,4,5,12]]):
            tree=ExtraTreesRegressor(n_estimators=120,min_samples_leaf=10,random_state=101,n_jobs=1).fit(u[:,cols],(c/a).ravel(),sample_weight=a.ravel())
            for i,s in enumerate(ids):
                if fold(s)!=b:continue
                out[i,:,0]=c.sum()/a.sum()
                out[i,:,1]=c.sum(0)/a.sum(0)
                out[i,:,j+2]=tree.predict(F[s][:,cols])
    p=np.concatenate([out,P[:,:,1:2]],axis=2).clip(1e-5,1-1e-5)
    l=-(k[:,:,None]*np.log(p)+(n-k)[:,:,None]*np.log1p(-p)).sum(1)
    T=np.array([l[g==b].sum(0) for b in np.unique(g)])
    bs=T[np.random.default_rng(123).integers(len(T),size=(3999,len(T)))].sum(1)
    for j,name in enumerate(['constant','season_diel','height_season_diel','plus_temp_range_rain']):
        w.writerow([year,name,*np.round([l[:,j].sum()/n.sum(),l[:,-1].sum()/n.sum(),100*(1-l[:,-1].sum()/l[:,j].sum()),*np.percentile(100*(1-bs[:,-1]/bs[:,j]),[2.5,97.5])],7)])
