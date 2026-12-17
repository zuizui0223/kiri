from annual_net import *
out=load('annual_net')
assert set(out)==set(S)
with open('annual_scores.csv','w') as f,open('annual_predictions.csv','w') as ff,open('annual_deltas.csv','w') as fff:
 w,q,u=map(csv.writer,[f,ff,fff])
 w.writerow('year subset sites blocks reports positives model mae_pp rho bias_pp'.split())
 q.writerow(['year','station','elev','observed',*names])
 u.writerow('year subset baseline candidate reduction_pp lo hi wins'.split())
 for year in [2018,2020,2021,2022]:
    B=load('y'+str(year))
    for label in ['all','high','low']:
        ids=[s for s in S if s in B and (label=='all' or (R[s][2]>=300)==(label=='high'))]
        G=np.unique([region(s) for s in ids],axis=0,return_inverse=True)[1].ravel()
        n,k,_=np.stack([B[s].sum(0) for s in ids]).T
        obs=k/n
        pred=np.stack([np.average(out[s],axis=0,weights=B[s][:,0]) for s in ids])
        if label=='all':
            for i,s in enumerate(ids):q.writerow([year,R[s][-1],R[s][2],*np.round([obs[i],*pred[i]],9)])
        err=100*(pred-obs[:,None]);e=abs(err)
        z=np.array([np.r_[sum(G==b),e[G==b].sum(0)] for b in np.unique(G)])
        bs=z[np.random.default_rng(123).integers(len(z),size=(4999,len(z)))].sum(1)
        bs=bs[:,1:]/bs[:,0:1]
        for j,name in enumerate(names):
            w.writerow([year,label,len(ids),len(z),n.sum(),k.sum(),name,*np.round([e[:,j].mean(),spearmanr(obs,pred[:,j]).statistic,err[:,j].mean()],6)])
        for a,b in [(0,6),(0,3),(1,2),(1,3),(4,6),(5,6),(3,6),(0,4)]:
            u.writerow([year,label,names[a],names[b],*np.round([e[:,a].mean()-e[:,b].mean(),*np.percentile(bs[:,a]-bs[:,b],[2.5,97.5]),(e[:,a]>e[:,b]).sum()],6)])
