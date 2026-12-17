from hourly import *
out=load('hourly')
with open('map_check.csv','w') as f:
 w=csv.writer(f)
 w.writerow('subset sites model mae_pp reduction_pp lo hi improved within_site_auc'.split())
 for label,S in [('all',list(out)),('high',[s for s in out if R[s][2]>=300]),('strict',[s for s in out if s in ('47622099999','47690099999','47818099999')])]:
    G=np.unique([region(s) for s in S],axis=0,return_inverse=True)[1].ravel()
    e=[];u=[]
    for s in S:
        k,p=out[s]
        e.append(100*abs(p.mean(0)-k.mean()))
        if 0<k.sum()<len(k):u.append([roc_auc_score(k,v) for v in p.T])
    e=np.array(e);delta=e[:,0:1]-e
    a=np.array([np.r_[np.sum(G==g),delta[G==g].sum(0)] for g in np.unique(G)])
    bs=a[np.random.default_rng(123).integers(len(a),size=(3999,len(a)))].sum(1)
    ci=np.percentile(bs[:,1:]/bs[:,0:1],[2.5,97.5],axis=0)
    for j,model in enumerate(labels):
        w.writerow([label,len(S),model,*np.round([e[:,j].mean(),delta[:,j].mean(),*ci[:,j],(delta[:,j]>0).sum(),np.mean(u,0)[j]],6)])
