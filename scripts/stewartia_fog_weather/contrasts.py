from hourly import *
out=load('hourly')
with open('contrasts.csv','w') as f:
 w=csv.writer(f)
 w.writerow('subset baseline alternative log_loss_reduction_percent lower upper'.split())
 for name,S in [('all',list(out)),('high',[s for s in out if R[s][2]>=300])]:
    G=np.unique([region(s) for s in S],axis=0,return_inverse=True)[1].ravel()
    l=[]
    for s in S:
        k,p=out[s]
        l.append(-np.where(k[:,None],np.log(p),np.log1p(-p)).sum(0))
    for j,h in [(1,4),(2,4),(3,4),(4,5),(5,6)]:
        gain,ci=score(np.array(l)[:,[j,h]],G)
        w.writerow([name,labels[j],labels[h],*np.round([gain[1],*ci[:,1]],5)])
