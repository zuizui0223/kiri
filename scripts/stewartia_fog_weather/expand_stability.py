from expand_us import *
m=df[df.mount]
_,ss,_,(l,r)=geom(m)
out=[]
for sync in [0,1]:
 diff=[]
 for a,b in zip(l,r):
    row=[]
    for y in [2023,2024]:
        q=m[m.year==y]
        x=q[q.STATION==ss.index[a]].set_index('slot')
        z=q[q.STATION==ss.index[b]].set_index('slot')
        if sync:
            k=x.index.intersection(z.index)
            x=x.loc[k];z=z.loc[k]
        row.extend((x[['fog','mci']].mean()-z[['fog','mci']].mean()).tolist())
    diff.append(row)
 x,u,y,v=np.array(diff).T
 for name,ok in [('all',np.ones(len(x),bool)),('high',np.minimum(ss.z.values[l],ss.z.values[r])>=500)]:
    def metric(q,p):
        z=q[ok]*p[ok]
        return [int((z!=0).sum()),int((z>0).sum())]
    out.append([sync,name,int(ok.sum()),*metric(x,y),*metric(u,v),*metric(x,u),*metric(y,v)])
pd.DataFrame(out,columns='sync group pairs obs_unequal obs_agree mci_unequal mci_agree n23 right23 n24 right24'.split()).to_csv('expand_stability.csv',index=False)
