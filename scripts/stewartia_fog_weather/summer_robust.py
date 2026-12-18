from pathlib import Path
exec(Path('summer_veg.py').read_text().split("with open('summer_ecology.csv'")[0])
names=['dry_share','dry','dry_day','dry_night','surface','summer','below']
E=aggregate(names)
rows=[r for r in records if r[1][:6] in E]
with open('summer_robust.csv','w') as f:
 w=csv.writer(f)
 w.writerow('source unit km x_shift y_shift n recorded blocks positive_blocks gain lo hi auc0 auc1 ap0 ap1 beta'.split())
 for group in ['67','23']:
    data=[r for r in rows if r[0]==group]
    ids=np.array([r[1][:6] for r in data])
    counts={k:sum(ids==k) for k in set(ids)}
    for unit in ['survey','mesh']:
        idx=[np.where(ids==k)[0] for k in sorted(counts)] if unit=='mesh' else [np.array([j]) for j in range(len(data))]
        V=np.array([E[ids[j[0]]] for j in idx])
        y=np.array([max(data[a][-3] for a in j) for j in idx])
        XY=np.array(proj.transform(V[:,0],V[:,1])).T
        G=dict(zip(names,V[:,7:-1].T))
        eff=np.array([np.log1p([data[a][4:6] for a in j]).mean(0) for j in idx])
        base=np.c_[np.log1p([len(j) for j in idx]),eff,V[:,:2],V[:,2],(V[:,2]/1000)**2,V[:,3:5],np.log1p(V[:,5]),np.log(V[:,-1]),G['dry_share'],V[:,6],G['below']]
        A=np.c_[base,G['dry']]
        for km in [50,100]:
            for sx,sy in [(0,0),(.5,0),(0,.5),(.5,.5)]:
                g=np.unique(np.floor(XY/(km*1000)+[sx,sy]),axis=0,return_inverse=True)[1].ravel()
                res=evaluate(A,y,g)
                if res:w.writerow([group,unit,km,sx,sy,*res])
        f.flush()
