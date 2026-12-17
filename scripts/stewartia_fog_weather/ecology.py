from pathlib import Path
# Reuse the exact survey eligibility, controls and held-out score from the previous trial.
exec(Path('validate.py').read_text().split("with open('scores.csv'")[0])
aux=defaultdict(list)
for k,v in pickle.load(open('projected.pkl','rb')).items():
    aux[k[:6]].append(v)
T=np.array([np.mean(aux[k],0) if len(aux[k])>=.8*E[k][-1] else [np.nan]*3 for k in keys])
print('coverage',np.isfinite(T[:,0]).sum(),(T[:,2]>=.8).sum())
with open('ecology.csv','w') as f:
 w=csv.writer(f)
 w.writerow('taxon frame added km n recorded blocks positive_blocks gain lo hi auc0 auc1 ap0 ap1 beta'.split())
 for t,y in zip(['any','pseudocamellia','monadelpha'],[Y.max(1),*Y.T[:2]]):
    for frame,h in [('both',np.ones(len(src),bool)),('23',src=='23'),('67',src=='67'),('height',T[:,2]>=.8)]:
        if t!='any' and frame!='both':continue
        h=h&np.isfinite(T).all(1)
        for km in [50,100]:
            g=np.unique(np.floor(XY[h]/(1000*km)),axis=0,return_inverse=True)[1].ravel()
            for label,x in [('MCI',V[:,7]),('aux',T[:,0]),('aux_after_MCI',np.c_[V[:,7],T[:,0]]),('MCI_after_aux',np.c_[T[:,0],V[:,7]]),('night_aux_after_night_MCI',np.c_[V[:,9],T[:,1]])]:
                result=evaluate(np.c_[geo,x][h],y[h],g)
                if result:w.writerow([t,frame,label,km,*result])
            f.flush()
