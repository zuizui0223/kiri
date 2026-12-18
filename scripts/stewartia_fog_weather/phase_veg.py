from phase_fields import *
from pathlib import Path
import csv,pickle
from collections import defaultdict
from pyproj import Transformer
from sklearn.metrics import roc_auc_score,average_precision_score
exec('from scipy.special import expit'+Path('validate.py').read_text().split('from scipy.special import expit')[1].split('base=np.c_')[0])
proj=Transformer.from_crs(4326,6933,always_xy=True)
env=pickle.load(open('phase_env.pkl','rb'))
records=pickle.load(open('survey.pkl','rb'))
F=fields()
N=len(env)
cells=defaultdict(list)
for i,k in enumerate(env):cells[k[:6]].append(i)
M=np.array(list(env.values()))
fields0=['wet_share','surface','dry_ground','wet_ground','below','dry_joint','wet_joint']
fields1=fields0+['band','dry_band','wet_band','dry_gradient','wet_gradient','gradient']
def aggregate(names):
 V=np.column_stack([M,*[F[k][:N] for k in names]])
 E={}
 for k,ids in cells.items():
    a=V[ids];a=a[np.isfinite(a).all(1)]
    if len(a)>=10:E[k]=np.r_[a.mean(0),len(a)]
 return E
with open('phase_ecology.csv','w') as f:
 w=csv.writer(f);w.writerow('coverage group taxon adjustment added km n recorded blocks positive_blocks gain lo hi auc0 auc1 ap0 ap1 beta'.split())
 for coverage,names in [('ground',fields0),('full',fields1)]:
    E=aggregate(names)
    data=[r for r in records if r[1][:6] in E]
    src=np.array([r[0] for r in data]);V=np.array([E[r[1][:6]] for r in data])
    XY=np.array(proj.transform(V[:,0],V[:,1])).T
    Y=np.array([r[-3:] for r in data]);eff=np.log1p(np.array([r[4:6] for r in data]))
    G=dict(zip(names,V[:,7:-1].T))
    print(coverage,len(E),len(data),Y.sum(0),Y.max(1).sum(),flush=True)
    base=np.c_[src=='67',eff,V[:,:2],V[:,2],(V[:,2]/1000)**2,V[:,3:5],np.log1p(V[:,5]),np.log(V[:,-1]),G['wet_share']]
    for group,h in [('both',np.ones(len(Y),bool)),('23',src=='23'),('67',src=='67')]:
        for tax,y in zip(['any','pseudocamellia','monadelpha','serrata'],[Y.max(1),*Y.T]):
            for var in (['dry_ground','wet_ground','surface'] if coverage=='ground' else ['dry_ground','wet_ground','wet_band','dry_band','wet_gradient','dry_gradient','band']):
                if group!='both' and var not in ['dry_ground','wet_band','wet_ground']:continue
                for ctrl in ['climate','conditional','vpd']:
                    if ctrl!='climate' and (group!='both' or var in ['surface','band']):continue
                    B=base
                    if ctrl!='climate':
                        other=['wet_ground'] if var=='dry_ground' else ['dry_ground'] if var=='wet_ground' else ['dry_ground','wet_ground']
                        B=np.c_[B,*[G[k] for k in other]]
                        if ctrl=='vpd':B=np.c_[B,V[:,6],G['below']]
                    A=np.c_[B,G[var]]
                    mask=h&np.isfinite(A).all(1)
                    if y[mask].sum()<8:continue
                    for km in [50,100]:
                        g=np.unique(np.floor(XY[mask]/(km*1000)),axis=0,return_inverse=True)[1].ravel()
                        res=evaluate(A[mask],y[mask],g)
                        if res:w.writerow([coverage,group,tax,ctrl,var,km,*res])
            f.flush()
