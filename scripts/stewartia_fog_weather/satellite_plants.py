from pathlib import Path
from scipy.stats import rankdata,spearmanr
exec(Path('validate.py').read_text().split("with open('scores.csv'")[0])
P=pickle.load(open('eu_projection.pkl','rb'))
sat=pickle.load(open('satellite.pkl','rb'))
U=sorted(E);sub=defaultdict(list)
for k in env:sub[k[:6]].append(k)
Z=np.array([np.mean([sat[k] for k in sub[u]],0) for u in U])
EU=np.array([np.mean([P[k] for k in sub[u]],0) for u in U])
rank=(rankdata(EU[:,0])-.5)/len(U)
rel=(rankdata(EU[:,1])-.5)/len(U)
L=np.stack([E[k] for k in U])
i0={k:i for i,k in enumerate(U)};i=np.array([i0[k] for k in keys])
print('raw,residual correlations')
for name,c in [('elev',L[:,2]),('terrain',rel),('MCI',L[:,7]),('EU',rank),('valid',Z[:,7])]:
 print(name,*[spearmanr(c,Z[:,j]).statistic for j in [0,8]])
print('split_619',spearmanr(Z[:,13],Z[:,14]).statistic)
with open('satellite_mesh.csv','w') as f:
 w=csv.writer(f);w.writerow('mesh2 n_subcells valid_share low_cloud_share expected_from_terrain excess_pp terra_excess_pp aqua_excess_pp'.split())
 for j,u in enumerate(U):
    w.writerow([u,len(sub[u]),*np.round([Z[j,7],Z[j,0],Z[j,0]-Z[j,8],100*Z[j,8],100*Z[j,13],100*Z[j,14]],6)])
with open('satellite_ecology.csv','w') as f:
 w=csv.writer(f)
 w.writerow('taxon frame added km n recorded blocks positive_blocks gain lo hi auc0 auc1 ap0 ap1 beta'.split())
 base0=np.c_[geo,V[:,7],rank[i],rel[i]]
 def score(y,x,xy,name,h):
    for km in (50,100):
        g=np.unique(np.floor(xy[h]/(km*1000)),axis=0,return_inverse=True)[1].ravel()
        res=evaluate(x[h],y[h],g)
        if res:w.writerow([tax,frame,name,km,*res])
 for tax,y in zip(['any','pseudocamellia','monadelpha'],[Y.max(1),*Y.T[:2]]):
    for frame,h in [('both',np.ones(len(i),bool)),('23',src=='23'),('67',src=='67')]:
        if y[h].sum()<8:continue
        score(y,np.c_[base0,Z[i,8]],XY,'excess',h)
        if frame=='both':
            for j,nm in [(0,'raw'),(9,'1km'),(10,'3km'),(11,'day'),(12,'night'),(13,'Terra'),(14,'Aqua')]:
                score(y,np.c_[base0,Z[i,j]],XY,nm,h)
            score(y,np.c_[base0,Z[i,7],Z[i,8]],XY,'coverage_adjusted',h)
            score(y,np.c_[base0,V[:,10:14],Z[i,8]],XY,'water_adjusted',h)
            score(y,np.c_[geo,Z[i,8]],XY,'without_MCI_EU_relief',h)
        f.flush()
    frame='cell'
    ix=[np.flatnonzero(keys==u) for u in U]
    yc=np.array([y[j].max() for j in ix])
    effort=np.array([[np.log1p(sum(src[j]=='23')),np.log1p(sum(src[j]=='67')),*eff[j].mean(0)] for j in ix])
    b=np.c_[effort,L[:,:2],L[:,2],(L[:,2]/1000)**2,L[:,3:5],np.log1p(L[:,6]),np.log(L[:,14]),L[:,7],rank,rel,Z[:,8]]
    score(yc,b,np.array(proj.transform(L[:,0],L[:,1])).T,'excess',np.ones(len(U),bool))
