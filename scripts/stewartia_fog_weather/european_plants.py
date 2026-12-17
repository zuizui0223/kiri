from pathlib import Path
from terrain_project import gbif,center
from scipy.stats import rankdata,spearmanr
exec(Path('validate.py').read_text().split("with open('scores.csv'")[0])
P=pickle.load(open('eu_projection.pkl','rb'))
assert set(env)<=set(P)
ref=np.sort([P[k][0] for k in env])
def percentile(p):return np.searchsorted(ref,p)*100/len(ref)
rows=list(gbif())
with open('european_gbif.csv','w') as f:
 w=csv.writer(f);w.writerow('species global_total JP JP_geo matched cells p25 median p75 median_height'.split())
 for name in sorted({r['species'] for r,k in rows}):
    a=[(r,k) for r,k in rows if r['species']==name]
    b=[k for r,k in a if r['countryCode']=='JP']
    c=[k for k in b if k in P]
    p=np.array([P[k] for k in sorted(set(c))])
    w.writerow([name,len(a),len(b),sum(bool(k) for k in b),len(c),len(p),*np.percentile(percentile(p[:,0]),[25,50,75]),np.median(p[:,2])])
U=sorted(E);sub=defaultdict(list)
for k in env:sub[k[:6]].append(P[k])
z=np.array([np.mean(sub[k],0) for k in U])
V2=np.stack([E[k] for k in U])
sc=(rankdata(z[:,0])-.5)/len(z)*100
st=(rankdata(z[:,1])-.5)/len(z)*100
idx={k:i for i,k in enumerate(U)}
ii=np.array([idx[k] for k in keys])
t=sc[ii];r=st[ii]
print('corr height,terrain,MCI',*[spearmanr(sc,x).statistic for x in [V2[:,2],st,V2[:,7]]])
print('distance',np.percentile([P[k][3] for k in env],[50,95,100]))
with open('european_mesh.csv','w') as f:
 w=csv.writer(f);w.writerow('mesh2 n_subcells eu_percentile relief_percentile mean_weather_distance_km'.split())
 for i,k in enumerate(U):w.writerow([k,len(sub[k]),round(sc[i],3),round(st[i],3),round(z[i,3],2)])
with open('european_test.csv','w') as f:
 w=csv.writer(f)
 w.writerow('taxon frame term km n recorded blocks positive_blocks gain lo hi auc0 auc1 ap0 ap1 beta'.split())
 for tax,y in zip(['any','pseudocamellia','monadelpha'],[Y.max(1),*Y.T[:2]]):
    for frame,h in [('both',np.ones(len(src),bool)),('23',src=='23'),('67',src=='67'),('elev',V[:,2]>=300)]:
        if y[h].sum()<8:continue
        for km in [50,100]:
            g=np.unique(np.floor(XY[h]/(1000*km)),axis=0,return_inverse=True)[1].ravel()
            for label,x in [('rank',t),('rank_after_MCI',np.c_[V[:,7],t]),('rank_after_relief_MCI',np.c_[r,V[:,7],t]),('rank_after_water_MCI',np.c_[V[:,10:14],V[:,7],t]),('raw_after_MCI',np.c_[V[:,7],z[ii,0]])]:
                if frame!='both' and label!='rank_after_MCI':continue
                X=np.c_[geo,x][h];assert np.isfinite(X).all()
                res=evaluate(X,y[h],g)
                if res:w.writerow([tax,frame,label,km,*res])
        f.flush()
    indices=[np.flatnonzero(keys==k) for k in U]
    yc=np.array([y[i].max() for i in indices])
    e=V2
    effort=np.array([[np.log1p(sum(src[i]=='23')),np.log1p(sum(src[i]=='67')),*eff[i].mean(0)] for i in indices])
    b=np.c_[effort,e[:,:2],e[:,2],(e[:,2]/1000)**2,e[:,3:5],np.log1p(e[:,6]),np.log(e[:,14]),e[:,7],sc]
    for km in [50,100]:
        g=np.unique(np.floor(np.array(proj.transform(e[:,0],e[:,1])).T/(km*1000)),axis=0,return_inverse=True)[1].ravel()
        res=evaluate(b,yc,g)
        if res:w.writerow([tax,'cell','rank_after_MCI',km,*res])
