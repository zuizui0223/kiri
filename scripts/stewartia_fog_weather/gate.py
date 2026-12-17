from learn import *
# Choose before testing 2019, without access to vegetation.
c=list(csv.DictReader(open('scores2016.csv')))
best=int(np.argmin([float(r['loss']) for r in c]))
name=c[best]['model']
print('SELECT',name,flush=True)
open('choice.txt','w').write(name+'\n')
evaluate(2019)
t=np.load('oof2019.npz')
n,k,P,ids,g=[t[a] for a in ['n','k','P','ids','blocks']]
L=-(k[:,:,None]*np.log(P)+(n-k)[:,:,None]*np.log1p(-P)).sum(1)
with open('checks.csv','w') as f:
 w=csv.writer(f);w.writerow('subset stations reports fog rate linear trees deep gain_selected'.split())
 for label,mask in [('all',np.ones(len(n),bool)),('above300',np.array([R[s][2]>=300 for s in ids])),('strict',np.isin(ids,['47622099999','47690099999','47818099999'])),('others',~np.isin(ids,['47622099999','47690099999','47818099999']))]:
    l=L[mask].sum(0)/n[mask].sum()
    w.writerow([label,mask.sum(),n[mask].sum(),k[mask].sum(),k[mask].sum()/n[mask].sum(),*l,100*(1-l[best]/l[0])])
# Monthly ranks diagnostic at actual strict sites, without equating cloud fraction with ground-level fog.
import zipfile,rasterio,glob
packs={a:p for p in glob.glob('inputs/*zip') for a in zipfile.ZipFile(p).namelist()}
with open('direct.csv','w') as f:
 w=csv.writer(f);w.writerow('site reports fog observed mci linear trees deep rho_mci rho_linear rho_trees rho_deep'.split())
 for i,s in enumerate(ids):
    x,y,z,_,station=R[s];key=f'N{int(y)}E{int(x)}_1991_2020_strict.tif'
    if key not in packs:continue
    if s not in ('47622099999','47690099999','47818099999'):continue
    with zipfile.ZipFile(packs[key]) as pack,rasterio.MemoryFile(pack.read(key)) as m,m.open() as ds:
        r,q=ds.index(x,y)
        if not 0<=r<1200 or not 0<=q<1200:continue
        # read only candidate stations known from the spatial inventory
        if s not in ('47622099999','47690099999','47818099999'):continue
        v=next(ds.sample([(x,y)]))
        if v[0]==ds.nodata or (v[1:13]==ds.nodata).any():continue
        v=v*np.array(ds.scales)
    obs=k[i].reshape(2,12).sum(0)/n[i].reshape(2,12).sum(0)
    preds=np.average(P[i].reshape(2,12,3),axis=0)
    row=[station,n[i].sum(),k[i].sum(),k[i].sum()/n[i].sum(),v[0],*np.average(P[i],axis=0,weights=n[i]),*[spearmanr(obs,a).statistic for a in [v[1:13],*preds.T]]]
    w.writerow(row);print(row,flush=True)
